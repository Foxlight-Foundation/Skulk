"""One engine package's adapter process, owned by the runner that started it.

The session starts the adapter in its own process group with an explicit
environment (nothing is inherited), speaks the control protocol over its
standard input and output, and stops it. Every call has a deadline. Any
failure of the channel itself (timeout, cancellation, early exit, a malformed or
mismatched frame) is fatal to the session: the whole process group is
terminated and the session refuses further calls. A typed refusal from the
engine is not fatal; the session stays usable and the caller decides.

Calls are serialized by the caller. The session does not queue them, and it
does not replay one after an uncertain outcome.
"""

import contextlib
import hashlib
import os
import select
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, Final, NoReturn, TypeVar, final

from pydantic import JsonValue

from skulk.engines.protocol import (
    MAX_CONTROL_FRAME_BYTES,
    PROTOCOL_VERSIONS_SUPPORTED,
    AdapterFailureCode,
    CancelRequest,
    CancelResponse,
    ControlProtocolError,
    DescribeRequest,
    DescribeResponse,
    ErrorResponse,
    EstimateRequest,
    EstimateResponse,
    HealthRequest,
    HealthResponse,
    HelloRequest,
    HelloResponse,
    InspectRequest,
    InspectResponse,
    LoadRequest,
    LoadResponse,
    LoadSettings,
    ModelIdentity,
    PrepareRequest,
    PrepareResponse,
    ProbeRequest,
    ProbeResponse,
    RequestMessage,
    ResponseMessage,
    StopRequest,
    UnloadRequest,
    UnloadResponse,
    decode_response,
    encode_frame,
)
from skulk.utils.process_groups import observe_process_exit, terminate_process_group

START_DEADLINE_SECONDS: Final = 30.0
"""Time allowed for the adapter to start and answer ``hello``."""

DEFAULT_CALL_DEADLINE_SECONDS: Final = 30.0
"""Time allowed for quick calls: describe, probe, estimate, health, cancel, unload."""

INSPECT_DEADLINE_SECONDS: Final = 10.0
"""Default bounded timeout for metadata-only ``inspect`` calls."""

MAX_INSPECT_DEADLINE_SECONDS: Final = 60.0
"""Hard upper bound on ``inspect`` timeout."""

PREPARE_DEADLINE_SECONDS: Final = 300.0
"""Default bounded timeout for load-time ``prepare`` calls."""

MAX_PREPARE_DEADLINE_SECONDS: Final = 1800.0
"""Hard upper bound on ``prepare`` timeout."""

LOAD_DEADLINE_SECONDS: Final = 900.0
"""Time allowed for a load. Large checkpoints take minutes, not seconds."""

_STOP_DEADLINE_SECONDS: Final = 2.0
_TERMINATE_GRACE_SECONDS: Final = 1.0
_SELECT_SLICE_SECONDS: Final = 0.25
_CANCEL_POLL_SLICE_SECONDS: Final = 0.05
_CHUNK_BYTES: Final = 64 * 1024
_LENGTH_BYTES: Final = 4
_SMALL_SNAPSHOT_HASH_BYTES: Final = 1024 * 1024

_Response = TypeVar("_Response", bound=ResponseMessage)
_SnapshotEntry = tuple[str, str, int, int, str | None]


def _snapshot_directory(root: Path) -> tuple[_SnapshotEntry, ...]:
    """Capture an immutable fingerprint of every entry under ``root``."""
    if not root.exists():
        return ()
    entries: list[_SnapshotEntry] = []
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        current_path = Path(current)
        for name in sorted(dirnames):
            candidate = current_path / name
            rel = candidate.relative_to(root).as_posix()
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode):
                entries.append((rel, "link", 0, 0, os.readlink(candidate)))
            else:
                entries.append((rel, "dir", 0, 0, None))
        for name in sorted(filenames):
            candidate = current_path / name
            rel = candidate.relative_to(root).as_posix()
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode):
                entries.append((rel, "link", 0, 0, os.readlink(candidate)))
            elif stat.S_ISREG(info.st_mode):
                digest: str | None = None
                if info.st_size <= _SMALL_SNAPSHOT_HASH_BYTES:
                    with contextlib.suppress(OSError):
                        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
                entries.append((rel, "file", info.st_size, info.st_mtime_ns, digest))
            else:
                entries.append((rel, "other", info.st_size, info.st_mtime_ns, None))
    return tuple(entries)


def _measure_prepared_tree(cache_root: Path) -> int:
    """Verify no link leaves ``cache_root`` and return total regular-file bytes."""
    resolved_root = cache_root.resolve(strict=True)
    total = 0
    for current, dirnames, filenames in os.walk(cache_root, followlinks=False):
        current_path = Path(current)
        for name in [*dirnames, *filenames]:
            entry = current_path / name
            info = entry.lstat()
            if stat.S_ISLNK(info.st_mode):
                try:
                    inside = entry.resolve(strict=False).is_relative_to(resolved_root)
                except OSError:
                    inside = False
                if not inside:
                    raise ValueError(
                        "prepared cache contains a link outside cache_directory"
                    )
            elif stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


@final
class AdapterRefusedError(Exception):
    """The engine refused a request with a typed reason. The session stays usable."""

    def __init__(self, code: AdapterFailureCode, message: str) -> None:
        """Keep the engine's stable refusal code and its own bounded reason."""
        super().__init__(f"{code}: {message}")
        self.code: AdapterFailureCode = code
        self.reason: str = message


@final
class AdapterFailedError(Exception):
    """The control channel failed. The process group is gone and the session is dead.

    ``reason`` is one of ``exited``, ``timeout``, ``cancelled``, ``truncated``,
    ``protocol``, ``sequence``, ``identity`` or ``unexpected``. A caller must
    create a new session and may not replay a call whose outcome is uncertain.
    """

    def __init__(self, reason: str, message: str) -> None:
        """Record the failure class and a short description."""
        super().__init__(message)
        self.reason: str = reason


@final
class AdapterSession:
    """A single adapter process and its control channel.

    Construct with an explicit ``environment``; nothing from the host's
    environment is passed on. ``command`` is the complete argument vector,
    for example an isolated interpreter followed by the adapter file. The
    caller keeps ``stderr`` open for the session's lifetime and owns it.
    """

    def __init__(
        self,
        *,
        command: Sequence[str],
        environment: Mapping[str, str],
        working_directory: Path,
        stderr: BinaryIO,
        build_digest: str,
    ) -> None:
        """Prepare, but do not start, an adapter for one installed package build."""
        self._command: tuple[str, ...] = tuple(command)
        self._environment: dict[str, str] = dict(environment)
        self._working_directory: Path = working_directory
        self._stderr: BinaryIO = stderr
        self._build_digest: str = build_digest
        self._process: subprocess.Popen[bytes] | None = None
        self._sequence: int = 0
        self._version: int | None = None
        self._dead: bool = False
        self._closed: bool = False

    @property
    def version(self) -> int | None:
        """The protocol version negotiated at start, or ``None`` before start."""
        return self._version

    @property
    def process_id(self) -> int | None:
        """The adapter's process ID, or ``None`` before start."""
        return None if self._process is None else self._process.pid

    @property
    def alive(self) -> bool:
        """Whether the session can still accept calls."""
        return self._process is not None and not self._dead and not self._closed

    def start(
        self,
        *,
        versions: tuple[int, ...] = PROTOCOL_VERSIONS_SUPPORTED,
        deadline_seconds: float = START_DEADLINE_SECONDS,
    ) -> int:
        """Start the adapter and negotiate the protocol version.

        ``versions`` is what the host offers: the versions this build speaks
        that the package's manifest also declares. The adapter picks one of
        them. Returns the chosen version. Raises ``AdapterFailedError`` when
        the program cannot be started, on any channel fault, or when the
        adapter picks a version that was not offered; the process group is
        terminated in every case.
        """
        if self._process is not None or self._closed:
            raise RuntimeError("adapter session can be started only once")
        try:
            self._process = subprocess.Popen(
                list(self._command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                env=self._environment,
                cwd=self._working_directory,
                start_new_session=True,
                close_fds=True,
            )
        except OSError as error:
            self._dead = True
            raise AdapterFailedError(
                "exited", f"adapter could not be started: {error.strerror}"
            ) from None
        assert self._process.stdin is not None and self._process.stdout is not None
        os.set_blocking(self._process.stdin.fileno(), False)
        os.set_blocking(self._process.stdout.fileno(), False)
        response = self._expect(
            self._exchange(
                HelloRequest(
                    sequence=self._take_sequence(),
                    build_digest=self._build_digest,
                    versions=versions,
                ),
                deadline_seconds,
            ),
            HelloResponse,
        )
        if response.version not in versions:
            self._fail(
                "protocol",
                f"adapter selected version {response.version}, which was not offered",
            )
        self._version = response.version
        return response.version

    def describe(
        self, *, deadline_seconds: float = DEFAULT_CALL_DEADLINE_SECONDS
    ) -> DescribeResponse:
        """Return the package's engine version and the families it claims."""
        return self._expect(
            self._exchange(
                DescribeRequest(
                    sequence=self._take_sequence(), build_digest=self._build_digest
                ),
                deadline_seconds,
            ),
            DescribeResponse,
        )

    def probe(
        self, *, deadline_seconds: float = DEFAULT_CALL_DEADLINE_SECONDS
    ) -> ProbeResponse:
        """Check that the package runs on this node. This never makes a card ready."""
        return self._expect(
            self._exchange(
                ProbeRequest(
                    sequence=self._take_sequence(), build_digest=self._build_digest
                ),
                deadline_seconds,
            ),
            ProbeResponse,
        )

    def inspect(
        self,
        *,
        model: ModelIdentity,
        options: Mapping[str, JsonValue] | None = None,
        deadline_seconds: float = INSPECT_DEADLINE_SECONDS,
    ) -> InspectResponse:
        """Check local checkpoint metadata compatibility under control protocol 2.

        Enforces a bounded timeout; when the adapter misses the deadline, the
        session terminates the hung process group and degrades the verdict to
        ``unknown`` rather than fabricating ``incompatible`` (CM3).
        """
        self._require_protocol_v2("inspect")
        bounded = min(max(deadline_seconds, 0.01), MAX_INSPECT_DEADLINE_SECONDS)
        request = InspectRequest(
            sequence=self._take_sequence(),
            build_digest=self._build_digest,
            model=model,
            options={} if options is None else dict(options),
        )
        try:
            return self._expect(self._exchange(request, bounded), InspectResponse)
        except AdapterFailedError as error:
            if error.reason == "timeout":
                return InspectResponse(
                    sequence=request.sequence,
                    build_digest=self._build_digest,
                    result="unknown",
                    reason_code="inspect_timeout",
                    detail="adapter did not answer inspect within its deadline",
                )
            raise

    def prepare(
        self,
        *,
        model: ModelIdentity,
        prepare_key: str,
        cache_directory: Path | str,
        max_bytes: int,
        options: Mapping[str, JsonValue] | None = None,
        options_digest: str | None = None,
        stop: threading.Event | None = None,
        deadline_seconds: float = PREPARE_DEADLINE_SECONDS,
    ) -> PrepareResponse:
        """Prepare bounded derived cache artifacts outside ``model.directory`` (OP3).

        Protects the immutable model directory from any mutation, enforces
        cancellation and a bounded deadline, verifies that the returned
        ``prepared_directory`` resides inside ``cache_directory``, and checks
        that actual workspace usage stays within ``max_bytes``.
        """
        self._require_protocol_v2("prepare")
        model_root = Path(model.directory)
        cache_root = Path(cache_directory)
        model_resolved = model_root.resolve(strict=False)
        cache_resolved = cache_root.resolve(strict=False)
        if (
            cache_resolved == model_resolved
            or cache_resolved.is_relative_to(model_resolved)
            or model_resolved.is_relative_to(cache_resolved)
        ):
            raise ValueError(
                "prepare cache_directory must not overlap the immutable model directory"
            )
        if stop is not None and stop.is_set():
            self._fail("cancelled", "prepare was cancelled before dispatch")
        cache_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        before = _snapshot_directory(model_root)
        bounded = min(max(deadline_seconds, 0.01), MAX_PREPARE_DEADLINE_SECONDS)
        request = PrepareRequest(
            sequence=self._take_sequence(),
            build_digest=self._build_digest,
            model=model,
            prepare_key=prepare_key,
            cache_directory=str(cache_resolved),
            max_bytes=max_bytes,
            options={} if options is None else dict(options),
            options_digest=options_digest,
        )
        mutated = False
        try:
            response = self._expect(
                self._exchange(request, bounded, stop=stop), PrepareResponse
            )
        except BaseException:
            if _snapshot_directory(model_root) != before:
                mutated = True
            else:
                raise
            response = None  # unreachable when not mutated; handled below
        else:
            if _snapshot_directory(model_root) != before:
                mutated = True

        if mutated:
            self._dead = True
            drained = True
            if self._process is not None:
                drained = terminate_process_group(
                    self._process,
                    grace_seconds=_TERMINATE_GRACE_SECONDS,
                    confirm_members=True,
                )
            if drained:
                shutil.rmtree(cache_root, ignore_errors=True)
            raise AdapterRefusedError(
                "prepare_failed",
                "adapter modified the immutable model directory during prepare",
            )
        assert response is not None

        prepared = Path(response.prepared_directory)
        try:
            if prepared.is_symlink() or not prepared.is_dir():
                raise ValueError("prepared_directory is not a real directory")
            resolved_cache = cache_root.resolve(strict=True)
            resolved_prepared = prepared.resolve(strict=True)
            if not resolved_prepared.is_relative_to(resolved_cache):
                raise ValueError("prepared_directory escaped cache_directory")
            actual_bytes = _measure_prepared_tree(cache_root)
        except (OSError, ValueError) as error:
            shutil.rmtree(cache_root, ignore_errors=True)
            raise AdapterRefusedError("prepare_failed", str(error)) from None

        if response.bytes_used > max_bytes or actual_bytes > max_bytes:
            shutil.rmtree(cache_root, ignore_errors=True)
            raise AdapterRefusedError(
                "prepare_failed",
                f"prepared artifacts exceed max_bytes ({max(response.bytes_used, actual_bytes)} > {max_bytes})",
            )
        return response

    def estimate(
        self,
        *,
        instance_id: str,
        model: ModelIdentity,
        settings: LoadSettings,
        deadline_seconds: float = DEFAULT_CALL_DEADLINE_SECONDS,
    ) -> EstimateResponse:
        """Return the memory an exact model and settings need. Unknown is a legal answer."""
        return self._expect(
            self._exchange(
                EstimateRequest(
                    sequence=self._take_sequence(),
                    build_digest=self._build_digest,
                    instance_id=instance_id,
                    model=model,
                    settings=settings,
                ),
                deadline_seconds,
            ),
            EstimateResponse,
        )

    def load(
        self,
        *,
        instance_id: str,
        model: ModelIdentity,
        settings: LoadSettings,
        deadline_seconds: float = LOAD_DEADLINE_SECONDS,
    ) -> LoadResponse:
        """Load a model. The caller must compare ``applied`` with ``settings``.

        A difference is a failed load: the engine took settings other than
        the ones admitted. The caller stops the instance.
        """
        return self._expect(
            self._exchange(
                LoadRequest(
                    sequence=self._take_sequence(),
                    build_digest=self._build_digest,
                    instance_id=instance_id,
                    model=model,
                    settings=settings,
                ),
                deadline_seconds,
            ),
            LoadResponse,
        )

    def health(
        self,
        *,
        instance_id: str,
        deadline_seconds: float = DEFAULT_CALL_DEADLINE_SECONDS,
    ) -> HealthResponse:
        """Ask whether a loaded instance is still serving."""
        return self._expect(
            self._exchange(
                HealthRequest(
                    sequence=self._take_sequence(),
                    build_digest=self._build_digest,
                    instance_id=instance_id,
                ),
                deadline_seconds,
            ),
            HealthResponse,
        )

    def cancel(
        self,
        *,
        instance_id: str,
        request_id: str,
        deadline_seconds: float = DEFAULT_CALL_DEADLINE_SECONDS,
    ) -> CancelResponse:
        """Cancel one request. The answer comes only after the engine acknowledges."""
        return self._expect(
            self._exchange(
                CancelRequest(
                    sequence=self._take_sequence(),
                    build_digest=self._build_digest,
                    instance_id=instance_id,
                    request_id=request_id,
                ),
                deadline_seconds,
            ),
            CancelResponse,
        )

    def unload(
        self,
        *,
        instance_id: str,
        deadline_seconds: float = DEFAULT_CALL_DEADLINE_SECONDS,
    ) -> UnloadResponse:
        """Release an instance's memory. Reported separately from cancellation."""
        return self._expect(
            self._exchange(
                UnloadRequest(
                    sequence=self._take_sequence(),
                    build_digest=self._build_digest,
                    instance_id=instance_id,
                ),
                deadline_seconds,
            ),
            UnloadResponse,
        )

    def close(self) -> None:
        """Stop the adapter, then terminate its whole process group.

        Idempotent. A graceful stop is attempted first on a healthy session;
        the group is terminated regardless, so engine children cannot outlive
        the session. An unconfirmed group drain raises as
        ``terminate_process_group`` does and keeps its leader unreaped.
        """
        if self._closed:
            return
        process = self._process
        if process is None:
            self._closed = True
            return
        if not self._dead:
            # A failed graceful stop is expected; the group is terminated below.
            # The session is marked closed only afterwards, or the stop itself
            # would be refused as a call on a closed session.
            with contextlib.suppress(
                AdapterFailedError, AdapterRefusedError, ControlProtocolError
            ):
                self._exchange(
                    StopRequest(
                        sequence=self._take_sequence(), build_digest=self._build_digest
                    ),
                    _STOP_DEADLINE_SECONDS,
                )
        self._closed = True
        self._dead = True
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                pipe.close()
        # A failed session already drained its group and reaped the leader; an
        # unreaped leader still owns the group id, so only then is it signalled.
        if process.returncode is None:
            terminate_process_group(
                process,
                grace_seconds=_TERMINATE_GRACE_SECONDS,
                confirm_members=True,
            )

    def _require_protocol_v2(self, call_name: str) -> None:
        if not self.alive:
            raise AdapterFailedError("exited", "adapter session is not running")
        if self._version is None or self._version < 2:
            self._fail(
                "protocol",
                f"{call_name} requires control protocol 2 (negotiated {self._version})",
            )

    def _take_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _expect(self, response: ResponseMessage, kind: type[_Response]) -> _Response:
        if isinstance(response, kind):
            return response
        self._fail(
            "unexpected",
            f"adapter answered {response.type!r} where {kind.__name__} was due",
        )

    def _exchange(
        self,
        request: RequestMessage,
        deadline_seconds: float,
        *,
        stop: threading.Event | None = None,
    ) -> ResponseMessage:
        if not self.alive:
            raise AdapterFailedError("exited", "adapter session is not running")
        deadline = time.monotonic() + deadline_seconds
        try:
            try:
                encoded = encode_frame(request, protocol_version=self._version)
            except ControlProtocolError as error:
                raise AdapterFailedError("protocol", str(error)) from None
            self._write_all(encoded, deadline, stop=stop)
            header = self._read_exact(_LENGTH_BYTES, deadline, stop=stop)
            if header is None:
                raise AdapterFailedError("exited", "adapter closed its channel")
            length = int.from_bytes(header, "big")
            if length > MAX_CONTROL_FRAME_BYTES:
                raise AdapterFailedError(
                    "protocol", f"adapter announced a {length}-byte frame"
                )
            body = self._read_exact(length, deadline, stop=stop)
            if body is None:
                raise AdapterFailedError(
                    "truncated", "adapter closed its channel inside a frame"
                )
            try:
                response = decode_response(body, protocol_version=self._version)
            except ControlProtocolError as error:
                raise AdapterFailedError("protocol", str(error)) from None
            if response.sequence != request.sequence:
                raise AdapterFailedError(
                    "sequence",
                    f"adapter answered sequence {response.sequence} to request {request.sequence}",
                )
            if response.build_digest != self._build_digest:
                raise AdapterFailedError(
                    "identity", "adapter answered for a different package build"
                )
        except AdapterFailedError as error:
            self._fail(error.reason, str(error))
        if isinstance(response, ErrorResponse):
            raise AdapterRefusedError(response.code, response.message)
        return response

    def _fail(self, reason: str, message: str) -> NoReturn:
        """Terminate the group and mark the session dead, then raise."""
        self._dead = True
        if self._process is not None:
            terminate_process_group(
                self._process,
                grace_seconds=_TERMINATE_GRACE_SECONDS,
                confirm_members=True,
            )
        raise AdapterFailedError(reason, message)

    def _write_all(
        self,
        data: bytes,
        deadline: float,
        *,
        stop: threading.Event | None = None,
    ) -> None:
        assert self._process is not None and self._process.stdin is not None
        descriptor = self._process.stdin.fileno()
        view = memoryview(data)
        while view:
            self._wait(descriptor, writable=True, deadline=deadline, stop=stop)
            try:
                written = os.write(descriptor, view[:_CHUNK_BYTES])
            except BlockingIOError:
                continue
            except BrokenPipeError:
                raise AdapterFailedError(
                    "exited", "adapter stopped reading its channel"
                ) from None
            view = view[written:]

    def _read_exact(
        self,
        count: int,
        deadline: float,
        *,
        stop: threading.Event | None = None,
    ) -> bytes | None:
        """Return ``count`` bytes, or ``None`` on a clean end before the first byte."""
        assert self._process is not None and self._process.stdout is not None
        descriptor = self._process.stdout.fileno()
        buffer = bytearray()
        while len(buffer) < count:
            self._wait(descriptor, writable=False, deadline=deadline, stop=stop)
            try:
                chunk = os.read(descriptor, count - len(buffer))
            except BlockingIOError:
                continue
            if not chunk:
                if not buffer:
                    return None
                raise AdapterFailedError(
                    "truncated", "adapter closed its channel inside a frame"
                )
            buffer.extend(chunk)
        return bytes(buffer)

    def _wait(
        self,
        descriptor: int,
        *,
        writable: bool,
        deadline: float,
        stop: threading.Event | None = None,
    ) -> None:
        max_slice = (
            _CANCEL_POLL_SLICE_SECONDS if stop is not None else _SELECT_SLICE_SECONDS
        )
        while True:
            if stop is not None and stop.is_set():
                raise AdapterFailedError("cancelled", "adapter call was cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AdapterFailedError(
                    "timeout", "adapter did not answer within its deadline"
                )
            slice_seconds = min(remaining, max_slice)
            if writable:
                _, ready, _ = select.select([], [descriptor], [], slice_seconds)
            else:
                ready, _, _ = select.select([descriptor], [], [], slice_seconds)
            if ready:
                return
            if (
                self._process is not None
                and observe_process_exit(self._process) is not None
            ):
                # The leader exited; anything still readable is drained first.
                # An exit with nothing left surfaces as EOF on the next read.
                if not writable:
                    ready, _, _ = select.select([descriptor], [], [], 0)
                    if ready:
                        return
                raise AdapterFailedError("exited", "adapter process exited")
