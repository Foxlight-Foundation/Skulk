"""Durable offline staging owned by Skulk, independent of plugin runtime health."""

import asyncio
import contextlib
import hashlib
import json
import os
import sqlite3
import stat
import sys
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from pathlib import Path
from typing import Literal, Self, cast, final
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    model_validator,
)

from skulk.extensions.managed_limits import MAX_RUNTIME_METADATA_BYTES
from skulk.extensions.native_inference_contracts import (
    INFERENCE_READER_VERSIONS,
    inference_cohort,
    inference_profile_readers,
)
from skulk.extensions.runtime_artifacts import (
    Digest,
    QualifiedHost,
    RuntimeTrust,
    VerifiedRuntime,
    canonical_json,
    measure_host,
    verified_artifacts,
    verify_runtime,
)
from skulk.extensions.runtime_files import (
    RuntimeLock,
    acquire_runtime_lock,
    private_directory,
    read_private,
    write_private,
)
from skulk.extensions.runtime_integrity import (
    RuntimePathTooLongError,
    check_generation,
    claim_generation,
    environment_command,
    generation_directory,
    runtime_interpreter,
    runtime_path_excess,
    seal_runtime,
    verify_or_adopt_installed_runtime,
)
from skulk.utils.owned_process import start_owned
from skulk.utils.runtime_files import (
    has_root_authority,
    open_private,
    sync_directory,
)

_INVENTORY = """import importlib.metadata,json,re
def name(d): return re.sub(r"[-_.]+", "-", d.metadata["Name"].lower())
print(json.dumps({name(d):d.version for d in importlib.metadata.distributions()
if name(d) != 'pip'},sort_keys=True))
"""

# The new interpreter imports only its signed binary closure. Manifest admission
# is repeated there so the host reader cannot stand in for a missing runtime ABI.
_NATIVE_READER = """import importlib.metadata,json
from pathlib import Path
import _skulk_capability_kernel as kernel
source=Path('native-manifest.json').read_bytes()
record=kernel.ManagedContract.from_json('Manifest',source.decode())
if record.canonical() != source: raise ValueError('noncanonical native manifest')
print(json.dumps({'version':importlib.metadata.version('skulk-capability-kernel'),
'manifest_digest':record.digest,
'portable':kernel.portable_profile_digest(),
'managed':kernel.managed_profile_digest(),
'handshake':kernel.handshake_profile_digest(),
'transport':kernel.transport_profile_digest()},sort_keys=True))
"""


_CALL_READER = """import importlib.metadata,json
from pathlib import Path
import _skulk_capability_kernel as kernel
source=Path('native-manifest.json').read_bytes()
record=kernel.ManagedContract.from_json('Manifest',source.decode())
if record.canonical() != source: raise ValueError('noncanonical native manifest')
health={'protocol':1,'contract_profile':'skulk.calls/1',
'profile_digest':kernel.calls_profile_digest(),'kind':'health','payload_size':0,
'nonce':'installed-qualification','ready':False,'surfaces':[]}
metadata,body=kernel.decode_call_frame(kernel.encode_call_frame(json.dumps(health),b''))
if json.loads(metadata) != health or body: raise ValueError('installed call codec refused')
print(json.dumps({'version':importlib.metadata.version('skulk-capability-kernel'),
'manifest_digest':record.digest,
'portable':kernel.portable_profile_digest(),
'managed':kernel.managed_profile_digest(),
'handshake':kernel.handshake_profile_digest(),
'transport':kernel.transport_profile_digest(),
'composition':kernel.composition_profile_digest(),
'calls':kernel.calls_profile_digest()},sort_keys=True))
"""


_INFERENCE_READER = """import importlib.metadata,json
from pathlib import Path
import _skulk_capability_kernel as kernel
source=Path('native-manifest.json').read_bytes()
record=kernel.ManagedV2Contract.from_json('Manifest',source.decode())
if record.canonical() != source: raise ValueError('noncanonical inference manifest')
version=importlib.metadata.version('skulk-capability-kernel')
readers=__READERS__[version]
health={'protocol':2,'contract_profile':'skulk.calls/2',
'profile_digest':kernel.calls_v2_profile_digest(),'kind':'health','payload_size':0,
'nonce':'installed-inference','ready':False,'surfaces':[]}
metadata,body=kernel.decode_call_v2_frame(kernel.encode_call_v2_frame(json.dumps(health),b''))
if json.loads(metadata) != health or body: raise ValueError('installed inference codec refused')
print(json.dumps({'version':version,
'manifest_digest':record.digest,
'portable':kernel.portable_v2_profile_digest(),
'managed':kernel.managed_v2_profile_digest(),
'handshake':kernel.handshake_v2_profile_digest(),
'transport':kernel.transport_v2_profile_digest(),
'composition':kernel.composition_v3_profile_digest(),
'calls':kernel.calls_v2_profile_digest(),
'all_profiles':{name:getattr(kernel,reader)() for name,reader in readers}},sort_keys=True))
""".replace(
    "__READERS__",
    repr(
        {
            version: inference_profile_readers(version)
            for version in INFERENCE_READER_VERSIONS
        }
    ),
)


def _check_native_manifest(generation: Path, runtime: VerifiedRuntime) -> None:
    """Refuse changed retained native bytes before launching any generation code."""
    if (native := runtime.native_manifest) is not None and read_private(
        generation / "native-manifest.json", 262144
    ) != native.canonical_json.encode():
        raise ValueError("installed native manifest differs")


def inference_reader_probe() -> str:
    """Return the isolated installer program for the exact issued native reader.

    The program runs inside the signed environment and reports its actual binary
    and manifest identities. Generating it imports no application and grants no
    execution authority; the installer compares its result with signed claims.
    """
    return _INFERENCE_READER


def _without_shared_write(directory: Path) -> None:
    """Remove group and other write permission from a freshly built runtime.

    venv copies its activation scripts' modes from the base Python's
    templates, ignoring the manager's private umask. A uv-managed Python
    installed under Ubuntu's default 0002 umask ships those templates
    group-writable, and the installed-runtime seal refuses any member another
    user could change, so every install on such a host failed. Links are left
    alone: the seal accepts only venv's interpreter aliases and lib64.

    Windows has no such permission to remove. Everything created under the
    owner-only generation folder takes that folder's access, which names the
    account and SYSTEM only, and the seal refuses a member that grants more.
    """
    if sys.platform == "win32":
        return
    # os.walk yields only descendants; the root is created under the caller's
    # umask too, and a terminal install on Ubuntu leaves it group-writable.
    paths = [directory]
    for root, directories, files in os.walk(directory):
        paths.extend(Path(root) / name for name in (*directories, *files))
    for path in paths:
        info = path.lstat()
        if not stat.S_ISLNK(info.st_mode) and info.st_mode & 0o022:
            path.chmod(stat.S_IMODE(info.st_mode) & ~0o022)


_OPERATION_ROW: TypeAdapter[tuple[str, str] | None] = TypeAdapter(
    tuple[str, str] | None
)
_TRUST_ROW: TypeAdapter[tuple[int, str] | None] = TypeAdapter(tuple[int, str] | None)
_DIGEST_ROW: TypeAdapter[tuple[str] | None] = TypeAdapter(tuple[str] | None)
_RUNTIME_DIGEST: TypeAdapter[str] = TypeAdapter(Digest)
_OWNERSHIP_TIMEOUT = 30.0


class RuntimeOperation(BaseModel):
    """Payload-safe durable progress for one offline staging operation."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    operation_id: str = Field(
        pattern=r"^[a-f0-9]{32}$",
        description="Stable operation ID; reconnect reads this operation.",
    )
    runtime_digest: Digest = Field(description="Exact selected signed runtime.")
    state: Literal["staging", "staged", "recovery_required"] = Field(
        description="Durable progress; interrupted work is never replayed implicitly."
    )
    error_code: (
        Literal[
            "installation_interrupted", "installation_failed", "runtime_path_too_long"
        ]
        | None
    ) = Field(
        default=None,
        description="Sanitized failure class; raw output stays host-local.",
    )
    path_excess: int | None = Field(
        default=None,
        ge=1,
        le=32767,
        description="With runtime_path_too_long only: how many characters too long the runtime's deepest path would be.",
    )

    @model_validator(mode="after")
    def excess_names_one_failure(self) -> Self:
        """The count belongs to the path refusal and to nothing else."""
        if (self.error_code == "runtime_path_too_long") != (
            self.path_excess is not None
        ):
            raise ValueError("runtime operation path excess differs")
        return self


async def finish_runtime_work[Value](task: asyncio.Task[Value]) -> Value:
    """Finish owned asynchronous work before propagating caller cancellation."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


async def _execute(
    arguments: tuple[str, ...], directory: Path, lock: RuntimeLock, timeout: float
) -> bytes:
    async def owned() -> bytes:
        child = await start_owned(arguments, cwd=directory, lock=lock)
        output = bytearray()
        try:
            async with asyncio.timeout(timeout):
                while block := await child.stdout.read(16384):
                    output.extend(block)
                    if len(output) > 262144:
                        raise ValueError("runtime installer output exceeds bound")
                await child.wait()
            if child.returncode != 0:
                raise ValueError("runtime installer failed")
            return bytes(output)
        except (OSError, ValueError, TimeoutError):
            write_private(directory / "installer-evidence.log", bytes(output[:262144]))
            raise
        finally:
            try:
                if child.returncode is None:
                    child.kill()
                await finish_runtime_work(asyncio.create_task(child.wait()))
            finally:
                await finish_runtime_work(asyncio.create_task(child.close()))

    return await finish_runtime_work(asyncio.create_task(owned()))


@final
class RuntimeInstaller:
    """Verify and stage complete runtimes without importing their SDKs.

    Each generation is installed at its final path to preserve virtual-environment
    shebangs. Only a fsynced completion record publishes it as staged. Logical
    plugin state, active selection and independently supervised cleanup are not
    modified by staging. Trust is read from protected local owner provisioning.
    """

    def __init__(self, root: Path) -> None:
        """Select stable nonroot service storage and initialize a protected journal."""
        if has_root_authority():
            raise ValueError("runtime installer must run without root authority")
        private_directory(root)
        self.root = root.resolve()
        self.installer = self.root / "installer"
        private_directory(self.installer)
        self.database = self.installer / "operations.sqlite3"
        try:
            os.close(open_private(self.database, os.O_RDWR | os.O_CREAT))
        except ValueError:
            raise ValueError("runtime journal must be owner-only") from None
        with self._connect() as connection:
            connection.executescript(
                "CREATE TABLE IF NOT EXISTS operations "
                "(id TEXT PRIMARY KEY, digest TEXT NOT NULL, record TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS trust_floor "
                "(singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision INTEGER NOT NULL, digest TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS releases "
                "(bundle TEXT NOT NULL, sequence INTEGER NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(bundle,sequence));"
            )

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=5)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            with connection:
                yield connection
        finally:
            connection.close()

    def _save(self, operation: RuntimeOperation) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO operations VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record",
                (
                    operation.operation_id,
                    operation.runtime_digest,
                    operation.model_dump_json(),
                ),
            )

    def operation(self, operation_id: str) -> RuntimeOperation:
        """Read retained operation progress without starting or replaying work."""
        with self._connect() as connection:
            row = _OPERATION_ROW.validate_python(
                cast(
                    object,
                    connection.execute(
                        "SELECT digest,record FROM operations WHERE id=?",
                        (operation_id,),
                    ).fetchone(),
                ),
                strict=True,
            )
        if row is None:
            raise LookupError("runtime operation not found")
        operation = RuntimeOperation.model_validate_json(row[1])
        if operation.operation_id != operation_id or operation.runtime_digest != row[0]:
            raise ValueError("runtime operation journal is inconsistent")
        return operation

    def _verify(
        self, metadata: bytes, host: QualifiedHost, *, check_dates: bool
    ) -> VerifiedRuntime:
        trust = RuntimeTrust.model_validate_json(
            read_private(self.root / "publisher-trust.json")
        )
        trust_digest = hashlib.sha256(
            canonical_json(trust.model_dump(mode="json"))
        ).hexdigest()
        with self._connect() as connection:
            prior = _TRUST_ROW.validate_python(
                cast(
                    object,
                    connection.execute(
                        "SELECT revision,digest FROM trust_floor WHERE singleton=1"
                    ).fetchone(),
                ),
                strict=True,
            )
            if prior is not None and (
                trust.revision < prior[0]
                or (trust.revision == prior[0] and trust_digest != prior[1])
            ):
                raise ValueError("runtime trust rollback or equivocation refused")
            # Trust is local owner authority, independent of release validity.
            # Even a refused artifact must not let an older trust view return.
            connection.execute(
                "INSERT INTO trust_floor VALUES (1,?,?) ON CONFLICT(singleton) DO UPDATE SET revision=excluded.revision,digest=excluded.digest",
                (trust.revision, trust_digest),
            )
        runtime = verify_runtime(
            metadata, trust, host, now=int(time.time()), check_dates=check_dates
        )
        with self._connect() as connection:
            release = runtime.claims.release
            previous = _DIGEST_ROW.validate_python(
                cast(
                    object,
                    connection.execute(
                        "SELECT digest FROM releases WHERE bundle=? AND sequence=?",
                        (release.manifest.bundle_id, release.sequence),
                    ).fetchone(),
                ),
                strict=True,
            )
            if previous is not None and previous[0] != runtime.digest:
                raise ValueError("runtime release sequence equivocation refused")
            connection.execute(
                "INSERT OR IGNORE INTO releases VALUES (?,?,?)",
                (release.manifest.bundle_id, release.sequence, runtime.digest),
            )
        return runtime

    @contextlib.asynccontextmanager
    async def locked_generation(
        self,
        runtime_digest: str,
        *,
        inherit_on_exec: bool = False,
        wait_for_ownership: bool = False,
        check_dates: bool = False,
        verify_files: bool = True,
        known_host: QualifiedHost | None = None,
    ) -> AsyncIterator[tuple[VerifiedRuntime, QualifiedHost]]:
        """Hold installation ownership around a fully verified staged generation.

        Verify trust, current host, cached artifacts and installed files without
        executing plugin code. Activation callers retain this fence through their
        local state transition. Cancellation waits for file verification to finish.
        Explicit local setup may inherit the fence across exec until its terminal
        process exits; ordinary owners and verification callers do not inherit it.
        Local entrypoints may wait up to 30 seconds for ownership before any
        verification or execution; no command is retried after acquiring the lock.
        A generation whose only difference is a moved or updated base interpreter
        of the same Python minor version is re-pointed at the running interpreter
        and resealed when verification fails, so an application update keeps
        installed plugins.
        A staged generation was admitted inside its dates, so by default its
        trust and release dates no longer apply: an installed capability keeps
        running and restarting after them and only revocation stops it. Pass
        check_dates=True where a generation is being newly introduced, such as
        activating one that is not the current selection.
        Pass verify_files=False only during periodic revalidation of an already
        spawned owner to recheck publisher trust, revocations, and selection
        without re-hashing every installed venv file every 30 seconds.
        """
        digest = _RUNTIME_DIGEST.validate_python(runtime_digest, strict=True)
        lock = await self._ownership_lock(wait_for_ownership)
        try:
            generation = generation_directory(self.root, digest)

            async def inspect() -> tuple[VerifiedRuntime, QualifiedHost]:
                if not generation.is_dir():
                    raise FileNotFoundError("staged generation is unavailable")
                private_directory(self.root / "generations")
                check_generation(generation, digest)
                private_directory(generation)
                host = (
                    known_host
                    if (not verify_files and known_host is not None)
                    else await asyncio.to_thread(measure_host)
                )
                runtime = self._verify(
                    read_private(
                        generation / "staged.json", MAX_RUNTIME_METADATA_BYTES
                    ),
                    host,
                    check_dates=check_dates,
                )
                if runtime.digest != digest:
                    raise ValueError("staged runtime identity differs")
                _check_native_manifest(generation, runtime)
                if not verify_files:
                    return runtime, host
                await asyncio.to_thread(
                    verified_artifacts, runtime, generation / "artifacts"
                )
                await asyncio.to_thread(
                    verify_or_adopt_installed_runtime, generation, digest
                )
                current_host = await asyncio.to_thread(measure_host)
                self._verify(runtime.metadata, current_host, check_dates=check_dates)
                return runtime, current_host

            verified = await finish_runtime_work(asyncio.create_task(inspect()))
            if inherit_on_exec:
                os.set_inheritable(lock.descriptor, True)
            yield verified
        finally:
            lock.close()

    async def inspect_metadata(
        self, metadata: bytes, *, check_dates: bool = True
    ) -> VerifiedRuntime:
        """Verify signed metadata and trust floors without downloading or executing code.

        Inspection has no effects, so it waits briefly for the fence that an
        owner start's verification holds moments after an activation rather
        than refusing the read that follows one; past that it is the same
        refusal as before, since a long-held fence means real work.
        Release review and download keep the default check_dates=True. Reading
        the selected installed generation passes False, so its dates no longer
        apply and only revocation refuses it (see ``locked_generation``).
        """
        lock = await acquire_runtime_lock(
            self.installer, wait_seconds=2.0, poll_seconds=0.1
        )
        try:
            host = await asyncio.to_thread(measure_host)
            return self._verify(metadata, host, check_dates=check_dates)
        finally:
            lock.close()

    def check_path_room(
        self, runtime: VerifiedRuntime, supplied: Mapping[str, bytes] | None = None
    ) -> None:
        """Refuse a runtime whose files this machine's path limit could not hold.

        Called before anything is downloaded or written, so a refusal leaves
        no partial generation behind. Only a Windows machine without long
        paths has such a limit; everywhere else this returns at once.

        Args:
            runtime: The verified runtime that would be installed.
            supplied: Its artifacts by name, when they are at hand. With them
                every file of every wheel is counted; without them, everything
                that is known before a download.

        Raises:
            RuntimePathTooLongError: The deepest path would be too long. It
                carries by how many characters.
        """
        if supplied is None:
            names: tuple[str, ...] = (
                "bundle.pyz",
                *(wheel.filename for wheel in runtime.claims.wheels),
            )
            wheels: tuple[bytes, ...] = ()
        else:
            names = tuple(supplied)
            wheels = tuple(
                content for name, content in supplied.items() if name.endswith(".whl")
            )
        excess = runtime_path_excess(
            generation_directory(self.root, runtime.digest), names, wheels
        )
        if excess:
            raise RuntimePathTooLongError(excess)

    async def _ownership_lock(self, wait_for_ownership: bool) -> RuntimeLock:
        # Supervisor verification briefly shares this lock. Wait only before
        # staging or local entrypoint execution has any effects. Retrying either
        # operation itself could replay partially completed work.
        async with asyncio.timeout(_OWNERSHIP_TIMEOUT):
            while True:
                try:
                    return RuntimeLock(self.installer)
                except BlockingIOError:
                    if not wait_for_ownership:
                        raise
                    await asyncio.sleep(0.1)

    async def stage(
        self,
        metadata: bytes,
        artifacts: Path,
        *,
        operation_id: str | None = None,
        recover: bool = False,
        wait_for_ownership: bool = False,
    ) -> RuntimeOperation:
        """Stage one verified artifact set offline with a reconnectable operation ID.

        A reused ID must name the same digest. Failed or interrupted operations
        return recovery_required and cannot spawn another installer implicitly.
        Callers must persist the returned ID; a new browser connection reads
        operation status instead of resubmitting installation.
        Explicit recovery preserves incomplete generations as evidence before
        rebuilding the same signed bytes. Selected or completed generations are
        never moved or resealed by recovery; only interpreter adoption reseals
        one, and it changes nothing but the interpreter links and pyvenv.cfg.
        Managed downloads may set wait_for_ownership to wait up to 30 seconds
        for a competing local lock before any staging effects. Verification
        runs after ownership is acquired; cancellation while waiting is safe.
        """
        if recover and operation_id is None:
            raise ValueError("recovery requires the original operation ID")
        lock = await self._ownership_lock(wait_for_ownership)
        operation: RuntimeOperation | None = None
        record_started = False
        try:
            host = await asyncio.to_thread(measure_host)
            runtime = self._verify(metadata, host, check_dates=True)
            operation = RuntimeOperation(
                operation_id=operation_id or uuid4().hex,
                runtime_digest=runtime.digest,
                state="staging",
            )
            try:
                prior = self.operation(operation.operation_id)
            except LookupError:
                prior = None
            if prior is not None:
                if prior.runtime_digest != runtime.digest:
                    raise ValueError("operation identity differs")
                if prior.state != "staged" and not recover:
                    interrupted = prior.model_copy(
                        update={
                            "state": "recovery_required",
                            "error_code": prior.error_code
                            or "installation_interrupted",
                        }
                    )
                    self._save(interrupted)
                    return interrupted
            self._save(operation)
            record_started = True
            private_directory(self.root / "generations")
            generation = generation_directory(self.root, runtime.digest)
            # Before recovery moves an incomplete generation aside, and before
            # anything is written: a folder another runtime holds is refused.
            check_generation(generation, runtime.digest)
            if generation.exists() and not (generation / "staged.json").exists():
                if recover:
                    self._retain_incomplete(generation, prior or operation)
                else:
                    operation = operation.model_copy(
                        update={
                            "state": "recovery_required",
                            "error_code": "installation_interrupted",
                        }
                    )
                    self._save(operation)
                    return operation

            staged_operation = operation.model_copy(update={"state": "staged"})

            async def prepare() -> RuntimeOperation:
                self._verify(metadata, host, check_dates=True)
                if generation.exists():
                    private_directory(generation)
                    if (
                        read_private(
                            generation / "staged.json", MAX_RUNTIME_METADATA_BYTES
                        )
                        != runtime.metadata
                    ):
                        raise ValueError("runtime completion record differs")
                    _check_native_manifest(generation, runtime)
                    await asyncio.to_thread(
                        verified_artifacts, runtime, generation / "artifacts"
                    )
                    await asyncio.to_thread(
                        verify_or_adopt_installed_runtime, generation, runtime.digest
                    )
                else:
                    supplied = await asyncio.to_thread(
                        verified_artifacts, runtime, artifacts
                    )
                    # With the wheels at hand every file is counted, before
                    # the generation folder exists.
                    await asyncio.to_thread(self.check_path_room, runtime, supplied)
                    private_directory(self.root / "generations")
                    claim_generation(generation, runtime.digest)
                    artifact_directory = generation / "artifacts"
                    private_directory(artifact_directory)
                    for name, content in supplied.items():
                        write_private(artifact_directory / name, content)
                    if (native := runtime.native_manifest) is not None:
                        write_private(
                            generation / "native-manifest.json",
                            native.canonical_json.encode(),
                        )
                    write_private(
                        generation / "requirements.txt",
                        "".join(
                            f"./artifacts/{wheel.filename} --hash=sha256:{wheel.sha256}\n"
                            for wheel in runtime.claims.wheels
                        ).encode(),
                    )
                    await _execute(
                        environment_command(generation / "runtime"),
                        generation,
                        lock,
                        120,
                    )
                    python = str(runtime_interpreter(generation / "runtime"))
                    await _execute(
                        (
                            python,
                            "-I",
                            "-B",
                            "-m",
                            "pip",
                            "--isolated",
                            "--disable-pip-version-check",
                            "--no-cache-dir",
                            "install",
                            "--no-index",
                            "--no-deps",
                            "--require-hashes",
                            "--only-binary=:all:",
                            "--no-compile",
                            "-r",
                            "requirements.txt",
                        ),
                        generation,
                        lock,
                        120,
                    )
                    await asyncio.to_thread(
                        _without_shared_write, generation / "runtime"
                    )
                python = str(runtime_interpreter(generation / "runtime"))
                await _execute(
                    (python, "-I", "-B", "-m", "pip", "--isolated", "check"),
                    generation,
                    lock,
                    30,
                )
                inventory = await _execute(
                    (python, "-I", "-B", "-c", _INVENTORY), generation, lock, 30
                )
                if json.loads(inventory) != runtime.inventory:
                    raise ValueError("installed runtime inventory differs")
                if (native := runtime.native_manifest) is not None:
                    reader = (
                        inference_reader_probe()
                        if runtime.claims.protocol == 5
                        else _CALL_READER
                        if runtime.claims.protocol == 4
                        else _NATIVE_READER
                    )
                    observed = await _execute(
                        (python, "-I", "-B", "-c", reader), generation, lock, 30
                    )
                    payload = TypeAdapter(dict[str, JsonValue]).validate_json(
                        runtime.payload
                    )
                    profiles = TypeAdapter(dict[str, JsonValue]).validate_python(
                        payload["kernel"], strict=True
                    )
                    expected = {
                        name: value
                        for name, value in profiles.items()
                        if name != "source_commit"
                    }
                    expected["manifest_digest"] = native.digest
                    if runtime.claims.protocol == 5:
                        entries = TypeAdapter(
                            list[dict[str, JsonValue]]
                        ).validate_python(
                            inference_cohort(
                                TypeAdapter(str).validate_python(
                                    profiles["version"], strict=True
                                )
                            )["profiles"],
                            strict=True,
                        )
                        expected["all_profiles"] = {
                            TypeAdapter(str).validate_python(
                                entry["profile"], strict=True
                            ): entry["profile_digest"]
                            for entry in entries
                        }
                    if (
                        TypeAdapter(dict[str, JsonValue]).validate_json(observed)
                        != expected
                    ):
                        raise ValueError("installed native reader identity differs")
                self._verify(
                    metadata, await asyncio.to_thread(measure_host), check_dates=True
                )
                if not (generation / "staged.json").exists():
                    await asyncio.to_thread(seal_runtime, generation, runtime.digest)
                write_private(generation / "staged.json", runtime.metadata)
                # Completion belongs to the owned work, not the waiting browser
                # or terminal. A cancelled waiter must still see staged on reconnect.
                self._save(staged_operation)
                return staged_operation

            return await finish_runtime_work(asyncio.create_task(prepare()))
        except (OSError, ValueError, TimeoutError, asyncio.CancelledError) as error:
            if (
                operation is not None
                and record_started
                and not (
                    isinstance(error, asyncio.CancelledError)
                    and self.operation(operation.operation_id).state == "staged"
                )
            ):
                # A path that is too long is named, with its count, so that
                # every surface can say what to change. Anything else stays
                # the general failure.
                excess = (
                    error.excess if isinstance(error, RuntimePathTooLongError) else None
                )
                self._save(
                    operation.model_copy(
                        update={
                            "state": "recovery_required",
                            "error_code": "installation_failed"
                            if excess is None
                            else "runtime_path_too_long",
                            "path_excess": excess,
                        }
                    )
                )
            raise
        finally:
            lock.close()

    def _retain_incomplete(self, generation: Path, operation: RuntimeOperation) -> None:
        # The installer fence excludes surviving pip/venv processes. A selected
        # runtime or pending activation must never be repaired underneath an owner.
        for path in (
            self.root / "runtime-selection.json",
            self.root / "lifecycle-operations" / "pending.json",
            self.installer / "selections" / "pending.json",
        ):
            try:
                record = TypeAdapter(dict[str, JsonValue]).validate_json(
                    read_private(path)
                )
            except FileNotFoundError:
                continue
            selection = record.get("selection", record)
            if not isinstance(selection, dict) or not isinstance(
                selection.get("runtime_digest"), str
            ):
                raise ValueError("selection state requires recovery first")
            if selection["runtime_digest"] == operation.runtime_digest:
                raise ValueError("selected runtime cannot be rebuilt in place")
        private_directory(generation)
        history = self.installer / "recovery" / operation.operation_id / uuid4().hex
        private_directory(history)
        write_private(history / "operation.json", operation.model_dump_json().encode())
        os.rename(generation, history / "generation")
        for directory in (generation.parent, history):
            sync_directory(directory)
