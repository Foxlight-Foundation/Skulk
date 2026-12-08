"""Supervise one loopback-only audio.cpp server for one mounted speech model."""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import BinaryIO, Final, Literal, cast, final

import httpx

from skulk.worker.runner.server_job import (
    WINDOWS_CREATE_SUSPENDED,
    ServerJobGuard,
    bind_server_to_runner_lifetime,
    resume_server_process,
)

_STARTUP_SECONDS: Final = 600.0
_MAX_REQUEST_BODY_BYTES: Final = 256 * 1024 * 1024
_BUSY_TIMEOUT_MILLISECONDS: Final = 10 * 60 * 1000
_LIVE_TOTAL_MILLISECONDS: Final = 60 * 60 * 1000

SpeechServerKind = Literal["tts", "stt"]

PRIMARY_MODEL_ID: Final = "skulk-speech"
"""Entry every ordinary request names: synthesis, or whole-file transcription."""

STREAMING_MODEL_ID: Final = "skulk-speech-stream"
"""Second entry of a streaming transcription model, for incremental sessions."""


def _parent_death_signal() -> None:  # pyright: ignore[reportUnusedFunction]
    """Kill the server if its runner process dies abruptly on Linux."""
    if sys.platform != "linux":
        return
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0)


def _free_loopback_port() -> int:
    """Choose an ephemeral loopback port; health polling detects a lost race."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        address = cast("tuple[str, int]", probe.getsockname())
        return address[1]


def speech_server_config(
    *,
    port: int,
    backend: str,
    model_path: Path,
    family: str,
    kind: SpeechServerKind,
    streaming: bool,
    model_specs: Path,
    threads: int,
) -> dict[str, object]:
    """Return the server configuration for one speech model.

    A synthesis model gets one entry, in streaming mode when the model
    streams: one session then serves both streamed and complete responses.
    A transcription model gets a whole-file entry and, when it streams, a
    second entry in streaming mode. At most one entry's weights are resident,
    so memory is what placement admitted for one copy of the model; a request
    for the other entry loads it and unloads the idle one.

    Args:
        port: Loopback port to listen on.
        backend: audio.cpp backend name: ``cpu``, ``vulkan`` or ``cuda``.
        model_path: The staged GGUF file.
        family: audio.cpp model family the file belongs to.
        kind: Whether the model synthesizes or transcribes.
        streaming: Whether the model has a streaming mode Skulk should use.
        model_specs: Directory of the pinned model specs.
        threads: Inference thread count.
    """
    if backend not in {"cpu", "vulkan", "cuda"}:
        raise ValueError(f"unsupported audio.cpp speech backend {backend}")

    def entry(model_id: str, mode: str) -> dict[str, object]:
        return {
            "id": model_id,
            "family": family,
            "path": str(model_path),
            "task": "tts" if kind == "tts" else "asr",
            "mode": mode,
        }

    if kind == "tts":
        models = [entry(PRIMARY_MODEL_ID, "streaming" if streaming else "offline")]
    else:
        models = [entry(PRIMARY_MODEL_ID, "offline")]
        if streaming:
            # A live session holds the model for as long as its audio lasts.
            # The server's ten-minute default suits one dictation; an hour
            # covers a long capture and still ends an abandoned one.
            models.append(
                {
                    **entry(STREAMING_MODEL_ID, "streaming"),
                    "live_ingest": {"total_timeout_ms": _LIVE_TOTAL_MILLISECONDS},
                }
            )
    return {
        "host": "127.0.0.1",
        "port": port,
        "backend": backend,
        "device": 0,
        "threads": threads,
        "lazy_load": False,
        "max_loaded_models": 1,
        "max_request_body_bytes": _MAX_REQUEST_BODY_BYTES,
        "busy_timeout_ms": _BUSY_TIMEOUT_MILLISECONDS,
        "model_spec_override": str(model_specs),
        "models": models,
    }


@final
class AudioCppSpeechServer:
    """One supervised audio.cpp process bound to the runner's model and lane."""

    def __init__(
        self,
        *,
        binary: Path,
        model_specs: Path,
        model_path: Path,
        family: str,
        kind: SpeechServerKind,
        streaming: bool,
        backend: str,
        work_dir: Path,
    ) -> None:
        self.binary = binary
        self.model_specs = model_specs
        self.model_path = model_path
        self.family = family
        self.kind: SpeechServerKind = kind
        self.streaming = streaming
        self.backend = backend
        # The thread count goes to ggml inference, not to request admission.
        # Bound CPU parallelism and leave a core for the node's control plane;
        # a GPU lane computes on the device and needs one host thread.
        self.threads = (
            max(1, min(8, (os.process_cpu_count() or 1) - 1)) if backend == "cpu" else 1
        )
        self.work_dir = work_dir
        self.port: int | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self._server_job: ServerJobGuard | None = None
        self._log: BinaryIO | None = None
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        """Return the running server's loopback address."""
        if self.port is None:
            raise RuntimeError("the audio.cpp speech server has not been started")
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        """Start the server and return once it has loaded the model.

        Raises:
            RuntimeError: The process exited during load, did not become
                ready before the deadline, or could not claim a port.
        """
        # Owner-only: the directory holds this model's server log and the
        # reference recordings callers upload.
        if sys.platform == "win32":
            from skulk.utils.runtime_files import private_directory

            private_directory(self.work_dir)
        else:
            self.work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.work_dir.chmod(0o700)
        for _ in range(3):
            port = _free_loopback_port()
            config_path = self.work_dir / "server.json"
            config_path.write_text(
                json.dumps(
                    speech_server_config(
                        port=port,
                        backend=self.backend,
                        model_path=self.model_path,
                        family=self.family,
                        kind=self.kind,
                        streaming=self.streaming,
                        model_specs=self.model_specs,
                        threads=self.threads,
                    )
                )
            )
            self.port = port
            log = (self.work_dir / "server.log").open("ab")
            self._log = log
            command = [str(self.binary), "--config", str(config_path), "--no-ui"]
            if sys.platform == "darwin":
                # macOS has no prctl(PDEATHSIG). The music engine's parent
                # watchdog owns the detached server and ends its process group
                # if the runner is killed before teardown can run.
                from skulk.worker.runner.audio_cpp import parent_watchdog

                command = [
                    sys.executable,
                    str(Path(parent_watchdog.__file__)),
                    str(os.getpid()),
                    *command,
                ]
            from skulk.provisioning.audio_cpp_speech import (
                speech_server_environment,
            )

            env = speech_server_environment(binary=self.binary)
            if sys.platform == "win32":
                self.process = subprocess.Popen(  # noqa: S603 - pinned executable
                    command,
                    cwd=self.work_dir,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    | WINDOWS_CREATE_SUSPENDED,
                )
                self._server_job = bind_server_to_runner_lifetime(self.process)
                if self._server_job is None:
                    self.teardown()
                    raise RuntimeError(
                        "the audio.cpp speech server could not be bound to a Windows lifetime job"
                    )
                try:
                    resume_server_process(self.process)
                except OSError as error:
                    self.teardown()
                    raise RuntimeError(
                        f"the audio.cpp speech server could not be resumed: {error}"
                    ) from error
            else:
                self.process = subprocess.Popen(  # noqa: S603 - pinned executable
                    command,
                    cwd=self.work_dir,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    preexec_fn=_parent_death_signal if sys.platform == "linux" else None,
                )
            deadline = time.monotonic() + _STARTUP_SECONDS
            claimed = True
            with httpx.Client(timeout=5.0) as client:
                while time.monotonic() < deadline:
                    if not self.alive():
                        tail = self.log_tail()
                        self.teardown()
                        if "address already in use" in tail.lower():
                            claimed = False
                            break
                        raise RuntimeError(
                            f"the audio.cpp speech server exited during load: {tail}"
                        )
                    try:
                        if client.get(f"{self.base_url}/health").status_code == 200:
                            return
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.25)
            if claimed:
                self.teardown()
                raise RuntimeError(
                    "the audio.cpp speech server did not become ready before "
                    "the load deadline"
                )
        raise RuntimeError("the audio.cpp speech server could not claim a loopback port")

    def alive(self) -> bool:
        """Whether this server process is still running."""
        with self._lock:
            return self.process is not None and self.process.poll() is None

    def log_tail(self) -> str:
        """Return a bounded diagnostic tail of the server's own log."""
        with contextlib.suppress(OSError):
            return "\n".join(
                (self.work_dir / "server.log")
                .read_text(errors="replace")
                .splitlines()[-30:]
            )[-4000:]
        return "(no server log)"

    def teardown(self) -> None:
        """Terminate the server and its process group."""
        with self._lock:
            process = self.process
            self.process = None
            job = self._server_job
            self._server_job = None
        if process is not None and process.poll() is None:
            if sys.platform == "win32":
                if job is not None:
                    with contextlib.suppress(OSError):
                        job.close()
                    job = None
                if process.poll() is None:
                    with contextlib.suppress(OSError):
                        process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, InterruptedError):
                    process.wait(timeout=5)
            else:
                with contextlib.suppress(OSError):
                    os.killpg(process.pid, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired, InterruptedError):
                    process.wait(timeout=5)
                if process.poll() is None:
                    with contextlib.suppress(OSError):
                        os.killpg(process.pid, signal.SIGKILL)
                    with contextlib.suppress(subprocess.TimeoutExpired, InterruptedError):
                        process.wait(timeout=5)
        if job is not None:
            with contextlib.suppress(OSError):
                job.close()
        log = self._log
        self._log = None
        if log is not None:
            log.close()
