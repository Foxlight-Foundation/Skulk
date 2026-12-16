"""Supervise one loopback-only audio.cpp server for one mounted music model."""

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
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, Final, cast, final

import httpx

from skulk.shared.models.model_cards import MusicCardConfig, MusicModelFamily
from skulk.worker.runner.audio_cpp.adapter import (
    MAX_AUDIO_CPP_RESPONSE_BYTES,
    MusicWav,
    decode_audio_cpp_music_response,
)
from skulk.worker.runner.server_job import (
    ServerJobGuard,
    bind_server_to_runner_lifetime,
)

_STARTUP_SECONDS: Final = 600.0
_REQUEST_SECONDS: Final = 45 * 60.0


def _parent_death_signal() -> None:  # pyright: ignore[reportUnusedFunction]
    """Kill the sidecar if its runner process dies abruptly on Linux."""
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


def server_config(
    *,
    port: int,
    backend: str,
    model_dir: Path,
    music: MusicCardConfig,
    model_specs: Path,
    threads: int = 1,
) -> dict[str, object]:
    """Build a fixed, single-model server config with no management surface."""
    if backend not in {"cpu", "metal", "vulkan", "cuda", "hip"}:
        raise ValueError(f"unsupported audio.cpp backend {backend}")
    if not 1 <= threads <= 8 or (backend != "cpu" and threads != 1):
        raise ValueError("audio.cpp requires 1–8 CPU threads or one accelerator thread")
    if music.family == MusicModelFamily.MiniMaxMusic3:
        session_options = {
            "minimax_music3.language_model_gguf": music.language_model_gguf,
            "minimax_music3.rvq_depth_decoder_gguf": music.rvq_depth_decoder_gguf,
            "minimax_music3.flow_transformer_gguf": music.flow_transformer_gguf,
        }
    else:
        session_options = {}
    return {
        "host": "127.0.0.1",
        "port": port,
        "backend": backend,
        "threads": threads,
        "ui": False,
        "ui_management": False,
        "log_request_body": False,
        "lazy_load": False,
        "max_loaded_models": 1,
        # JSON escaping can expand the public 8k prompt and 20k lyrics beyond
        # their character counts; keep the sidecar bound above that maximum.
        "max_request_body_bytes": 256 * 1024,
        "busy_timeout_ms": 30 * 60 * 1000,
        "model_spec_override": str(model_specs),
        "models": [
            {
                "id": "skulk-music",
                "family": (
                    "minimax_music3"
                    if music.family == MusicModelFamily.MiniMaxMusic3
                    else "ace_step"
                ),
                "path": str(model_dir),
                "task": "gen",
                "mode": "offline",
                "session_options": session_options,
            }
        ],
    }


@final
class AudioCppServer:
    """One supervised sidecar, restricted to the runner's model and backend."""

    _server_job: ServerJobGuard | None = None

    def __init__(
        self,
        *,
        binary: Path,
        model_specs: Path,
        model_dir: Path,
        music: MusicCardConfig,
        backend: str,
        work_dir: Path,
    ) -> None:
        self.binary = binary
        self.model_specs = model_specs
        self.model_dir = model_dir
        self.music = music
        self.backend = backend
        # Upstream forwards this count to ggml inference, not HTTP admission.
        # Bound CPU parallelism and leave a core for the node's control plane;
        # the runner still admits exactly one generation at a time. Accelerator
        # settings stay fixed so their qualified execution does not change.
        self.threads = (
            max(1, min(8, (os.process_cpu_count() or 1) - 1)) if backend == "cpu" else 1
        )
        self.work_dir = work_dir
        self.base_url: str | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self._server_job = None
        self._log: BinaryIO | None = None
        self._lock = threading.Lock()
        self._teardown_lock = threading.Lock()
        self._stopped = threading.Event()
        self._cancel_watcher: threading.Thread | None = None
        self._generate_done: threading.Event | None = None

    def start(self) -> None:
        """Start the sidecar, requiring a healthy model load before ready."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            if self._stopped.is_set():
                raise RuntimeError("audio.cpp startup cancelled")
            port = _free_loopback_port()
            config_path = self.work_dir / "server.json"
            config_path.write_text(
                json.dumps(
                    server_config(
                        port=port,
                        backend=self.backend,
                        model_dir=self.model_dir,
                        music=self.music,
                        model_specs=self.model_specs,
                        threads=self.threads,
                    )
                )
            )
            self.base_url = f"http://127.0.0.1:{port}"
            log = (self.work_dir / "server.log").open("ab")
            command = [str(self.binary), "--config", str(config_path), "--no-ui"]
            env = dict(os.environ)
            if sys.platform == "win32":
                lib_dir = self.binary.parent.parent / "lib"
                if lib_dir.is_dir():
                    existing = env.get("PATH", "")
                    env["PATH"] = (
                        f"{lib_dir}{os.pathsep}{existing}" if existing else str(lib_dir)
                    )
                proc = subprocess.Popen(  # noqa: S603 - pinned executable
                    command,
                    cwd=self.work_dir,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
                )
            else:
                if sys.platform == "darwin":
                    # macOS has no prctl(PDEATHSIG). A tiny parent watchdog owns
                    # the detached server and kills its process group if the
                    # runner is SIGKILLed before teardown can run.
                    command = [
                        sys.executable,
                        str(Path(__file__).with_name("parent_watchdog.py")),
                        str(os.getpid()),
                        *command,
                    ]
                proc = subprocess.Popen(  # noqa: S603 - pinned executable
                    command,
                    cwd=self.work_dir,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    preexec_fn=_parent_death_signal
                    if sys.platform == "linux"
                    else None,
                )
            job = bind_server_to_runner_lifetime(proc)
            with self._lock:
                self.process = proc
                self._server_job = job
                self._log = log
            if self._stopped.is_set():
                self.teardown()
                raise RuntimeError("audio.cpp startup cancelled")
            if sys.platform == "win32" and job is None:
                self.teardown()
                raise RuntimeError(
                    "audio.cpp could not be bound to a Windows lifetime job"
                )
            deadline = time.monotonic() + _STARTUP_SECONDS
            with httpx.Client(timeout=5.0) as client:
                while time.monotonic() < deadline:
                    if self._stopped.is_set():
                        self.teardown()
                        raise RuntimeError("audio.cpp startup cancelled")
                    if not self.alive():
                        if self._stopped.is_set():
                            self._teardown_process()
                            raise RuntimeError("audio.cpp startup cancelled")
                        tail = self.log_tail()
                        self._teardown_process()
                        if self._stopped.is_set():
                            raise RuntimeError("audio.cpp startup cancelled")
                        if "address already in use" in tail.lower():
                            break
                        raise RuntimeError(f"audio.cpp exited during load: {tail}")
                    try:
                        if client.get(f"{self.base_url}/health").status_code == 200:
                            if self._stopped.is_set():
                                self.teardown()
                                raise RuntimeError("audio.cpp startup cancelled")
                            return
                    except httpx.HTTPError:
                        pass
                    if self._stopped.wait(0.5):
                        self.teardown()
                        raise RuntimeError("audio.cpp startup cancelled")
                else:
                    self.teardown()
                    raise RuntimeError(
                        "audio.cpp did not become ready before the load deadline"
                    )
        raise RuntimeError("audio.cpp could not claim a loopback port")

    def alive(self) -> bool:
        """Whether this server process is still running."""
        with self._lock:
            return self.process is not None and self.process.poll() is None

    def log_tail(self) -> str:
        """Return a bounded diagnostic tail without request bodies."""
        with contextlib.suppress(OSError):
            return "\n".join(
                (self.work_dir / "server.log")
                .read_text(errors="replace")
                .splitlines()[-30:]
            )[-4000:]
        return "(no server log)"

    def generate(
        self,
        body: dict[str, object],
        *,
        is_cancelled: Callable[[], bool],
    ) -> MusicWav | None:
        """Run one request, killing this model's server as soon as it is cancelled."""
        if self.base_url is None:
            raise RuntimeError("audio.cpp server has not started")
        done = threading.Event()

        def watch_cancel() -> None:
            while not done.wait(0.1):
                if self._stopped.is_set():
                    return
                if is_cancelled():
                    self.teardown()
                    return

        watcher = threading.Thread(
            target=watch_cancel, name="audio-cpp-cancel", daemon=True
        )
        with self._lock:
            self._generate_done = done
            self._cancel_watcher = watcher
            watcher.start()
        response = bytearray()
        try:
            with (
                httpx.Client(timeout=httpx.Timeout(_REQUEST_SECONDS)) as client,
                client.stream(
                    "POST", f"{self.base_url}/v1/tasks/run", json=body
                ) as stream,
            ):
                stream.raise_for_status()
                for chunk in stream.iter_bytes(1024 * 1024):
                    if is_cancelled():
                        self.teardown()
                        return None
                    if len(response) + len(chunk) > MAX_AUDIO_CPP_RESPONSE_BYTES:
                        self.teardown()
                        raise ValueError(
                            "audio.cpp response exceeds the 90 MiB envelope limit"
                        )
                    response.extend(chunk)
            if is_cancelled():
                self.teardown()
                return None
            return decode_audio_cpp_music_response(bytes(response))
        except httpx.HTTPError as error:
            if is_cancelled():
                return None
            raise RuntimeError(f"audio.cpp generation failed: {error}") from error
        finally:
            done.set()
            # Bound exceeds the 5s SIGTERM + 5s SIGKILL teardown window so a
            # cancel-triggered teardown finishes before generate() unwinds.
            watcher.join(timeout=12.0)
            if self._stopped.is_set():
                # If external teardown started first, wait on _teardown_lock
                # until the child has finished exiting before generate() returns.
                self._teardown_process()
            with self._lock:
                if self._cancel_watcher is watcher and not watcher.is_alive():
                    self._cancel_watcher = None
                if self._generate_done is done:
                    self._generate_done = None

    def _teardown_process(self) -> None:
        """Terminate the current process/job/log without marking this server stopped.

        Serialized end-to-end through child exit so overlapping teardown callers
        (for example, a generation cancellation racing with unmount/election)
        never return while the sidecar still holds GPU memory.
        """
        teardown_lock = cast(
            threading.Lock | None, getattr(self, "_teardown_lock", None)
        )
        state_lock = cast(threading.Lock | None, getattr(self, "_lock", None))
        with teardown_lock if teardown_lock is not None else contextlib.nullcontext():
            with state_lock if state_lock is not None else contextlib.nullcontext():
                process = self.process
                job = self._server_job
                log = self._log
            if process is not None and process.poll() is None:
                if sys.platform == "win32":
                    with contextlib.suppress(OSError):
                        process.terminate()
                else:
                    with contextlib.suppress(OSError):
                        os.killpg(process.pid, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired, InterruptedError):
                    process.wait(timeout=5)
                if process.poll() is None:
                    if sys.platform == "win32":
                        with contextlib.suppress(OSError):
                            process.kill()
                    else:
                        with contextlib.suppress(OSError):
                            os.killpg(process.pid, signal.SIGKILL)
                    with contextlib.suppress(
                        subprocess.TimeoutExpired, InterruptedError
                    ):
                        process.wait(timeout=5)
            process_exited = process is None or process.poll() is not None
            if job is not None and process_exited:
                with contextlib.suppress(Exception):
                    job.close()
            if log is not None:
                with contextlib.suppress(OSError):
                    log.close()
            with state_lock if state_lock is not None else contextlib.nullcontext():
                if process_exited and self.process is process:
                    self.process = None
                if process_exited and self._server_job is job:
                    self._server_job = None
                if self._log is log:
                    self._log = None

    def teardown(self) -> None:
        """Terminate this one model server and its process group."""
        stopped = cast(threading.Event | None, getattr(self, "_stopped", None))
        if stopped is not None:
            stopped.set()
        self._teardown_process()
        state_lock = cast(threading.Lock | None, getattr(self, "_lock", None))
        with state_lock if state_lock is not None else contextlib.nullcontext():
            gen_done = cast(
                threading.Event | None, getattr(self, "_generate_done", None)
            )
            watcher = cast(
                threading.Thread | None, getattr(self, "_cancel_watcher", None)
            )
        if gen_done is not None:
            gen_done.set()
        if watcher is not None and watcher is not threading.current_thread():
            watcher.join(timeout=12.0)
            if not watcher.is_alive():
                with state_lock if state_lock is not None else contextlib.nullcontext():
                    if getattr(self, "_cancel_watcher", None) is watcher:
                        self._cancel_watcher = None
