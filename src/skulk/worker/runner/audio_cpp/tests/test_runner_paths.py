# pyright: reportPrivateUsage=false
"""The server must receive the card's loader root for nested bundles."""

import threading
import tomllib
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from skulk.download import download_utils
from skulk.shared.models.model_cards import ModelCard, ModelId
from skulk.shared.tests.model_card_fixtures import fixture_card_path
from skulk.shared.types.chunks import ErrorChunk
from skulk.shared.types.common import CommandId, NodeId
from skulk.shared.types.events import ChunkGenerated, Event
from skulk.shared.types.music import MusicGenerationTaskParams
from skulk.shared.types.node_facts import AudioCppProbe
from skulk.shared.types.tasks import MusicGeneration
from skulk.shared.types.worker.instances import InstanceId
from skulk.shared.types.worker.runners import RunnerRunning
from skulk.utils.channels import MpSender
from skulk.worker.runner.audio_cpp.runner import (
    Runner,
    audio_cpp_binary_for_lane,
    model_directory,
    verify_audio_cpp_launch,
)
from skulk.worker.runner.audio_cpp.server import AudioCppServer


def test_sidecar_launch_rechecks_stamped_build_and_lane(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A replaced binary cannot load under the prior signed build claim."""
    binary = tmp_path / "audiocpp_server"
    binary.write_bytes(b"qualified build")
    expected = f"audio.cpp@sha256:{sha256(binary.read_bytes()).hexdigest()}"

    def ready_probe(_binary: str) -> AudioCppProbe:
        return AudioCppProbe(outcome="ready", computes=("cpu",))

    monkeypatch.setattr(
        "skulk.worker.runner.audio_cpp.runner.probe_audio_cpp",
        ready_probe,
    )
    verify_audio_cpp_launch(binary, expected, "cpu")
    with pytest.raises(RuntimeError, match="lane cuda is no longer usable"):
        verify_audio_cpp_launch(binary, expected, "cuda")
    binary.write_bytes(b"different build")
    with pytest.raises(RuntimeError, match="changed since music placement"):
        verify_audio_cpp_launch(binary, expected, "cpu")


def test_placed_vulkan_build_selects_its_own_executable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The GPU mount survives a separate CPU package and rejects a changed GPU binary."""
    cpu = tmp_path / "cpu" / "audiocpp_server"
    vulkan = tmp_path / "vulkan" / "audiocpp_server"
    cpu.parent.mkdir()
    vulkan.parent.mkdir()
    cpu.write_bytes(b"cpu build")
    vulkan.write_bytes(b"vulkan build")
    monkeypatch.setenv("SKULK_AUDIO_CPP_BIN", str(cpu))
    monkeypatch.setenv("SKULK_AUDIO_CPP_VULKAN_BIN", str(vulkan))

    def ready_probe(binary: str) -> AudioCppProbe:
        return AudioCppProbe(
            outcome="ready",
            computes=("vulkan",) if binary == str(vulkan) else ("cpu",),
        )

    monkeypatch.setattr(
        "skulk.worker.runner.audio_cpp.runner.probe_audio_cpp",
        ready_probe,
    )
    cpu_build = f"audio.cpp@sha256:{sha256(cpu.read_bytes()).hexdigest()}"
    vulkan_build = f"audio.cpp@sha256:{sha256(vulkan.read_bytes()).hexdigest()}"
    assert audio_cpp_binary_for_lane("cpu", cpu_build) == cpu
    assert audio_cpp_binary_for_lane("vulkan", vulkan_build) == vulkan
    vulkan.write_bytes(b"different vulkan build")
    with pytest.raises(RuntimeError, match="no prepared audio.cpp executable matches"):
        audio_cpp_binary_for_lane("vulkan", vulkan_build)


def test_placed_cuda_build_selects_its_own_executable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A GB10 mount cannot silently launch the CPU or Vulkan executable."""
    cpu = tmp_path / "cpu" / "audiocpp_server"
    cuda = tmp_path / "cuda" / "audiocpp_server"
    cpu.parent.mkdir()
    cuda.parent.mkdir()
    cpu.write_bytes(b"cpu build")
    cuda.write_bytes(b"cuda build")
    monkeypatch.setenv("SKULK_AUDIO_CPP_BIN", str(cpu))
    monkeypatch.setenv("SKULK_AUDIO_CPP_CUDA_BIN", str(cuda))

    def ready_probe(binary: str) -> AudioCppProbe:
        return AudioCppProbe(
            outcome="ready",
            computes=("cuda",) if binary == str(cuda) else ("cpu",),
        )

    monkeypatch.setattr(
        "skulk.worker.runner.audio_cpp.runner.probe_audio_cpp",
        ready_probe,
    )
    cuda_build = f"audio.cpp@sha256:{sha256(cuda.read_bytes()).hexdigest()}"
    assert audio_cpp_binary_for_lane("cuda", cuda_build) == cuda
    cuda.write_bytes(b"changed cuda build")
    with pytest.raises(RuntimeError, match="no prepared audio.cpp executable matches"):
        audio_cpp_binary_for_lane("cuda", cuda_build)


def test_ace_step_server_uses_nested_loader_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A repository root would make ACE-Step select the wrong model variant."""
    card_path = fixture_card_path("audio-cpp/ACE-Step1.5-Turbo-BF16")
    card = ModelCard.model_validate(tomllib.loads(card_path.read_text()))
    loader_root = tmp_path / "ACE-Step1.5-GGUF" / "turbo"
    loader_root.mkdir(parents=True)
    artifact = loader_root / "ace-step-1.5-turbo-bf16.gguf"
    artifact.touch()

    def local_model_path(model_id: object, revision: object, root: object) -> Path:
        assert model_id == card.model_id
        assert revision == card.source_revision
        assert root == "ACE-Step1.5-GGUF/turbo"
        return loader_root

    monkeypatch.setattr(download_utils, "build_model_path", local_model_path)
    assert model_directory(card) == loader_root
    assert card.artifact_bundle is not None
    assert (
        download_utils.resolve_artifact_file(
            loader_root,
            card.artifact_bundle.root,
            card.artifact_bundle.files[0].path,
        )
        == artifact
    )


@pytest.mark.parametrize("outcome", ["cancelled", "oversized", "http_error"])
def test_request_stopping_server_restores_it_before_next_admission(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """A queued job survives cancellation or an oversized response."""
    first_alive = True
    first = cast(
        AudioCppServer,
        cast(object, SimpleNamespace(alive=lambda: first_alive, teardown=lambda: None)),
    )
    second = cast(
        AudioCppServer,
        cast(object, SimpleNamespace(alive=lambda: True, teardown=lambda: None)),
    )
    runner = object.__new__(Runner)
    runner.server = first
    runner._status_lock = threading.Lock()
    runner._inflight = 1
    runner.current_status = RunnerRunning()
    runner.model_id = ModelId("audio-cpp/test-music")
    events: list[Event] = []
    runner.event_sender = cast(
        MpSender[Event],
        cast(object, SimpleNamespace(send=events.append)),
    )
    task = MusicGeneration(
        instance_id=InstanceId(),
        command_id=CommandId(),
        owner_node=NodeId("api"),
        task_params=MusicGenerationTaskParams(
            model=str(runner.model_id),
            prompt="piano",
            seconds=20,
        ),
    )
    cancellation_checks = 0
    render_attempts = 0

    def cancelled(_runner: Runner, _id: object) -> bool:
        nonlocal cancellation_checks
        cancellation_checks += 1
        return outcome == "cancelled" and cancellation_checks > 1

    monkeypatch.setattr(Runner, "_is_cancelled", cancelled)

    def render(_runner: Runner, *_args: object) -> None:
        nonlocal first_alive, render_attempts
        render_attempts += 1
        first_alive = False
        # The dispatch loop can poll here while the active request unwinds.
        runner._ensure_server_alive()
        if outcome == "oversized":
            raise ValueError("audio.cpp response exceeds the 90 MiB envelope limit")
        if outcome == "http_error" and render_attempts == 1:
            raise RuntimeError("audio.cpp generation failed: HTTP 503")

    def load_model(_runner: Runner) -> None:
        runner.server = second

    monkeypatch.setattr(Runner, "_render", render)
    monkeypatch.setattr(Runner, "_load_model", load_model)
    if outcome == "http_error":
        with pytest.raises(RuntimeError, match="HTTP 503"):
            runner._generate(task)
        runner._generate(task)
        assert render_attempts == 2
    else:
        runner._generate(task)
    runner._inflight = 0
    runner._ensure_server_alive()
    assert runner.server is second
    if outcome == "oversized":
        assert len(events) == 1
        assert isinstance(events[0], ChunkGenerated)
        assert isinstance(events[0].chunk, ErrorChunk)


def test_windows_missing_job_guard_tears_down_server_before_readiness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A spawned Windows sidecar without kill-on-close job custody must fail closed."""
    from skulk.worker.runner.audio_cpp import server as audio_server

    card_path = fixture_card_path("audio-cpp/ACE-Step1.5-Turbo-BF16")
    card = ModelCard.model_validate(tomllib.loads(card_path.read_text()))
    assert card.music is not None
    binary = tmp_path / "bin" / "audiocpp_server.exe"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"pe")
    specs = tmp_path / "specs.json"
    specs.write_text("{}")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    torn_down: list[bool] = []
    fake_proc = SimpleNamespace(pid=4321, poll=lambda: None)

    def spawn_fake(*_args: object, **_kwargs: object) -> object:
        return fake_proc

    def missing_job(_proc: object) -> None:
        return None

    monkeypatch.setattr(audio_server.sys, "platform", "win32")
    monkeypatch.setattr(audio_server.subprocess, "Popen", spawn_fake)
    monkeypatch.setattr(audio_server, "bind_server_to_runner_lifetime", missing_job)
    sidecar = AudioCppServer(
        binary=binary,
        model_specs=specs,
        model_dir=model_dir,
        music=card.music,
        backend="vulkan",
        work_dir=tmp_path / "work",
    )
    monkeypatch.setattr(sidecar, "teardown", lambda: torn_down.append(True))
    with pytest.raises(RuntimeError, match="Windows lifetime job"):
        sidecar.start()
    assert torn_down == [True]


def test_overlapping_teardown_serializes_through_child_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent teardown() callers must wait until the child process has exited."""
    import subprocess

    from skulk.worker.runner.audio_cpp import server as audio_server

    card_path = fixture_card_path("audio-cpp/ACE-Step1.5-Turbo-BF16")
    card = ModelCard.model_validate(tomllib.loads(card_path.read_text()))
    assert card.music is not None
    sidecar = AudioCppServer(
        binary=tmp_path / "audio-server",
        model_specs=tmp_path / "specs.json",
        model_dir=tmp_path / "model",
        music=card.music,
        backend="cpu",
        work_dir=tmp_path / "work",
    )

    wait_entered = threading.Event()
    allow_exit = threading.Event()
    exited = threading.Event()

    class _SlowChild:
        pid = 54321

        def poll(self) -> int | None:
            return -15 if exited.is_set() else None

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            exited.set()

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            wait_entered.set()
            assert allow_exit.wait(timeout=3.0)
            exited.set()
            return -15

    def _noop_killpg(_pid: int, _sig: int) -> None:
        return None

    monkeypatch.setattr(audio_server.os, "killpg", _noop_killpg, raising=False)
    sidecar.process = cast(subprocess.Popen[bytes], cast(object, _SlowChild()))

    t1 = threading.Thread(target=sidecar.teardown, daemon=True)
    t1.start()
    assert wait_entered.wait(timeout=2.0)
    # While the child is still alive during SIGTERM wait, alive() stays True.
    assert sidecar.alive()

    t2_returned = threading.Event()

    def _second_teardown() -> None:
        sidecar.teardown()
        t2_returned.set()

    t2 = threading.Thread(target=_second_teardown, daemon=True)
    t2.start()
    # Second caller must not return early while the child is still alive.
    assert not t2_returned.wait(timeout=0.15)
    assert sidecar.alive()

    allow_exit.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert not t1.is_alive()
    assert not t2.is_alive()
    assert t2_returned.is_set()
    assert exited.is_set()
    assert not sidecar.alive()
    assert sidecar.process is None


def test_generate_and_concurrent_teardown_join_cancel_watcher_through_slow_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither generate() nor unmount teardown() returns while cancel teardown runs."""
    import contextlib
    import subprocess
    from collections.abc import Iterator

    import httpx

    from skulk.worker.runner.audio_cpp import server as audio_server

    card_path = fixture_card_path("audio-cpp/ACE-Step1.5-Turbo-BF16")
    card = ModelCard.model_validate(tomllib.loads(card_path.read_text()))
    assert card.music is not None
    sidecar = AudioCppServer(
        binary=tmp_path / "audio-server",
        model_specs=tmp_path / "specs.json",
        model_dir=tmp_path / "model",
        music=card.music,
        backend="cpu",
        work_dir=tmp_path / "work",
    )
    sidecar.base_url = "http://127.0.0.1:9999"

    wait_entered = threading.Event()
    allow_exit = threading.Event()
    exited = threading.Event()

    class _SlowChild:
        pid = 54322

        def poll(self) -> int | None:
            return -15 if exited.is_set() else None

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            exited.set()

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            wait_entered.set()
            assert allow_exit.wait(timeout=3.0)
            exited.set()
            return -15

    class _FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        @contextlib.contextmanager
        def stream(self, *args: object, **kwargs: object) -> Iterator[object]:
            del args, kwargs
            assert wait_entered.wait(timeout=2.0)
            raise httpx.ConnectError("connection reset by teardown")
            yield  # pragma: no cover

    def _noop_killpg(_pid: int, _sig: int) -> None:
        return None

    monkeypatch.setattr(audio_server.os, "killpg", _noop_killpg, raising=False)
    monkeypatch.setattr(audio_server.httpx, "Client", _FakeClient)
    sidecar.process = cast(subprocess.Popen[bytes], cast(object, _SlowChild()))

    gen_done = threading.Event()
    unmount_done = threading.Event()
    gen_result: list[object] = []

    def _run_gen() -> None:
        gen_result.append(
            sidecar.generate({"prompt": "piano"}, is_cancelled=lambda: True)
        )
        gen_done.set()

    def _run_unmount() -> None:
        sidecar.teardown()
        unmount_done.set()

    t_gen = threading.Thread(target=_run_gen, daemon=True)
    t_gen.start()
    assert wait_entered.wait(timeout=2.0)

    t_unmount = threading.Thread(target=_run_unmount, daemon=True)
    t_unmount.start()

    # Neither generate() nor the concurrent unmount teardown() may return early.
    assert not gen_done.wait(timeout=0.15)
    assert not unmount_done.wait(timeout=0.15)
    assert not exited.is_set()

    allow_exit.set()
    t_gen.join(timeout=3.0)
    t_unmount.join(timeout=3.0)
    assert gen_done.is_set()
    assert unmount_done.is_set()
    assert exited.is_set()
    assert gen_result == [None]
    assert not sidecar.alive()
    assert sidecar._cancel_watcher is None
