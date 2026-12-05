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
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A replaced binary cannot load under the prior signed build claim."""
    binary = tmp_path / "audiocpp_server"
    binary.write_bytes(b"qualified build")
    expected = f"audio.cpp@sha256:{sha256(binary.read_bytes()).hexdigest()}"

    def ready_probe(_binary: str) -> AudioCppProbe:
        return AudioCppProbe(outcome="ready", computes=("cpu",))

    monkeypatch.setattr(
        "skulk.worker.runner.audio_cpp.runner.probe_audio_cpp", ready_probe,
    )
    verify_audio_cpp_launch(binary, expected, "cpu")
    with pytest.raises(RuntimeError, match="lane cuda is no longer usable"):
        verify_audio_cpp_launch(binary, expected, "cuda")
    binary.write_bytes(b"different build")
    with pytest.raises(RuntimeError, match="changed since music placement"):
        verify_audio_cpp_launch(binary, expected, "cpu")


def test_placed_vulkan_build_selects_its_own_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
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
        "skulk.worker.runner.audio_cpp.runner.probe_audio_cpp", ready_probe,
    )
    cpu_build = f"audio.cpp@sha256:{sha256(cpu.read_bytes()).hexdigest()}"
    vulkan_build = f"audio.cpp@sha256:{sha256(vulkan.read_bytes()).hexdigest()}"
    assert audio_cpp_binary_for_lane("cpu", cpu_build) == cpu
    assert audio_cpp_binary_for_lane("vulkan", vulkan_build) == vulkan
    vulkan.write_bytes(b"different vulkan build")
    with pytest.raises(RuntimeError, match="no prepared audio.cpp executable matches"):
        audio_cpp_binary_for_lane("vulkan", vulkan_build)


def test_placed_cuda_build_selects_its_own_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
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
        "skulk.worker.runner.audio_cpp.runner.probe_audio_cpp", ready_probe,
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
    assert download_utils.resolve_artifact_file(
        loader_root,
        card.artifact_bundle.root,
        card.artifact_bundle.files[0].path,
    ) == artifact


@pytest.mark.parametrize("outcome", ["cancelled", "oversized", "http_error"])
def test_request_stopping_server_restores_it_before_next_admission(
    monkeypatch: pytest.MonkeyPatch, outcome: str,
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
        MpSender[Event], cast(object, SimpleNamespace(send=events.append)),
    )
    task = MusicGeneration(
        instance_id=InstanceId(), command_id=CommandId(), owner_node=NodeId("api"),
        task_params=MusicGenerationTaskParams(
            model=str(runner.model_id), prompt="piano", seconds=20,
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
    monkeypatch.setattr(
        audio_server, "bind_server_to_runner_lifetime", missing_job
    )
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
