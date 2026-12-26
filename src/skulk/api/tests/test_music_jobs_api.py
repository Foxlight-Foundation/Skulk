# pyright: reportPrivateUsage=false, reportAny=false
"""Music HTTP and OUTPUT_MEDIA lifecycle contracts, including arrival races."""

from __future__ import annotations

import hashlib
import io
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import AsyncMock

import anyio
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import skulk.api.main as api_module
from skulk.api.main import API
from skulk.api.music_jobs import MusicJob, MusicJobRegistry
from skulk.api.types.api import (
    CreateInstanceParams,
    MusicCreateRequest,
    PlaceInstanceParams,
)
from skulk.api.video_store import VideoStore
from skulk.routing.output_media import (
    OutputMediaPacket,
    output_media_for_api,
    output_media_for_worker,
)
from skulk.routing.router import OutboundPacket, TopicRouter
from skulk.routing.topics import OUTPUT_MEDIA
from skulk.shared.backends import (
    AUDIO_CPP_CUDA_BUILDS_BY_ARCHITECTURE,
    GB10_AUDIO_CPP_CUDA_BUILD,
    L40S_AUDIO_CPP_CUDA_BUILD,
    WINDOWS_AUDIO_CPP_CUDA_BUILD,
)
from skulk.shared.models.model_cards import ModelCard, ModelId
from skulk.shared.topology import Topology
from skulk.shared.types.chunks import MusicChunk
from skulk.shared.types.commands import (
    CreateInstance,
    MusicGeneration,
    PlaceInstance,
    PrepareAudioCpp,
    TaskCancelled,
)
from skulk.shared.types.common import CommandId, NodeId, SystemId
from skulk.shared.types.events import AudioCppPreparationCompleted
from skulk.shared.types.memory import Memory
from skulk.shared.types.music import MusicGenerationTaskParams, MusicOutputManifest
from skulk.shared.types.profiling import (
    AcceleratorMetrics,
    MemoryUsage,
    NodeResources,
    SystemPerformanceProfile,
)
from skulk.shared.types.tasks import MusicGeneration as MusicGenerationTask
from skulk.shared.types.tasks import TaskStatus
from skulk.shared.types.worker.instances import (
    InstanceId,
    LlamaRpcInstance,
    MlxRingInstance,
)
from skulk.shared.types.worker.runners import RunnerId, ShardAssignments
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.utils.channels import Receiver, channel
from skulk.worker.native_music_output import NativeMusicOutputProducer, NativeMusicTask
from skulk.worker.tests.test_native_music_output import completion

MODEL = ModelId("audio-cpp/test-music")


class _TaskGroupStub:
    def start_soon(self, *_args: object) -> None:
        pass


def _ample_free_bytes(_store: VideoStore) -> int:
    return 1 << 40


@pytest.mark.parametrize("lane", ["audio_cpp-cpu", "audio_cpp-metal"])
async def test_mount_preflight_accepts_ready_music_without_qualification(
    monkeypatch: pytest.MonkeyPatch,
    lane: str,
) -> None:
    """A compatible ready build is eligible regardless of qualification records."""
    topology = Topology()
    unsupported = NodeId("z-unsupported")
    supported = NodeId("a-supported")
    for node in (unsupported, supported):
        topology.add_node(node)
    resources = {
        node: NodeResources(
            backends=frozenset({"audio_cpp", lane}),
            architecture="arm64",
            engine_builds={lane: build},
            hardware_classes=frozenset({"platform:darwin"}),
        )
        for node, build in ((unsupported, "unsupported"), (supported, "supported"))
    }
    memory = MemoryUsage.from_bytes(
        ram_total=8 * 2**30,
        ram_available=8 * 2**30,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources=resources,
        node_memory={node: memory for node in resources},
        node_system={},
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}

    async def complete_preparation(command: PrepareAudioCpp) -> None:
        assert command.target_node in resources
        api._audio_cpp_prepare_results[command.command_id] = (
            AudioCppPreparationCompleted(
                request_id=command.command_id,
                target_node=command.target_node,
                owner_node=command.owner_node,
                success=True,
                resources=resources[command.target_node],
            )
        )
        api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=complete_preparation)

    await api._prepare_music_engine_for_mount(_card(), set())
    api._send.assert_awaited_once()
    api._send.reset_mock()

    # An exact placement must not silently prepare the other eligible node.
    result = await api._prepare_music_engine_for_mount(
        _card(),
        set(),
        required_nodes={unsupported},
    )
    assert result == (unsupported, resources[unsupported])
    api._send.assert_awaited_once()


async def test_strix_vulkan_claim_prepares_gpu_variant_before_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU-ready Strix node prepares the signed Vulkan build, not its CPU wheel."""
    node = NodeId("strix-node")
    topology = Topology()
    topology.add_node(node)
    hardware = frozenset({"platform:linux", "amd:pci-1002-1586"})
    initial = NodeResources(
        backends=frozenset({"audio_cpp", "audio_cpp-cpu"}),
        architecture="x86_64",
        engine_builds={"audio_cpp-cpu": "cpu-build"},
        hardware_classes=hardware,
    )
    ready = initial.model_copy(
        update={
            "backends": frozenset({"audio_cpp", "audio_cpp-cpu", "audio_cpp-vulkan"}),
            "engine_builds": {
                "audio_cpp-cpu": "cpu-build",
                "audio_cpp-vulkan": "vulkan-build",
            },
        }
    )
    memory = MemoryUsage.from_bytes(
        ram_total=2**30,
        ram_available=2**30,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: initial},
        node_memory={node: memory},
        node_system={},
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}

    def gpu_memory(*_args: object, **_kwargs: object) -> dict[NodeId, Memory]:
        return {node: Memory.from_gb(8)}

    monkeypatch.setattr(api_module, "usable_vram_by_node", gpu_memory)

    async def complete_preparation(command: PrepareAudioCpp) -> None:
        assert command.target_node == node
        assert command.variant == "vulkan"
        api._audio_cpp_prepare_results[command.command_id] = (
            AudioCppPreparationCompleted(
                request_id=command.command_id,
                target_node=node,
                owner_node=command.owner_node,
                success=True,
                resources=ready,
            )
        )
        api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=complete_preparation)
    assert await api._prepare_music_engine_for_mount(_card(), set()) == (node, ready)
    api._send.assert_awaited_once()


@pytest.mark.parametrize(
    ("architecture", "hardware_class", "primary_override"),
    [
        ("aarch64", "nvidia:sm-12.1", False),
        ("arm64", "nvidia:sm-12.1", False),
        ("x86_64", "nvidia:sm-8.9", False),
        ("x86_64", "nvidia:sm-8.9", True),
        ("amd64", "nvidia:sm-8.9", False),
    ],
)
async def test_cuda_claim_prepares_exact_host_gpu_variant(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    hardware_class: str,
    primary_override: bool,
) -> None:
    """Each compiled platform needs the exact signed/live SM before preparation."""
    engine_build = (
        "operator-cuda-build"
        if primary_override
        else AUDIO_CPP_CUDA_BUILDS_BY_ARCHITECTURE[architecture]
    )
    node = NodeId("cuda-node")
    topology = Topology()
    topology.add_node(node)
    hardware = frozenset({"platform:linux", "nvidia", hardware_class})
    initial = NodeResources(
        backends=frozenset({"audio_cpp-cuda"}) if primary_override else frozenset(),
        engine_builds={"audio_cpp-cuda": engine_build} if primary_override else {},
        architecture=architecture,
        hardware_classes=hardware,
    )
    ready = initial.model_copy(
        update={
            "backends": frozenset({"audio_cpp", "audio_cpp-cuda"}),
            "engine_builds": {"audio_cpp-cuda": engine_build},
        }
    )
    memory = MemoryUsage.from_bytes(
        ram_total=2**30,
        ram_available=2**30,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: initial},
        node_memory={node: memory},
        node_system={},
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}

    def gpu_memory(*_args: object, **_kwargs: object) -> dict[NodeId, Memory]:
        return {node: Memory.from_gb(8)}

    monkeypatch.setattr(api_module, "usable_vram_by_node", gpu_memory)

    async def complete_preparation(command: PrepareAudioCpp) -> None:
        assert command.target_node == node
        assert command.variant == ("cpu" if primary_override else "cuda")
        api._audio_cpp_prepare_results[command.command_id] = (
            AudioCppPreparationCompleted(
                request_id=command.command_id,
                target_node=node,
                owner_node=command.owner_node,
                success=True,
                resources=ready,
            )
        )
        api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=complete_preparation)
    assert await api._prepare_music_engine_for_mount(_card(), set()) == (node, ready)
    api._send.assert_awaited_once()


@pytest.mark.parametrize(
    (
        "architecture",
        "engine_build",
        "live_sm",
        "claim_class",
        "cached_build",
        "expected_variant",
    ),
    [
        (
            "aarch64",
            GB10_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-12.1",
            "nvidia",
            False,
            "cuda",
        ),
        (
            "aarch64",
            GB10_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-12.1",
            "nvidia",
            True,
            "cuda",
        ),
        (
            "aarch64",
            GB10_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-9.0",
            "nvidia:sm-12.1",
            False,
            None,
        ),
        ("x86_64", L40S_AUDIO_CPP_CUDA_BUILD, "nvidia:sm-8.9", "nvidia", False, "cuda"),
        ("x86_64", L40S_AUDIO_CPP_CUDA_BUILD, "nvidia:sm-8.9", "nvidia", True, "cuda"),
        (
            "x86_64",
            L40S_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-12.1",
            "nvidia:sm-8.9",
            False,
            None,
        ),
        (
            "x86_64",
            L40S_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-8.9,nvidia:sm-8.0",
            "nvidia:sm-8.9",
            False,
            None,
        ),
        (
            "x86_64",
            L40S_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-8.9,nvidia:sm-8.0",
            "nvidia:sm-8.9",
            True,
            None,
        ),
        (
            "x86_64",
            L40S_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-8.9,nvidia:sm-unknown",
            "nvidia:sm-8.9",
            True,
            None,
        ),
        (
            "x86_64",
            L40S_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-8.9,nvidia:multiple-devices",
            "nvidia:sm-8.9",
            True,
            None,
        ),
        (
            "x86_64",
            L40S_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-8.9,amd",
            "nvidia:sm-8.9",
            False,
            None,
        ),
        (
            "x86_64",
            L40S_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-8.9,amd",
            "nvidia:sm-8.9",
            True,
            None,
        ),
        (
            "aarch64",
            GB10_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-12.1,amd",
            "nvidia:sm-12.1",
            True,
            None,
        ),
        (
            "aarch64",
            GB10_AUDIO_CPP_CUDA_BUILD,
            "nvidia:sm-12.1,nvidia:sm-9.0",
            "nvidia:sm-12.1",
            True,
            None,
        ),
    ],
)
async def test_dedicated_cuda_wheel_checks_compiled_sm_without_qualification(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    engine_build: str,
    live_sm: str,
    claim_class: str,
    cached_build: bool,
    expected_variant: str | None,
) -> None:
    """Actual compiled CUDA requirements apply independently of test coverage."""
    node = NodeId("nvidia-node")
    topology = Topology()
    topology.add_node(node)
    resources = NodeResources(
        backends=(
            frozenset({"audio_cpp", "audio_cpp-cuda"}) if cached_build else frozenset()
        ),
        engine_builds=({"audio_cpp-cuda": engine_build} if cached_build else {}),
        architecture=architecture,
        hardware_classes=frozenset({"platform:linux", "nvidia", *live_sm.split(",")}),
    )
    memory = MemoryUsage.from_bytes(
        ram_total=Memory.from_gb(128).in_bytes,
        ram_available=Memory.from_gb(96).in_bytes,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: resources},
        node_memory={node: memory},
        node_system={
            node: SystemPerformanceProfile(
                accelerator=AcceleratorMetrics(
                    vendor="nvidia", vram_total_bytes=64 << 30
                )
            )
        },
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}

    async def reject_preparation(command: PrepareAudioCpp) -> None:
        assert command.variant == expected_variant
        api._audio_cpp_prepare_results[command.command_id] = (
            AudioCppPreparationCompleted(
                request_id=command.command_id,
                target_node=node,
                owner_node=command.owner_node,
                success=False,
                error="test fixture stopped preparation",
            )
        )
        api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=reject_preparation)
    with pytest.raises(HTTPException) as error:
        await api._prepare_music_engine_for_mount(
            _card(), set(), requested_backend="audio_cpp-cuda"
        )
    assert error.value.status_code == 503
    assert api._send.await_count == (1 if expected_variant else 0)


async def test_strix_vulkan_preparation_failure_uses_signed_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed accelerator download leaves the node healthy for a CPU claim."""
    node = NodeId("strix-node")
    topology = Topology()
    topology.add_node(node)
    hardware = frozenset({"platform:linux", "amd:pci-1002-1586"})
    resources = NodeResources(
        backends=frozenset({"audio_cpp", "audio_cpp-cpu"}),
        architecture="x86_64",
        hardware_classes=hardware,
        engine_builds={"audio_cpp-cpu": "cpu-build"},
    )
    memory = MemoryUsage.from_bytes(
        ram_total=Memory.from_gb(2).in_bytes,
        ram_available=Memory.from_gb(2).in_bytes,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: resources},
        node_memory={node: memory},
        node_system={},
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}

    def gpu_memory(*_args: object, **_kwargs: object) -> dict[NodeId, Memory]:
        return {node: Memory.from_gb(8)}

    monkeypatch.setattr(api_module, "usable_vram_by_node", gpu_memory)

    requested: list[str] = []

    async def complete_preparation(command: PrepareAudioCpp) -> None:
        requested.append(command.variant)
        api._audio_cpp_prepare_results[command.command_id] = (
            AudioCppPreparationCompleted(
                request_id=command.command_id,
                target_node=node,
                owner_node=command.owner_node,
                success=command.variant == "cpu",
                error="GPU package unavailable"
                if command.variant == "vulkan"
                else None,
                resources=resources if command.variant == "cpu" else None,
            )
        )
        api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=complete_preparation)
    assert await api._prepare_music_engine_for_mount(_card(), set()) == (
        node,
        resources,
    )
    assert requested == ["vulkan", "cpu"]
    requested.clear()
    assert await api._prepare_music_engine_for_mount(
        _card(),
        set(),
        required_nodes={node},
        requested_backend="audio_cpp-cpu",
    ) == (node, resources)
    assert requested == ["cpu"]


@pytest.mark.parametrize("lane", ["audio_cpp-cpu", "audio_cpp-metal"])
async def test_mount_preflight_rejects_weights_only_system_memory_fit(
    lane: str,
) -> None:
    """Do not prepare a music engine where runtime overhead cannot fit."""
    node = NodeId("music-node")
    topology = Topology()
    topology.add_node(node)
    card = _card()
    memory = MemoryUsage.from_bytes(
        ram_total=Memory.from_gb(1).in_bytes,
        ram_available=card.storage_size.in_bytes + Memory.from_mb(100).in_bytes,
        swap_total=0, swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: NodeResources(
            backends=frozenset({"audio_cpp", lane}),
            architecture="arm64",
            hardware_classes=frozenset({"platform:darwin"}),
            engine_builds={lane: "qualified-build"},
        )},
        node_memory={node: memory}, node_system={},
    )
    api._send = AsyncMock()

    with pytest.raises(HTTPException) as error:
        await api._prepare_music_engine_for_mount(card, set(), required_nodes={node})
    assert error.value.status_code == 503
    api._send.assert_not_awaited()


@pytest.mark.parametrize("claim_engine", ["audio_cpp-metal", "audio_cpp"])
async def test_mount_preflight_uses_ordered_preparation_resources(
    monkeypatch: pytest.MonkeyPatch,
    claim_engine: str,
) -> None:
    """A dropped telemetry update cannot undo a completed preparation."""
    node = NodeId("music-node")
    topology = Topology()
    topology.add_node(node)
    stale = NodeResources(
        backends=frozenset(),
        architecture="arm64",
        hardware_classes=frozenset({"platform:darwin"}),
    )
    ready = stale.model_copy(
        update={
            "backends": frozenset({"audio_cpp", "audio_cpp-metal"}),
            "engine_builds": {"audio_cpp-metal": "qualified-build"},
        }
    )
    memory = MemoryUsage.from_bytes(
        ram_total=8 * 2**30,
        ram_available=8 * 2**30,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: stale},
        node_memory={node: memory},
        node_system={},
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}

    async def complete_preparation(command: PrepareAudioCpp) -> None:
        api._audio_cpp_prepare_results[command.command_id] = (
            AudioCppPreparationCompleted(
                request_id=command.command_id,
                target_node=node,
                owner_node=command.owner_node,
                success=True,
                resources=ready,
            )
        )
        api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=complete_preparation)

    prepared = await api._prepare_music_engine_for_mount(_card(), set())
    api._send.assert_awaited_once()
    assert api._telemetry_view.node_resources[node] is stale
    assert prepared == (node, ready)


async def test_music_place_dry_run_uses_ordered_preparation_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dropped telemetry update cannot reject a successfully prepared mount."""
    card = _card()
    node = NodeId("music-node")
    stale = NodeResources(backends=frozenset(), architecture="arm64")
    ready = stale.model_copy(update={
        "backends": frozenset({"audio_cpp", "audio_cpp-metal"}),
        "engine_builds": {"audio_cpp-metal": "qualified-build"},
    })
    api: Any = object.__new__(API)
    api._store_client = None
    api.state = SimpleNamespace(
        topology=Topology(), runners={}, instances={}, node_network={}, downloads={},
        model_engine_orders={}, engine_package_needs={},
    )

    def empty_downloads(_downloads: object) -> dict[str, object]:
        return {}

    api._telemetry_view = SimpleNamespace(
        node_resources={node: stale},
        node_memory={node: MemoryUsage.from_bytes(
            ram_total=Memory.from_gb(8).in_bytes,
            ram_available=Memory.from_gb(8).in_bytes,
            swap_total=0, swap_available=0,
        )},
        node_system={}, effective_downloads=empty_downloads,
    )
    api._load_authorized_model_card = AsyncMock(return_value=card)
    api._prepare_music_engine_for_mount = AsyncMock(return_value=(node, ready))
    api._send = AsyncMock()

    def no_remote_code_approvals() -> frozenset[str]:
        return frozenset()

    api._cluster_remote_code_approvals = no_remote_code_approvals
    api.paused = False
    seen_resources: list[object] = []
    seen_required_nodes: list[object] = []

    def dry_run(_command: object, **kwargs: object) -> dict[InstanceId, MlxRingInstance]:
        seen_resources.append(kwargs["node_resources"])
        seen_required_nodes.append(kwargs["required_nodes"])
        return {}

    monkeypatch.setattr(api_module, "get_instance_placements", dry_run)
    await api.place_instance(PlaceInstanceParams(model_id=MODEL))
    assert seen_resources == [{node: ready}]
    assert seen_required_nodes == [{node}]
    assert api._telemetry_view.node_resources[node] is stale
    api._send.assert_awaited_once()
    assert api._send.call_args.args[0].prepared_node_resources == {node: ready}


@pytest.mark.parametrize(
    ("lane", "vendor", "hardware", "variant"),
    [
        ("audio_cpp-vulkan", "amd", "amd:pci-1002-1586", "vulkan"),
        ("audio_cpp-rocm", "amd", "amd:pci-1002-1586", "cpu"),
        ("audio_cpp-cuda", "nvidia", "nvidia:sm-12.1", "cpu"),
    ],
)
async def test_mount_preflight_uses_vram_for_gpu_music(
    monkeypatch: pytest.MonkeyPatch,
    lane: str,
    vendor: Literal["amd", "nvidia"],
    hardware: str,
    variant: str,
) -> None:
    """Signed GPU lanes use VRAM, including explicit primary-binary overrides."""
    node = NodeId("gpu-music-node")
    topology = Topology()
    topology.add_node(node)
    resources = NodeResources(
        backends=frozenset({"audio_cpp", lane}),
        architecture="x86_64",
        hardware_classes=frozenset({"platform:linux", hardware}),
        engine_builds={lane: "qualified-build"},
    )
    memory = MemoryUsage.from_bytes(
        ram_total=1 << 30,
        ram_available=64 << 20,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: resources},
        node_memory={node: memory},
        node_system={
            node: SystemPerformanceProfile(
                accelerator=AcceleratorMetrics(
                    vendor=vendor,
                    vram_total_bytes=8 << 30,
                )
            )
        },
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}

    async def complete_preparation(command: PrepareAudioCpp) -> None:
        assert command.variant == variant
        api._audio_cpp_prepare_results[command.command_id] = (
            AudioCppPreparationCompleted(
                request_id=command.command_id,
                target_node=node,
                owner_node=command.owner_node,
                success=True,
                resources=resources,
            )
        )
        api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=complete_preparation)

    await api._prepare_music_engine_for_mount(_card(), set())
    api._send.assert_awaited_once()


async def test_exact_music_instance_prepares_its_specified_node_before_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The direct create route cannot bypass on-demand package preparation."""
    card = _card()
    node = NodeId("music-node")
    runner = RunnerId("music-runner")
    instance = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            runner_to_shard={runner: PipelineShardMetadata(
                model_card=card, device_rank=0, world_size=1,
                start_layer=0, end_layer=1, n_layers=1,
                resolved_backend="audio_cpp-cpu",
            )},
            node_to_runner={node: runner},
        ),
        hosts_by_node={node: []},
        ephemeral_port=52415,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api._send = AsyncMock()
    ready = NodeResources(
        backends=frozenset({"audio_cpp", "audio_cpp-cpu"}),
        engine_builds={"audio_cpp-cpu": "qualified-build"},
    )
    api._prepare_music_engine_for_mount = AsyncMock(return_value=(node, ready))
    monkeypatch.setattr(API, "_load_authorized_model_card", AsyncMock(return_value=card))
    def no_remote_code_approvals(_api: API) -> frozenset[str]:
        return frozenset()

    def wrong_memory_pool(_api: API) -> Memory:
        raise AssertionError("music admission must use its selected backend pool")

    monkeypatch.setattr(API, "_cluster_remote_code_approvals", no_remote_code_approvals)
    monkeypatch.setattr(API, "_calculate_total_available_memory", wrong_memory_pool)

    await api.create_instance(CreateInstanceParams(instance=instance))
    api._prepare_music_engine_for_mount.assert_awaited_once_with(
        card, set(), required_nodes={node}, requested_backend="audio_cpp-cpu",
    )
    api._send.assert_awaited_once()
    assert api._send.call_args.args[0].prepared_node_resources == {node: ready}

    api._send.reset_mock()
    api._prepare_music_engine_for_mount.side_effect = HTTPException(
        status_code=503, detail="package unavailable",
    )
    with pytest.raises(HTTPException, match="package unavailable"):
        await api.create_instance(CreateInstanceParams(instance=instance))
    api._send.assert_not_awaited()


async def test_exact_music_rpc_instance_is_rejected_before_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The API rejects an RPC shape before any package or mount side effect."""
    card = _card()
    node = NodeId("music-node")
    runner = RunnerId("music-runner")
    instance = LlamaRpcInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            runner_to_shard={runner: PipelineShardMetadata(
                model_card=card, device_rank=0, world_size=1,
                start_layer=0, end_layer=1, n_layers=1,
            )},
            node_to_runner={node: runner},
        ),
        driver_node=node,
        donor_endpoints={},
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api._send = AsyncMock()
    api._prepare_music_engine_for_mount = AsyncMock()
    monkeypatch.setattr(API, "_load_authorized_model_card", AsyncMock(return_value=card))
    def no_remote_code_approvals(_api: API) -> frozenset[str]:
        return frozenset()

    monkeypatch.setattr(API, "_cluster_remote_code_approvals", no_remote_code_approvals)

    with pytest.raises(HTTPException, match="cannot use llama.cpp RPC"):
        await api.create_instance(CreateInstanceParams(instance=instance))

    api._prepare_music_engine_for_mount.assert_not_awaited()
    api._send.assert_not_awaited()


def _wav() -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24000)
        writer.writeframes(b"\x01\x00" * 240)
    return stream.getvalue()


def _manifest(data: bytes) -> MusicOutputManifest:
    return MusicOutputManifest(
        size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
        duration_seconds=0.01, sample_rate=24000, channels=1,
    )


def _card() -> ModelCard:
    return ModelCard.model_validate(
        {
            "model_id": MODEL,
            "storage_size": Memory.from_mb(128),
            "source_revision": "a" * 40,
            "gguf_file": "language_model_q4_0.gguf",
            "n_layers": 1,
            "hidden_size": 1,
            "supports_tensor": False,
            "tasks": ["TextToMusic"],
            "placement": {"compatible_backends": ["audio_cpp"]},
            "music": {
                "family": "minimax_music3",
                "lyrics": "required",
                "min_seconds": 10,
                "max_seconds": 60,
                "language_model_gguf": "language_model_q4_0.gguf",
                "rvq_depth_decoder_gguf": "rvq_depth_decoder_q8_0.gguf",
                "flow_transformer_gguf": "transformer_q4_0.gguf",
            },
            "artifact_bundle": {
                "bundle_id": "bundle_" + "a" * 52,
                "files": [
                    {"path": name, "size_bytes": 1}
                    for name in (
                        "language_model_q4_0.gguf",
                        "rvq_depth_decoder_q8_0.gguf",
                        "transformer_q4_0.gguf",
                        "condition_encoder.gguf",
                        "vocoder.gguf",
                        "config.json",
                        "config/condition_encoder.json",
                        "config/language_model.json",
                        "config/rvq_depth_decoder.json",
                        "config/transformer.json",
                        "config/vocoder.json",
                        "tokenizer/tokenizer.json",
                        "tokenizer/tokenizer_config.json",
                    )
                ],
                "download_size": 13,
            },
        }
    )


def _api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    api: Any = object.__new__(API)
    api._store_client = None
    api.app = FastAPI()
    api.node_id = NodeId("api-node")
    api._system_id = SystemId()
    api._music_generation_queues = {}
    api._text_generation_queues = {}
    api._image_generation_queues = {}
    api._video_generation_queues = {}
    api._embedding_queues = {}
    api._audio_speech_queues = {}
    api._audio_transcription_queues = {}
    api._music_jobs = MusicJobRegistry(tmp_path / "music" / "jobs.json")
    api._music_store = VideoStore(tmp_path / "music")
    api._music_job_media_deadlines = {}
    api._music_output_sources = {}
    api._early_output_packets = {}
    api._early_output_packet_bytes = 0
    api._pending_output_completions = {}
    api._cancelled_command_ids = set()
    api._pending_stream_failures = {}
    api._output_media_packet_sender = None
    api._send = AsyncMock()
    api._finalize_command_stream = AsyncMock()
    api._tg = _TaskGroupStub()
    monkeypatch.setattr(VideoStore, "_free_disk_bytes", _ample_free_bytes)

    api._load_authorized_model_card = AsyncMock(return_value=_card())
    api.app.post("/v1/music")(api.create_music)
    api.app.post("/v1/cancel/{command_id}")(api.cancel_command)
    api.app.get("/v1/music")(api.list_music)
    api.app.get("/v1/music/{music_id}")(api.retrieve_music)
    api.app.get("/v1/music/{music_id}/content")(api.music_content)
    api.app.post("/v1/music/{music_id}/cancel")(api.cancel_music)
    api.app.delete("/v1/music/{music_id}")(api.delete_music)
    return api


def test_music_create_enforces_lyric_duration_and_option_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _api(tmp_path, monkeypatch)
    client = TestClient(api.app)
    base = {"model": str(MODEL), "prompt": "Orchestral fox", "seconds": 30}
    assert client.post("/v1/music", json=base).status_code == 400
    assert client.post("/v1/music", json={**base, "prompt": "  \n ", "lyrics": "Sing"}).status_code == 422
    assert client.post("/v1/music", json={**base, "lyrics": " \t "}).status_code == 422
    api._send.assert_not_awaited()
    assert client.get("/v1/music").json()["data"] == []
    assert client.post("/v1/music", json={**base, "lyrics": "Sing", "seconds": 61}).status_code == 400
    assert client.post("/v1/music", json={**base, "lyrics": "Sing", "server_path": "/tmp/x"}).status_code == 422
    response = client.post("/v1/music", json={**base, "lyrics": "Sing", "seed": 7})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "music" and body["status"] == "queued"
    sent = cast("MusicGeneration", api._send.call_args.args[0])
    assert isinstance(sent, MusicGeneration)
    assert sent.owner_node == api.node_id
    assert sent.task_params.lyrics == "Sing" and sent.task_params.seed == 7
    assert body["id"] == str(sent.command_id)


async def test_music_create_does_not_send_after_session_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paused submission must not escape after reset closed its DATA queue."""
    api = _api(tmp_path, monkeypatch)
    api._send = API._send.__get__(api, API)
    api.command_sender = SimpleNamespace(send=AsyncMock())
    api.paused = True
    api.paused_ev = anyio.Event()
    errors: list[HTTPException] = []
    command_id: CommandId | None = None

    async def submit() -> None:
        try:
            await api.create_music(MusicCreateRequest(
                model=str(MODEL), prompt="Orchestral fox", lyrics="Sing", seconds=30,
            ))
        except HTTPException as exc:
            errors.append(exc)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(submit)
        with anyio.fail_after(2):
            while not api._music_jobs.active_ids():
                await anyio.sleep(0)
        command_id = next(iter(api._music_jobs.active_ids()))
        api._fail_open_command_streams_for_session_reset()
        api._finish_music_job(command_id, "the API session reset before music delivery")
        api._system_id = SystemId()
        api._music_generation_queues = {}
        api.unpause(1)

    assert len(errors) == 1 and errors[0].status_code == 503
    api.command_sender.send.assert_not_awaited()
    assert command_id is not None
    assert api._music_jobs.get(command_id).status == "failed"


async def test_music_create_reports_reset_during_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reset during transport delivery must not return a queued stale job."""
    api = _api(tmp_path, monkeypatch)
    api._send = API._send.__get__(api, API)
    api.paused = False
    api.paused_ev = anyio.Event()

    async def reset_during_send(_command: object) -> None:
        command_id = next(iter(api._music_jobs.active_ids()))
        api._finish_music_job(command_id, "the API session reset before music delivery")
        api._system_id = SystemId()
        api._music_generation_queues = {}

    api.command_sender = SimpleNamespace(send=AsyncMock(side_effect=reset_during_send))
    with pytest.raises(HTTPException) as error:
        await api.create_music(MusicCreateRequest(
            model=str(MODEL), prompt="Orchestral fox", lyrics="Sing", seconds=30,
        ))
    assert error.value.status_code == 503
    api.command_sender.send.assert_awaited_once()


def _job(api: Any, command_id: CommandId, data: bytes) -> None:
    api._music_jobs.create(MusicJob(
        id=command_id, model=str(MODEL), prompt="test", seconds=20,
        status="in_progress", created_at=1, output=_manifest(data),
        render_finished=False,
    ))


def _packet(command_id: CommandId, kind: str, data: bytes, sequence: int) -> OutputMediaPacket:
    return OutputMediaPacket.model_validate({
        "source_node": NodeId("worker-node"), "target_node": NodeId("api-node"),
        "command_id": command_id, "model": MODEL, "purpose": "music",
        "kind": kind, "sequence": sequence,
        **({"total_chunks": 1, "total_bytes": len(data), "content_type": "audio/wav"} if kind == "opened" else {}),
        **({"total_chunks": 1, "data": data} if kind == "chunk" else {}),
        **({"total_chunks": 1, "total_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} if kind == "completed" else {}),
    })


def test_music_output_source_tracks_only_live_local_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replicated remote TaskCreated events must not retain output-source state."""
    api = _api(tmp_path, monkeypatch)
    instance_id = InstanceId()
    worker_node = NodeId("worker-node")
    api.state = SimpleNamespace(runners={}, instances={
        instance_id: SimpleNamespace(
            shard_assignments=SimpleNamespace(node_to_runner={worker_node: object()})
        )
    })
    command_id = CommandId("music-source")
    task = MusicGenerationTask(
        instance_id=instance_id,
        command_id=command_id,
        owner_node=NodeId("other-api"),
        task_params=MusicGenerationTaskParams(
            model=str(MODEL), prompt="piano", seconds=20
        ),
    )
    api._record_music_output_source(task)
    assert api._music_output_sources == {}

    local_task = task.model_copy(update={"owner_node": api.node_id})
    api._record_music_output_source(local_task)
    assert api._music_output_sources == {}  # deleted before placement

    _job(api, command_id, _wav())
    api._record_music_output_source(local_task)
    assert api._music_output_sources == {command_id: worker_node}
    api._music_jobs.fail(command_id, "cancelled before task creation", cancelled=True)
    api._music_output_sources.clear()
    api._record_music_output_source(local_task)
    assert api._music_output_sources == {}


@pytest.mark.anyio
async def test_media_before_terminal_settles_and_serves_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _api(tmp_path, monkeypatch)
    data = _wav()
    command_id = CommandId("music-early")
    _job(api, command_id, data)
    terminals: list[OutputMediaPacket] = []

    async def acknowledge(packet: OutputMediaPacket) -> None:
        terminals.append(packet)

    monkeypatch.setattr(api, "_send_output_media_terminal", acknowledge)
    await api._receive_music_output_media(_packet(command_id, "chunk", data, 1))
    await api._receive_music_output_media(_packet(command_id, "completed", data, 2))
    await api._receive_music_output_media(_packet(command_id, "opened", data, 0))
    assert api._music_jobs.get(command_id).status == "in_progress"
    assert terminals[-1].kind == "accepted"
    sender, receiver = channel[MusicChunk]()
    sender.send_nowait(MusicChunk(model=MODEL, finish_reason="stop", output=_manifest(data)))
    sender.close()
    await api._drain_music_job(command_id, receiver)
    assert api._music_jobs.get(command_id).status == "completed"
    api._finalize_command_stream.assert_awaited_once()
    response = TestClient(api.app).get(f"/v1/music/{command_id}/content")
    assert response.status_code == 200 and response.content == data
    assert response.headers["content-type"] == "audio/wav"


@pytest.mark.parametrize("render_finished", [False, True])
async def test_cross_node_native_generation_retains_wav_and_acknowledges_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, render_finished: bool,
) -> None:
    """The actual API must release native custody for either manifest arrival order."""
    root = tmp_path / "native"
    task, manifest, data = completion(root, editing=False)
    task = task.model_copy(update={
        "owner_node": NodeId("api-node"),
        "task_params": task.task_params.model_copy(update={"model": MODEL}),
    })
    api = _api(tmp_path, monkeypatch)
    _job(api, task.command_id, data)
    api._music_jobs.update(
        task.command_id, output=manifest, render_finished=render_finished,
    )
    api_network_send, api_network_receive = channel[OutboundPacket]()
    worker_network_send, worker_network_receive = channel[OutboundPacket]()
    api_router = TopicRouter(OUTPUT_MEDIA, api_network_send, local_routing_key="api-node")
    worker_router = TopicRouter(OUTPUT_MEDIA, worker_network_send, local_routing_key="worker-node")
    api._output_media_packet_receiver = api_router.new_receiver(accept=output_media_for_api)
    api._output_media_packet_sender = api_router.new_sender()
    unused_worker_receive = api_router.new_receiver(accept=output_media_for_worker)
    worker_receive = worker_router.new_receiver(accept=output_media_for_worker)
    # An ACK belongs to the Worker alone. An unrelated API subscription must
    # never consume its rendezvous admission, even while that API is stalled.
    unused_api_receive = worker_router.new_receiver(accept=output_media_for_api)
    failures: list[str] = []
    acknowledgment_routed = anyio.Event()

    async def fail(_task: NativeMusicTask, message: str) -> None:
        failures.append(message)

    producer = NativeMusicOutputProducer(
        NodeId("worker-node"), worker_router.new_sender().send, fail,
        timeout_seconds=2,
    )

    async def relay(
        receive: Receiver[OutboundPacket], target: TopicRouter[OutputMediaPacket],
    ) -> None:
        with receive:
            async for packet in receive:
                await target.publish_bytes(packet.data, origin=None)
                if target is worker_router:
                    acknowledgment_routed.set()

    async def acknowledge() -> None:
        with worker_receive:
            async for packet in worker_receive:
                producer.receive(packet)

    async with anyio.create_task_group() as group:
        group.start_soon(api_router.run)
        group.start_soon(worker_router.run)
        group.start_soon(relay, worker_network_receive, api_router)
        group.start_soon(relay, api_network_receive, worker_router)
        group.start_soon(api._apply_output_media)
        group.start_soon(acknowledge)
        assert producer.register(task, root, manifest)
        with anyio.fail_after(3):
            await producer.deliver(task.command_id)
            await acknowledgment_routed.wait()
        assert not failures and not producer.pending(task.command_id)
        stored = api._music_store.get(task.command_id, "music")
        assert stored is not None and stored.file_path.read_bytes() == data
        api._music_jobs.update(task.command_id, render_finished=True)
        api._settle_music_job(task.command_id)
        assert api._music_jobs.get(task.command_id).status == "completed"
        group.cancel_scope.cancel()
    unused_api_receive.close()
    unused_worker_receive.close()


@pytest.mark.anyio
async def test_over_limit_music_transfer_fails_before_file_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _api(tmp_path, monkeypatch)
    data = _wav()
    command_id = CommandId("music-oversize")
    _job(api, command_id, data)
    terminals: list[OutputMediaPacket] = []

    async def acknowledge(packet: OutputMediaPacket) -> None:
        terminals.append(packet)

    monkeypatch.setattr(api, "_send_output_media_terminal", acknowledge)
    opened = _packet(command_id, "opened", data, 0).model_copy(
        update={"total_bytes": 64 * 1024 * 1024 + 1}
    )
    await api._receive_music_output_media(opened)
    assert api._music_jobs.get(command_id).status == "failed"
    assert terminals[-1].kind == "transport_failed"
    assert api._music_store.get(command_id, "music") is None


def test_restart_marks_inflight_music_failed(tmp_path: Path) -> None:
    path = tmp_path / "jobs.json"
    jobs = MusicJobRegistry(path)
    jobs.create(MusicJob(
        id=CommandId("interrupted"), model=str(MODEL), prompt="test",
        seconds=20, status="in_progress", created_at=1,
    ))
    recovered = MusicJobRegistry(path).get(CommandId("interrupted"))
    assert recovered is not None and recovered.status == "failed"
    assert "restarted" in (recovered.error or "")


def test_cancel_discards_partial_music_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _api(tmp_path, monkeypatch)
    command_id = CommandId("music-cancel")
    data = _wav()
    _job(api, command_id, data)
    sender, _receiver = channel[MusicChunk]()
    api._music_generation_queues[command_id] = sender
    client = TestClient(api.app)
    response = client.post(f"/v1/music/{command_id}/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    assert isinstance(api._send.call_args.args[0], TaskCancelled)
    assert api._music_store.get(command_id, "music") is None


def test_generic_cancel_routes_music_through_job_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The documented generic cancel route also stops a music generation."""
    api = _api(tmp_path, monkeypatch)
    command_id = CommandId("music-generic-cancel")
    _job(api, command_id, _wav())
    sender, _receiver = channel[MusicChunk]()
    api._music_generation_queues[command_id] = sender

    response = TestClient(api.app).post(f"/v1/cancel/{command_id}")
    assert response.status_code == 200
    assert response.json()["command_id"] == str(command_id)
    assert api._music_jobs.get(command_id).status == "cancelled"
    assert isinstance(api._send.call_args.args[0], TaskCancelled)


def test_completed_music_task_without_terminal_frame_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost DATA terminal cannot hold an active admission slot forever."""
    api = _api(tmp_path, monkeypatch)
    command_id = CommandId("music-terminal-lost")
    _job(api, command_id, _wav())
    task = MusicGenerationTask(
        instance_id=InstanceId(), command_id=command_id, owner_node=api.node_id,
        task_params=MusicGenerationTaskParams(
            model=str(MODEL), prompt="piano", seconds=20,
        ),
    )
    api._note_music_task_terminal(task)
    deadline = api._music_job_media_deadlines[command_id]
    api._expire_music_job_deadlines(deadline + 1)
    job = api._music_jobs.get(command_id)
    assert job is not None and job.status == "failed"
    assert "terminal frame" in (job.error or "")
    assert api._music_jobs.active_count() == 0


async def test_completed_music_task_data_gap_finishes_without_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DATA gap after ordered completion must retain normal task cleanup."""

    api = _api(tmp_path, monkeypatch)
    command_id = CommandId("music-data-gap")
    _job(api, command_id, _wav())
    task = MusicGenerationTask(
        instance_id=InstanceId(), command_id=command_id, owner_node=api.node_id,
        task_status=TaskStatus.Complete,
        task_params=MusicGenerationTaskParams(
            model=str(MODEL), prompt="piano", seconds=20,
        ),
    )
    api.state = SimpleNamespace(tasks={task.task_id: task})

    def record_transport_failure(_failed_command_id: CommandId) -> None:
        pass

    api._data_plane_observer = SimpleNamespace(
        record_transport_failure=record_transport_failure,
    )
    api.command_sender = SimpleNamespace(send=AsyncMock())
    sender, receiver = channel[MusicChunk]()
    api._music_generation_queues[command_id] = sender

    async with anyio.create_task_group() as group:
        group.start_soon(api._drain_music_job, command_id, receiver)
        await api._fail_data_stream_transport(command_id, "missing DATA sequence")

    api.command_sender.send.assert_not_awaited()
    assert command_id not in api._cancelled_command_ids
    api._finalize_command_stream.assert_awaited_once()
    assert api._music_jobs.get(command_id).status == "failed"


async def test_music_terminal_frame_replaces_short_completion_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed terminal frame still grants the full WAV transfer window."""
    api = _api(tmp_path, monkeypatch)
    command_id = CommandId("music-terminal-delayed")
    data = _wav()
    _job(api, command_id, data)
    task = MusicGenerationTask(
        instance_id=InstanceId(), command_id=command_id, owner_node=api.node_id,
        task_params=MusicGenerationTaskParams(
            model=str(MODEL), prompt="piano", seconds=20,
        ),
    )
    api._note_music_task_terminal(task)
    short_deadline = api._music_job_media_deadlines[command_id]
    sender, receiver = channel[MusicChunk]()
    api._music_generation_queues[command_id] = sender
    sender.send_nowait(MusicChunk(
        model=MODEL, finish_reason="stop", output=_manifest(data),
    ))
    sender.close()
    await api._drain_music_job(command_id, receiver)
    assert api._music_job_media_deadlines[command_id] > short_deadline
    api._expire_music_job_deadlines(short_deadline + 1)
    assert api._music_jobs.get(command_id).status == "in_progress"


async def test_music_cancel_marker_cannot_outlive_terminal_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completion during the awaited cancel send leaves no retained ID."""
    api = _api(tmp_path, monkeypatch)
    command_id = CommandId("music-cancel-race")
    _job(api, command_id, _wav())
    sender, _receiver = channel[MusicChunk]()
    api._music_generation_queues[command_id] = sender

    async def finish_during_send(command: TaskCancelled) -> None:
        assert command.cancelled_command_id == command_id
        assert command_id in api._cancelled_command_ids
        api._music_generation_queues.pop(command_id)
        api._cancelled_command_ids.discard(command_id)

    api._send = AsyncMock(side_effect=finish_during_send)
    await api._cancel_music_job(command_id)
    assert command_id not in api._cancelled_command_ids
    assert api._music_jobs.get(command_id).status == "cancelled"


async def test_music_cancel_send_failure_removes_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed control send does not retain a permanent cancellation ID."""
    api = _api(tmp_path, monkeypatch)
    command_id = CommandId("music-cancel-send-failed")
    _job(api, command_id, _wav())
    sender, _receiver = channel[MusicChunk]()
    api._music_generation_queues[command_id] = sender
    api._send = AsyncMock(side_effect=RuntimeError("send failed"))

    with pytest.raises(RuntimeError, match="send failed"):
        await api._cancel_music_job(command_id)

    assert command_id not in api._cancelled_command_ids


@pytest.mark.parametrize(
    ("architecture", "hardware_classes", "expected_variant", "resolved_backend", "build"),
    [
        (
            "x86_64",
            frozenset({"platform:win32"}),
            "cpu",
            "audio_cpp-cpu",
            "win-cpu-build",
        ),
        (
            "amd64",
            frozenset({"platform:win32", "intel:pci-8086-46d4"}),
            "vulkan",
            "audio_cpp-vulkan",
            "win-vulkan-build",
        ),
        (
            "x86_64",
            frozenset({"platform:win32", "amd:pci-1002-15bf"}),
            "vulkan",
            "audio_cpp-vulkan",
            "win-amd-igpu-vulkan-build",
        ),
        (
            "x86_64",
            frozenset({"platform:win32", "nvidia", "nvidia:sm-7.5"}),
            "cuda",
            "audio_cpp-cuda",
            WINDOWS_AUDIO_CPP_CUDA_BUILD,
        ),
        (
            "x86_64",
            frozenset({"platform:win32", "nvidia", "nvidia:sm-8.0"}),
            "cuda",
            "audio_cpp-cuda",
            WINDOWS_AUDIO_CPP_CUDA_BUILD,
        ),
        (
            "x86_64",
            frozenset({"platform:win32", "nvidia", "nvidia:sm-8.6"}),
            "cuda",
            "audio_cpp-cuda",
            WINDOWS_AUDIO_CPP_CUDA_BUILD,
        ),
        (
            "amd64",
            frozenset({"platform:win32", "nvidia", "nvidia:sm-8.9"}),
            "cuda",
            "audio_cpp-cuda",
            WINDOWS_AUDIO_CPP_CUDA_BUILD,
        ),
    ],
)
async def test_windows_public_music_mounts_prepare_ordinary_and_exact_routes(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    hardware_classes: frozenset[str],
    expected_variant: str,
    resolved_backend: str,
    build: str,
) -> None:
    """Windows-only clusters mount audio.cpp music models via both public routes."""
    card = _card()
    node = NodeId("win-music-node")
    runner = RunnerId("win-music-runner")
    topology = Topology()
    topology.add_node(node)
    initial = NodeResources(
        backends=frozenset(),
        architecture=architecture,
        engine_builds={},
        hardware_classes=hardware_classes,
    )
    ready = initial.model_copy(
        update={
            "backends": frozenset({"audio_cpp", resolved_backend}),
            "engine_builds": {resolved_backend: build},
        }
    )
    memory = MemoryUsage.from_bytes(
        ram_total=Memory.from_gb(16).in_bytes,
        ram_available=Memory.from_gb(12).in_bytes,
        swap_total=0,
        swap_available=0,
    )
    is_amd_igpu = any(cls.startswith("amd:") for cls in hardware_classes)
    system = (
        {
            node: SystemPerformanceProfile(
                accelerator=AcceleratorMetrics(
                    vendor="nvidia",
                    unified_memory=False,
                    vram_total_bytes=Memory.from_gb(8).in_bytes,
                )
            )
        }
        if expected_variant == "cuda"
        else {
            node: SystemPerformanceProfile(
                accelerator=AcceleratorMetrics(
                    vendor="amd" if is_amd_igpu else "intel",
                    unified_memory=True,
                    vram_total_bytes=None,
                    gtt_total_bytes=Memory.from_gb(8).in_bytes,
                    addressable_memory_bytes=Memory.from_mb(7680).in_bytes,
                )
            )
        }
        if expected_variant == "vulkan"
        else {}
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("win-api-node")
    api.paused = False
    api.paused_ev = anyio.Event()
    api.state = SimpleNamespace(
        topology=topology,
        runners={}, instances={},
        instance_failures=(),
        node_network={},
        downloads={},
        engine_package_needs={},
        model_engine_orders={},
    )
    def passthrough_downloads(downloads: dict[object, object]) -> dict[object, object]:
        return downloads

    def no_remote_code_approvals(_api: API) -> frozenset[str]:
        return frozenset()

    def no_engine_install(_api: API, _inst: object) -> None:
        return None

    api._telemetry_view = SimpleNamespace(
        node_resources={node: initial},
        node_memory={node: memory},
        node_system=system,
        effective_downloads=passthrough_downloads,
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}
    monkeypatch.setattr(
        API, "_load_authorized_model_card", AsyncMock(return_value=card)
    )
    monkeypatch.setattr(
        API, "_cluster_remote_code_approvals", no_remote_code_approvals
    )
    monkeypatch.setattr(API, "_engine_install_for_instance", no_engine_install)

    sent_commands: list[object] = []

    async def handle_send(command: object) -> None:
        sent_commands.append(command)
        if isinstance(command, PrepareAudioCpp):
            assert command.target_node == node
            if expected_variant == "cpu" and command.variant == "vulkan":
                api._audio_cpp_prepare_results[command.command_id] = (
                    AudioCppPreparationCompleted(
                        request_id=command.command_id,
                        target_node=node,
                        owner_node=command.owner_node,
                        success=False,
                        error="no usable vulkan device on CPU-only host",
                    )
                )
                api._audio_cpp_prepare_events[command.command_id].set()
                return
            assert command.variant == expected_variant
            api._audio_cpp_prepare_results[command.command_id] = (
                AudioCppPreparationCompleted(
                    request_id=command.command_id,
                    target_node=node,
                    owner_node=command.owner_node,
                    success=True,
                    resources=ready,
                )
            )
            api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=handle_send)

    # 1. Ordinary mount route (/place_instance)
    await api.place_instance(PlaceInstanceParams(model_id=card.model_id))
    prepare_calls = [c for c in sent_commands if isinstance(c, PrepareAudioCpp)]
    assert prepare_calls[-1].variant == expected_variant
    assert isinstance(sent_commands[-1], PlaceInstance)
    assert sent_commands[-1].prepared_node_resources == {node: ready}

    # 2. Exact mount route (/instance)
    sent_commands.clear()
    exact_instance = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            runner_to_shard={
                runner: PipelineShardMetadata(
                    model_card=card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend=resolved_backend,
                )
            },
            node_to_runner={node: runner},
        ),
        hosts_by_node={node: []},
        ephemeral_port=52415,
    )
    await api.create_instance(CreateInstanceParams(instance=exact_instance))
    assert len(sent_commands) == 2
    assert isinstance(sent_commands[0], PrepareAudioCpp)
    assert isinstance(sent_commands[1], CreateInstance)
    assert sent_commands[1].prepared_node_resources == {node: ready}


@pytest.mark.parametrize(
    ("platform_class", "architecture", "sm_class"),
    [
        # Linux x86_64 wheel only compiles SM 8.9; Windows SM 8.0/7.5 must not leak to Linux.
        ("platform:linux", "x86_64", "nvidia:sm-8.0"),
        ("platform:linux", "x86_64", "nvidia:sm-7.5"),
        # Windows x86_64 wheel compiles 75/80/86/89; SM 9.0/12.1/6.1 must fail closed.
        ("platform:win32", "x86_64", "nvidia:sm-9.0"),
        ("platform:win32", "x86_64", "nvidia:sm-12.1"),
        ("platform:win32", "arm64", "nvidia:sm-8.9"),
    ],
)
async def test_platform_specific_cuda_sm_targets_do_not_bleed_across_os(
    platform_class: str,
    architecture: str,
    sm_class: str,
) -> None:
    """Windows multi-SM CUDA wheel support never widens Linux or uncompiled SMs."""
    node = NodeId("cuda-mismatch-node")
    topology = Topology()
    topology.add_node(node)
    resources = NodeResources(
        backends=frozenset(),
        architecture=architecture,
        engine_builds={},
        hardware_classes=frozenset({platform_class, "nvidia", sm_class}),
    )
    memory = MemoryUsage.from_bytes(
        ram_total=Memory.from_gb(32).in_bytes,
        ram_available=Memory.from_gb(24).in_bytes,
        swap_total=0,
        swap_available=0,
    )
    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("api-node")
    api.state = SimpleNamespace(
        topology=topology, instances={}, runners={}, engine_package_needs={}
    )
    api._telemetry_view = SimpleNamespace(
        node_resources={node: resources},
        node_memory={node: memory},
        node_system={
            node: SystemPerformanceProfile(
                accelerator=AcceleratorMetrics(
                    vendor="nvidia", vram_total_bytes=Memory.from_gb(16).in_bytes
                )
            )
        },
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}
    api._send = AsyncMock()

    with pytest.raises(HTTPException) as error:
        await api._prepare_music_engine_for_mount(
            _card(), set(), requested_backend="audio_cpp-cuda"
        )
    assert error.value.status_code == 503
    api._send.assert_not_awaited()


async def test_windows_unified_igpu_reservations_and_unmeasured_discrete_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DXGI shared budget honors existing reservations and keeps unmeasured dGPUs refused."""
    from skulk.master.placement import add_instance_to_placements
    from skulk.master.placement_utils import (
        reserve_system_ram_usage,
        shared_unified_gpu_memory_by_node,
        unified_memory_gpu_node_ids,
        usable_vram_by_node,
    )

    card = _card()
    node = NodeId("win-igpu-node")
    runner = RunnerId("win-igpu-runner")
    existing_runner = RunnerId("existing-gpu-runner")
    topology = Topology()
    topology.add_node(node)
    cached = NodeResources(
        backends=frozenset({"audio_cpp", "audio_cpp-vulkan", "audio_cpp-cpu"}),
        architecture="x86_64",
        engine_builds={
            "audio_cpp-vulkan": "win-vulkan-build",
            "audio_cpp-cpu": "win-cpu-build",
        },
        hardware_classes=frozenset({"platform:win32", "intel:pci-8086-46d4"}),
    )
    memory = MemoryUsage.from_bytes(
        ram_total=Memory.from_gb(32).in_bytes,
        ram_available=Memory.from_gb(20).in_bytes,
        swap_total=0,
        swap_available=0,
    )
    # 1. Master exact placement admits confirmed DXGI UMA iGPU when shared budget fits.
    igpu_system = {
        node: SystemPerformanceProfile(
            accelerator=AcceleratorMetrics(
                vendor="intel",
                name="Intel(R) Graphics",
                unified_memory=True,
                vram_total_bytes=None,
                gtt_total_bytes=Memory.from_gb(4).in_bytes,
                addressable_memory_bytes=Memory.from_gb(3).in_bytes,
            )
        )
    }
    exact_vulkan = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            runner_to_shard={
                runner: PipelineShardMetadata(
                    model_card=card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend="audio_cpp-vulkan",
                )
            },
            node_to_runner={node: runner},
        ),
        hosts_by_node={node: []},
        ephemeral_port=52415,
    )
    node_resources_map = {node: cached}
    vram_map = usable_vram_by_node(
        igpu_system, node_resources_map, node_memory={node: memory}
    )
    assert node not in vram_map
    ram_map = reserve_system_ram_usage(
        {node: memory},
        {},
        vram_map,
        unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
            igpu_system, node_resources_map, node_memory={node: memory}
        ),
        node_resources=node_resources_map,
    )
    shared_map = shared_unified_gpu_memory_by_node(
        igpu_system,
        ram_map,
        node_vram=vram_map,
        current_instances={},
        node_resources=node_resources_map,
    )
    placed = add_instance_to_placements(
        CreateInstance(instance=exact_vulkan),
        topology,
        {},
        ram_map,
        node_vram=vram_map,
        node_resources=node_resources_map,
        shared_gpu_memory=shared_map,
    )
    assert exact_vulkan.instance_id in placed

    # 2. Existing GPU reservation exhausting the 3 GiB DXGI shared budget (while 20 GiB
    # host RAM remains) refuses exact Vulkan mount (503) and falls back to CPU on
    # ordinary place_instance.
    existing_instance = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            runner_to_shard={
                existing_runner: PipelineShardMetadata(
                    model_card=card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend="audio_cpp-vulkan",
                )
            },
            node_to_runner={node: existing_runner},
        ),
        hosts_by_node={node: []},
        ephemeral_port=52416,
    )
    def passthrough_downloads(downloads: dict[object, object]) -> dict[object, object]:
        return downloads

    def no_remote_code_approvals(_api: API) -> frozenset[str]:
        return frozenset()

    def no_engine_install(_api: API, _inst: object) -> None:
        return None

    api: Any = object.__new__(API)
    api._store_client = None
    api.node_id = NodeId("win-api-node")
    api.paused = False
    api.paused_ev = anyio.Event()
    api.state = SimpleNamespace(
        topology=topology,
        instances={existing_instance.instance_id: existing_instance},
        runners={},
        instance_failures=(),
        node_network={},
        downloads={},
        engine_package_needs={existing_runner: int(Memory.from_mb(2950).in_bytes)},
        model_engine_orders={},
    )
    api._telemetry_view = SimpleNamespace(
        node_resources=node_resources_map,
        node_memory={node: memory},
        node_system=igpu_system,
        effective_downloads=passthrough_downloads,
    )
    api._audio_cpp_prepare_events = {}
    api._audio_cpp_prepare_results = {}
    monkeypatch.setattr(
        API, "_load_authorized_model_card", AsyncMock(return_value=card)
    )
    monkeypatch.setattr(
        API, "_cluster_remote_code_approvals", no_remote_code_approvals
    )
    monkeypatch.setattr(API, "_engine_install_for_instance", no_engine_install)

    sent: list[object] = []

    async def handle_send(command: object) -> None:
        sent.append(command)
        if isinstance(command, PrepareAudioCpp):
            api._audio_cpp_prepare_results[command.command_id] = (
                AudioCppPreparationCompleted(
                    request_id=command.command_id,
                    target_node=node,
                    owner_node=command.owner_node,
                    success=True,
                    resources=cached,
                )
            )
            api._audio_cpp_prepare_events[command.command_id].set()

    api._send = AsyncMock(side_effect=handle_send)

    with pytest.raises(HTTPException) as vulkan_err:
        await api.create_instance(CreateInstanceParams(instance=exact_vulkan))
    assert vulkan_err.value.status_code == 503

    sent.clear()
    await api.place_instance(PlaceInstanceParams(model_id=card.model_id))
    assert isinstance(sent[-1], PlaceInstance)
    prepared_for_place = sent[-1].prepared_node_resources[node]
    assert "audio_cpp-vulkan" not in prepared_for_place.backends
    assert "audio_cpp-cpu" in prepared_for_place.backends

    # 2b. Concurrent PlaceInstance prepared before existing_instance committed (still
    # advertising audio_cpp-vulkan + audio_cpp-cpu) is rechecked by authoritative
    # master place_instance against shared_gpu_memory: dual-lane falls back to
    # audio_cpp-cpu, and a GPU-only card rejects against usable shared GPU memory
    # instead of falling through to the 20 GiB host RAM pool.
    from skulk.master.placement import PlacementError, place_instance
    from skulk.shared.types.worker.instances import InstanceMeta
    from skulk.shared.types.worker.shards import Sharding

    committed_instances = {existing_instance.instance_id: existing_instance}
    committed_needs = {existing_runner: int(Memory.from_mb(2950).in_bytes)}
    committed_vram = usable_vram_by_node(
        igpu_system,
        node_resources_map,
        node_memory={node: memory},
        current_instances=committed_instances,
        package_needs=committed_needs,
    )
    committed_ram = reserve_system_ram_usage(
        {node: memory},
        committed_instances,
        committed_vram,
        unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
            igpu_system, node_resources_map, node_memory={node: memory}
        ),
        node_resources=node_resources_map,
        package_needs=committed_needs,
    )
    committed_shared = shared_unified_gpu_memory_by_node(
        igpu_system,
        committed_ram,
        node_vram=committed_vram,
        current_instances=committed_instances,
        node_resources=node_resources_map,
        package_needs=committed_needs,
    )
    concurrent_placed = place_instance(
        PlaceInstance(
            model_card=card,
            sharding=Sharding.Pipeline,
            instance_meta=InstanceMeta.MlxRing,
            min_nodes=1,
            prepared_node_resources={node: cached},
        ),
        topology,
        committed_instances,
        committed_ram,
        {},
        required_nodes={node},
        node_resources=node_resources_map,
        node_vram=committed_vram,
        unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
            igpu_system, node_resources_map, node_memory=committed_ram
        ),
        package_needs=committed_needs,
        shared_gpu_memory=committed_shared,
    )
    new_instances = [
        inst
        for iid, inst in concurrent_placed.items()
        if iid != existing_instance.instance_id
    ]
    assert len(new_instances) == 1
    placed_shard = next(iter(new_instances[0].shard_assignments.runner_to_shard.values()))
    assert placed_shard.resolved_backend == "audio_cpp-cpu"

    vulkan_only_card = card.model_copy(
        update={
            "placement": card.placement.model_copy(
                update={"compatible_backends": ["audio_cpp-vulkan"]}
            )
        }
    )
    with pytest.raises(PlacementError, match="usable shared GPU memory"):
        place_instance(
            PlaceInstance(
                model_card=vulkan_only_card,
                sharding=Sharding.Pipeline,
                instance_meta=InstanceMeta.MlxRing,
                min_nodes=1,
                prepared_node_resources={node: cached},
            ),
            topology,
            committed_instances,
            committed_ram,
            {},
            required_nodes={node},
            node_resources=node_resources_map,
            node_vram=committed_vram,
            unified_memory_gpu_nodes=unified_memory_gpu_node_ids(
                igpu_system, node_resources_map, node_memory=committed_ram
            ),
            package_needs=committed_needs,
            shared_gpu_memory=committed_shared,
        )

    # 2c. Master._create_requested_instance and Master._place_requested_instance charge
    # unindexed _pending_instance_reservations and _steward_reserved_placements against
    # the DXGI shared-GPU cap before InstanceCreated applies (state.instances == {}).
    from skulk.master.main import Master
    from skulk.shared.types.state import State
    from skulk.shared.types.telemetry import TelemetryView

    big_card = card.model_copy(update={"storage_size": Memory.from_gb(4)})
    pending_vulkan = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=big_card.model_id,
            runner_to_shard={
                existing_runner: PipelineShardMetadata(
                    model_card=big_card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend="audio_cpp-vulkan",
                )
            },
            node_to_runner={node: existing_runner},
        ),
        hosts_by_node={node: []},
        ephemeral_port=52417,
    )
    second_vulkan = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=big_card.model_id,
            runner_to_shard={
                runner: PipelineShardMetadata(
                    model_card=big_card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend="audio_cpp-vulkan",
                )
            },
            node_to_runner={node: runner},
        ),
        hosts_by_node={node: []},
        ephemeral_port=52418,
    )
    master: Any = object.__new__(Master)
    master.state = State()
    master.state.topology.add_node(node)
    master._telemetry_view = TelemetryView()
    master._telemetry_view.node_resources[node] = cached
    master._telemetry_view.node_memory[node] = MemoryUsage.from_bytes(
        ram_total=Memory.from_gb(32).in_bytes,
        ram_available=Memory.from_gb(24).in_bytes,
        swap_total=0,
        swap_available=0,
    )
    master._telemetry_view.node_system[node] = SystemPerformanceProfile(
        accelerator=AcceleratorMetrics(
            vendor="intel",
            name="Intel(R) Graphics",
            unified_memory=True,
            vram_total_bytes=None,
            gtt_total_bytes=Memory.from_gb(6).in_bytes,
            addressable_memory_bytes=Memory.from_gb(6).in_bytes,
        )
    )
    master._runner_loaded_at = {}
    master._recently_freed_bytes = {}
    master._model_trust_approvals = set()
    master._model_engine_orders = {}
    master._ordered_model_cards = {big_card.model_id: big_card}

    def accept_order(_cmd: object) -> None:
        return None

    def empty_install_ids() -> dict[NodeId, str]:
        return {}

    monkeypatch.setattr(master, "_require_ordered_create_instance_card", accept_order)
    monkeypatch.setattr(master, "_require_ordered_place_instance_card", accept_order)
    monkeypatch.setattr(master, "_node_install_ids", empty_install_ids)

    for reservation_kind in ("pending", "steward"):
        master._pending_instance_reservations = (
            {pending_vulkan.instance_id: pending_vulkan}
            if reservation_kind == "pending"
            else {}
        )
        master._steward_reserved_placements = (
            {"proposal-1": {pending_vulkan.instance_id: pending_vulkan}}
            if reservation_kind == "steward"
            else {}
        )
        with pytest.raises(PlacementError, match="Insufficient GPU memory"):
            master._create_requested_instance(CreateInstance(instance=second_vulkan))
        fallback_placed = master._place_requested_instance(
            PlaceInstance(
                model_card=big_card,
                sharding=Sharding.Pipeline,
                instance_meta=InstanceMeta.MlxRing,
                min_nodes=1,
                prepared_node_resources={node: cached},
            )
        )
        fallback_inst = next(iter(fallback_placed.values()))
        fallback_shard = next(
            iter(fallback_inst.shard_assignments.runner_to_shard.values())
        )
        assert fallback_shard.resolved_backend == "audio_cpp-cpu"

    # 2d. Retained LlamaRpcInstance on a carve-less UMA iGPU conservatively blocks
    # additional GPU admission (0 remaining shared GPU budget) while permitting CPU fallback.
    from skulk.shared.types.worker.instances import LlamaRpcInstance
    from skulk.shared.types.worker.shards import RpcDonorShardMetadata

    rpc_donor_node = NodeId("win-rpc-donor")
    rpc_donor_runner = RunnerId("win-rpc-donor-runner")
    rpc_card = big_card.model_copy(
        update={
            "music": None,
            "tasks": [],
            "placement": big_card.placement.model_copy(
                update={"compatible_backends": ["llama_server-vulkan"]}
            ),
        }
    )
    rpc_instance = LlamaRpcInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=rpc_card.model_id,
            runner_to_shard={
                existing_runner: PipelineShardMetadata(
                    model_card=rpc_card,
                    device_rank=0,
                    world_size=2,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend="llama_server-vulkan",
                ),
                rpc_donor_runner: RpcDonorShardMetadata(
                    model_card=rpc_card,
                    device_rank=1,
                    world_size=2,
                    start_layer=0,
                    end_layer=0,
                    n_layers=1,
                    resolved_backend="llama_server-vulkan",
                ),
            },
            node_to_runner={node: existing_runner, rpc_donor_node: rpc_donor_runner},
        ),
        driver_node=node,
        donor_endpoints={rpc_donor_node: "198.51.100.10:52420"},
    )
    master._pending_instance_reservations = {}
    master._steward_reserved_placements = {}
    master.state.instances = {rpc_instance.instance_id: rpc_instance}
    rpc_shared = master._shared_gpu_memory_for_placement(
        master._telemetry_view.node_memory,
        {},
        master.state.instances,
        master._telemetry_view.node_resources,
    )
    assert rpc_shared[node] == Memory()
    with pytest.raises(PlacementError, match="Insufficient GPU memory"):
        master._create_requested_instance(CreateInstance(instance=second_vulkan))
    rpc_fallback = master._place_requested_instance(
        PlaceInstance(
            model_card=big_card,
            sharding=Sharding.Pipeline,
            instance_meta=InstanceMeta.MlxRing,
            min_nodes=1,
            prepared_node_resources={node: cached},
        )
    )
    rpc_new = [
        inst
        for iid, inst in rpc_fallback.items()
        if iid != rpc_instance.instance_id
    ]
    assert len(rpc_new) == 1
    assert (
        next(iter(rpc_new[0].shard_assignments.runner_to_shard.values())).resolved_backend
        == "audio_cpp-cpu"
    )

    # 3. Unmeasured discrete GPUs (unified_memory=False or None, vram_total_bytes=None)
    # remain refused on exact Vulkan mount even when gtt_total_bytes is populated.
    for unmeasured_flag in (False, None):
        api.state.instances = {}
        api.state.engine_package_needs = {}
        api._telemetry_view.node_system = {
            node: SystemPerformanceProfile(
                accelerator=AcceleratorMetrics(
                    vendor="intel",
                    name="Unmeasured Discrete GPU",
                    unified_memory=unmeasured_flag,
                    vram_total_bytes=None,
                    gtt_total_bytes=Memory.from_gb(8).in_bytes,
                    addressable_memory_bytes=Memory.from_gb(8).in_bytes,
                )
            )
        }
        sent.clear()
        with pytest.raises(HTTPException) as dgpu_err:
            await api.create_instance(CreateInstanceParams(instance=exact_vulkan))
        assert dgpu_err.value.status_code == 503
