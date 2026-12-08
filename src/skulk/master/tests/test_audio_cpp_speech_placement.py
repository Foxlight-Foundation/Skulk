"""A speech model places on the audio.cpp speech engine by lane and build."""

import pytest

from skulk.master.placement import (
    PlacementError,
    add_instance_to_placements,
    place_instance,
)
from skulk.master.placement_utils import usable_vram_by_node
from skulk.master.tests.conftest import create_node_memory, create_node_network
from skulk.master.tests.test_placement import place_instance_command
from skulk.shared.models.model_cards import (
    AudioCardConfig,
    AudioCardKind,
    ModelCard,
    ModelTask,
    PlacementCardConfig,
)
from skulk.shared.topology import Topology
from skulk.shared.types.commands import CreateInstance
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources

_BUILD = "audio.cpp-speech@sha256:" + "a" * 64
_NODE = NodeId("amd-node")


def _card(*backends: str) -> ModelCard:
    return ModelCard(
        model_id=ModelId("audio-cpp/speech-test"),
        source_revision="a" * 40,
        gguf_file="speech-q8_0.gguf",
        storage_size=Memory.from_gb(2),
        n_layers=1,
        hidden_size=32,
        supports_tensor=False,
        tasks=[ModelTask.TextToSpeech],
        family="qwen3_tts",
        audio=AudioCardConfig(kind=AudioCardKind.TextToSpeech),
        placement=PlacementCardConfig(compatible_backends=frozenset(backends)),
    )


def _place(card: ModelCard, resources: NodeResources) -> None:
    topology = Topology()
    topology.add_node(_NODE)
    placements = place_instance(
        place_instance_command(card),
        topology,
        {},
        {_NODE: create_node_memory(Memory.from_gb(32).in_bytes)},
        {_NODE: create_node_network()},
        node_resources={_NODE: resources},
        node_vram={_NODE: Memory.from_gb(16)},
    )
    instance = next(iter(placements.values()))
    shard = next(iter(instance.shard_assignments.runner_to_shard.values()))
    assert shard.resolved_backend == "audio_cpp_speech-vulkan"
    assert shard.resolved_engine_build == _BUILD


@pytest.mark.parametrize("on_demand", [False, True])
def test_bare_engine_card_places_on_a_lane_with_its_build(on_demand: bool) -> None:
    """The card names the engine; the shard names the lane and the exact build."""
    lane = "audio_cpp_speech-vulkan"
    tags = frozenset({"audio_cpp_speech", lane})
    _place(
        _card("audio_cpp_speech"),
        NodeResources(
            backends=tags,
            on_demand_backends=tags if on_demand else frozenset(),
            installable_engine_builds={lane: _BUILD} if on_demand else {},
            engine_builds={} if on_demand else {lane: _BUILD, "audio_cpp_speech": _BUILD},
        ),
    )


def test_speech_card_is_not_placed_on_the_music_engine() -> None:
    """A node with only the audio.cpp music engine cannot take a speech card."""
    topology = Topology()
    topology.add_node(_NODE)

    with pytest.raises(PlacementError):
        place_instance(
            place_instance_command(_card("audio_cpp_speech")),
            topology,
            {},
            {_NODE: create_node_memory(Memory.from_gb(32).in_bytes)},
            {_NODE: create_node_network()},
            node_resources={
                _NODE: NodeResources(
                    backends=frozenset({"audio_cpp", "audio_cpp-vulkan"}),
                    engine_builds={"audio_cpp-vulkan": "audio.cpp@sha256:" + "b" * 64},
                )
            },
            node_vram={_NODE: Memory.from_gb(16)},
        )


def _place_on_cpu_lane(ram_gb: float, vram_gb: float) -> None:
    """Place the 2 GB card on the speech CPU lane of a node that also has a GPU."""
    lane = "audio_cpp_speech-cpu"
    topology = Topology()
    topology.add_node(_NODE)
    placements = place_instance(
        place_instance_command(_card(lane)),
        topology,
        {},
        {_NODE: create_node_memory(Memory.from_gb(ram_gb).in_bytes)},
        {_NODE: create_node_network()},
        node_resources={
            _NODE: NodeResources(
                backends=frozenset({"audio_cpp_speech", lane, "llama_server-cuda"}),
                engine_builds={lane: _BUILD},
            )
        },
        node_vram={_NODE: Memory.from_gb(vram_gb)},
    )
    shard = next(
        iter(next(iter(placements.values())).shard_assignments.runner_to_shard.values())
    )
    assert shard.resolved_backend == lane


def test_cpu_lane_is_admitted_against_system_ram_on_a_gpu_node() -> None:
    """The CPU server loads into RAM, whatever the node's GPU has free."""
    # Ample RAM and a nearly full GPU: the CPU lane still fits.
    _place_on_cpu_lane(ram_gb=64, vram_gb=0.5)
    # A large free GPU does not make up for RAM the CPU server would need.
    with pytest.raises(PlacementError):
        _place_on_cpu_lane(ram_gb=2, vram_gb=48)


def test_node_whose_only_gpu_engine_is_speech_reports_usable_vram() -> None:
    """A speech GPU lane makes the node's VRAM count; its CPU lane does not."""
    from skulk.shared.types.profiling import (
        AcceleratorMetrics,
        SystemPerformanceProfile,
    )

    system = {
        _NODE: SystemPerformanceProfile(
            accelerator=AcceleratorMetrics(
                vendor="nvidia",
                name="GPU",
                vram_total_bytes=24 * 1024**3,
                vram_used_bytes=4 * 1024**3,
            )
        )
    }

    def usable(*tags: str) -> bool:
        return _NODE in usable_vram_by_node(
            system, {_NODE: NodeResources(backends=frozenset(tags))}
        )

    assert usable("audio_cpp_speech", "audio_cpp_speech-cuda")
    assert usable("audio_cpp_speech", "audio_cpp_speech-vulkan")
    assert not usable("audio_cpp_speech", "audio_cpp_speech-cpu")


@pytest.mark.parametrize("on_demand", [False, True])
@pytest.mark.parametrize("names_lane", [True, False])
def test_exact_placement_binds_the_lane_build(on_demand: bool, names_lane: bool) -> None:
    """An exact placement without a build gets the lane's, installed or offered."""
    lane = "audio_cpp_speech-vulkan"
    tags = frozenset({"audio_cpp_speech", lane})
    resources = NodeResources(
        backends=tags,
        on_demand_backends=tags if on_demand else frozenset(),
        installable_engine_builds={lane: _BUILD} if on_demand else {},
        engine_builds={} if on_demand else {lane: _BUILD, "audio_cpp_speech": _BUILD},
    )
    topology = Topology()
    topology.add_node(_NODE)
    memory = {_NODE: create_node_memory(Memory.from_gb(32).in_bytes)}
    placed = next(
        iter(
            place_instance(
                place_instance_command(_card("audio_cpp_speech")),
                topology,
                {},
                memory,
                {_NODE: create_node_network()},
                node_resources={_NODE: resources},
                node_vram={_NODE: Memory.from_gb(16)},
            ).values()
        )
    )
    assignments = placed.shard_assignments
    unbound = placed.model_copy(
        update={
            "shard_assignments": assignments.model_copy(
                update={
                    "runner_to_shard": {
                        runner: shard.model_copy(
                            update={
                                "resolved_backend": lane if names_lane else None,
                                "resolved_engine_build": None,
                            }
                        )
                        for runner, shard in assignments.runner_to_shard.items()
                    }
                }
            )
        }
    )

    placements = add_instance_to_placements(
        CreateInstance(instance=unbound),
        topology,
        {},
        memory,
        node_vram={_NODE: Memory.from_gb(16)},
        node_resources={_NODE: resources},
    )

    shard = next(
        iter(next(iter(placements.values())).shard_assignments.runner_to_shard.values())
    )
    assert shard.resolved_backend == lane
    assert shard.resolved_engine_build == _BUILD


def test_exact_cpu_lane_placement_is_checked_against_system_memory() -> None:
    """An exact CPU placement cannot skip the weights and working reserve."""
    lane = "audio_cpp_speech-cpu"
    resources = NodeResources(
        backends=frozenset({"audio_cpp_speech", lane}),
        engine_builds={lane: _BUILD},
    )
    topology = Topology()
    topology.add_node(_NODE)
    roomy = {_NODE: create_node_memory(Memory.from_gb(64).in_bytes)}
    placed = next(
        iter(
            place_instance(
                place_instance_command(_card(lane)),
                topology,
                {},
                roomy,
                {_NODE: create_node_network()},
                node_resources={_NODE: resources},
            ).values()
        )
    )

    # The same exact instance on a node with 3 GB free: 2 GB of weights plus
    # the 2 GiB reserve do not fit.
    with pytest.raises(PlacementError, match="Insufficient system memory"):
        add_instance_to_placements(
            CreateInstance(instance=placed),
            topology,
            {},
            {_NODE: create_node_memory(Memory.from_gb(3).in_bytes)},
            node_resources={_NODE: resources},
        )
    assert add_instance_to_placements(
        CreateInstance(instance=placed),
        topology,
        {},
        roomy,
        node_resources={_NODE: resources},
    )


def _exact_bare(
    resources: NodeResources, *, vram_gb: float, build: str | None = None
) -> str | None:
    """Create an exact instance whose shard names only the engine; return its lane."""
    topology = Topology()
    topology.add_node(_NODE)
    memory = {_NODE: create_node_memory(Memory.from_gb(64).in_bytes)}
    placed = next(
        iter(
            place_instance(
                place_instance_command(_card("audio_cpp_speech")),
                topology,
                {},
                memory,
                {_NODE: create_node_network()},
                node_resources={_NODE: resources},
                node_vram={_NODE: Memory.from_gb(16)},
            ).values()
        )
    )
    assignments = placed.shard_assignments
    bare = placed.model_copy(
        update={
            "shard_assignments": assignments.model_copy(
                update={
                    "runner_to_shard": {
                        runner: shard.model_copy(
                            update={
                                "resolved_backend": "audio_cpp_speech",
                                "resolved_engine_build": build,
                            }
                        )
                        for runner, shard in assignments.runner_to_shard.items()
                    }
                }
            )
        }
    )
    placements = add_instance_to_placements(
        CreateInstance(instance=bare),
        topology,
        {},
        memory,
        node_vram={_NODE: Memory.from_gb(vram_gb)},
        node_resources={_NODE: resources},
    )
    shard = next(
        iter(next(iter(placements.values())).shard_assignments.runner_to_shard.values())
    )
    assert shard.resolved_engine_build == _BUILD
    return shard.resolved_backend


def test_exact_placement_naming_only_the_engine_is_admitted_on_its_lane() -> None:
    """The bare engine resolves to the lane that will run, and its memory is checked."""
    lane = "audio_cpp_speech-vulkan"
    resources = NodeResources(
        backends=frozenset({"audio_cpp_speech", lane}),
        engine_builds={lane: _BUILD, "audio_cpp_speech": _BUILD},
    )

    assert _exact_bare(resources, vram_gb=16) == lane
    assert _exact_bare(resources, vram_gb=16, build=_BUILD) == lane
    # 2 GB of weights plus the 2 GiB reserve do not fit in 3 GB of GPU memory.
    with pytest.raises(PlacementError, match="Insufficient"):
        _exact_bare(resources, vram_gb=3)
    with pytest.raises(PlacementError, match="verified engine build"):
        _exact_bare(
            resources, vram_gb=16, build="audio.cpp-speech@sha256:" + "b" * 64
        )
