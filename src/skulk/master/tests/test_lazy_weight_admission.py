# pyright: reportPrivateUsage=false
"""Weights a served engine reads on demand are admitted only where that is on."""

import pytest
from pydantic import ValidationError

from skulk.master.placement import PlacementError, place_instance
from skulk.master.placement_utils import filter_cycles_by_memory
from skulk.master.tests.conftest import create_node_memory, create_node_network
from skulk.master.tests.test_placement import place_instance_command
from skulk.shared.models.llama_server_settings import LlamaServerSettings
from skulk.shared.models.memory_estimate import (
    LLAMA_CPP_MEMORY_OVERHEAD_FACTOR,
    engine_parameter_bytes,
    estimate_shard_footprint,
    lazy_weight_bytes,
)
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelId,
    ModelTask,
    PlacementCardConfig,
    RuntimeCapabilityCardConfig,
)
from skulk.shared.topology import Topology
from skulk.shared.types.common import NodeId
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.topology import Cycle
from skulk.worker.runner.llama_server.runner import _lazy_mode_server_args

_STORED = Memory.from_gb(30)
_LAZY = Memory.from_gb(10)


def _card(*, lazy_bytes: int | None = _LAZY.in_bytes) -> ModelCard:
    return ModelCard(
        model_id=ModelId("test/table-gguf"),
        storage_size=_STORED,
        n_layers=4,
        hidden_size=64,
        supports_tensor=False,
        num_key_value_heads=2,
        context_length=32768,
        tasks=[ModelTask.TextGeneration],
        gguf_file="model.gguf",
        runtime=RuntimeCapabilityCardConfig(served_lazy_weight_bytes=lazy_bytes),
        placement=PlacementCardConfig(
            compatible_backends=frozenset({"llama_server-vulkan", "llama_cpp-vulkan"})
        ),
    )


def test_on_demand_weights_are_left_out_only_on_the_served_engine() -> None:
    card = _card()
    for backend in ("llama_server-vulkan", "llama_server-cuda", "llama_server-cpu"):
        assert lazy_weight_bytes(card, resolved_backend=backend) == _LAZY
        assert engine_parameter_bytes(card, resolved_backend=backend) == (
            _STORED - _LAZY
        )
    # The in-process binding keeps every weight in memory, and an unresolved
    # backend has not shown that the setting is on.
    for backend in ("llama_cpp-vulkan", "mlx", None):
        assert lazy_weight_bytes(card, resolved_backend=backend) == Memory()
        assert engine_parameter_bytes(card, resolved_backend=backend) == _STORED
    assert lazy_weight_bytes(
        _card(lazy_bytes=None), resolved_backend="llama_server-vulkan"
    ) == Memory()


def test_worker_footprint_drops_by_the_on_demand_weights_and_their_overhead() -> None:
    card = _card()
    settings = LlamaServerSettings()
    served = estimate_shard_footprint(
        card,
        1.0,
        8192,
        resolved_backend="llama_server-vulkan",
        llama_server_settings=settings,
    )
    in_process = estimate_shard_footprint(
        card, 1.0, 8192, resolved_backend="llama_cpp-vulkan"
    )
    assert in_process.in_bytes - served.in_bytes == pytest.approx(
        _LAZY.in_bytes * LLAMA_CPP_MEMORY_OVERHEAD_FACTOR, abs=1024
    )


def test_planner_admits_the_same_node_the_worker_guard_accepts() -> None:
    """A node too small for the whole file fits once the table stays on disk."""
    node = NodeId()
    memory = {node: create_node_memory(Memory.from_gb(64).in_bytes)}
    budget = Memory.from_gb(26)
    for card, backend, accepted in [
        (_card(), "llama_server-vulkan", True),
        (_card(), "llama_cpp-vulkan", False),
        (_card(lazy_bytes=None), "llama_server-vulkan", False),
    ]:
        cycles, _ = filter_cycles_by_memory(
            [Cycle(node_ids=[node])],
            memory,
            card,
            node_vram={node: budget},
            resolved_backends={node: backend},
            llama_server_settings={node: LlamaServerSettings()},
        )
        assert bool(cycles) is accepted, (backend, card.runtime)
        footprint = estimate_shard_footprint(
            card,
            1.0,
            8192,
            resolved_backend=backend,
            llama_server_settings=LlamaServerSettings(),
        )
        assert (footprint <= budget) is accepted, (backend, card.runtime)


def test_server_is_started_in_lazy_mode_only_for_a_card_that_asks() -> None:
    assert _lazy_mode_server_args(_card().runtime) == ["--lazy-mode", "on"]
    assert _lazy_mode_server_args(_card(lazy_bytes=None).runtime) == []
    assert _lazy_mode_server_args(None) == []


def test_on_demand_weights_must_be_part_of_a_gguf() -> None:
    with pytest.raises(ValidationError, match="smaller than the stored weights"):
        _card(lazy_bytes=_STORED.in_bytes)
    with pytest.raises(ValidationError):
        RuntimeCapabilityCardConfig(served_lazy_weight_bytes=0)
    with pytest.raises(ValidationError, match="requires gguf_file"):
        ModelCard(
            model_id=ModelId("test/no-gguf"),
            storage_size=_STORED,
            n_layers=4,
            hidden_size=64,
            supports_tensor=True,
            tasks=[ModelTask.TextGeneration],
            runtime=RuntimeCapabilityCardConfig(
                served_lazy_weight_bytes=_LAZY.in_bytes
            ),
        )


def _place(card: ModelCard, backends: frozenset[str]) -> str | None:
    """Place ``card`` on one node with 26 GB of usable GPU memory."""
    node = NodeId()
    topology = Topology()
    topology.add_node(node)
    placements = place_instance(
        place_instance_command(card),
        topology,
        {},
        {node: create_node_memory(Memory.from_gb(64).in_bytes)},
        {node: create_node_network()},
        node_resources={
            node: NodeResources(
                backends=backends, llama_server_settings=LlamaServerSettings()
            )
        },
        node_vram={node: Memory.from_gb(26)},
    )
    instance = next(iter(placements.values()))
    shard = next(iter(instance.shard_assignments.runner_to_shard.values()))
    return shard.resolved_backend


def test_placement_succeeds_end_to_end_on_a_node_smaller_than_the_file() -> None:
    """Every placement check counts the same resident weights, start to finish.

    The stored file is 30 GB and the node can use 26 GB. With 10 GB read on
    demand the served engine fits; shard allocation must agree with the cycle
    filter, or the placement fails after being admitted.
    """
    served = frozenset({"llama_server-vulkan", "llama_server"})
    assert _place(_card(), served) == "llama_server-vulkan"
    with pytest.raises(PlacementError):
        _place(_card(lazy_bytes=None), served)
    # A node with only the in-process engine keeps every weight in memory.
    with pytest.raises(PlacementError):
        _place(_card(), frozenset({"llama_cpp-vulkan", "llama_cpp"}))


def test_cards_without_the_new_fields_keep_their_serialized_form() -> None:
    """Unset fields are left out, so earlier card digests do not change."""
    plain = _card(lazy_bytes=None)
    dumped = plain.model_dump(mode="json")
    assert "served_lazy_weight_bytes" not in dumped["runtime"]
    assert _card().model_dump(mode="json")["runtime"]["served_lazy_weight_bytes"] == (
        _LAZY.in_bytes
    )
    assert ModelCard.model_validate(dumped) == plain
    assert ModelCard.model_validate(_card().model_dump(mode="json")) == _card()
