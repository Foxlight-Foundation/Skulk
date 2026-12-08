"""A GB10's committed placements may take its whole pool less the OS headroom."""

from skulk.master.placement_utils import (
    gb10_node_ids,
    reserve_system_ram_usage,
    usable_vram_by_node,
)
from skulk.master.tests.conftest import create_node_memory
from skulk.shared.models.memory_estimate import (
    GPU_WORKING_SET_FRACTION,
    UMA_GPU_OS_HEADROOM,
    estimate_shard_footprint,
    shard_admission_context_tokens,
)
from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.common import NodeId
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import (
    AcceleratorMetrics,
    NodeResources,
    SystemPerformanceProfile,
)
from skulk.shared.types.worker.instances import InstanceId, MlxRingInstance
from skulk.shared.types.worker.runners import RunnerId, ShardAssignments
from skulk.shared.types.worker.shards import PipelineShardMetadata

TOTAL = Memory.from_gb(128).in_bytes
BACKEND = "llama_server-cuda"
CONTEXT = 8192


def _gb10() -> SystemPerformanceProfile:
    return SystemPerformanceProfile(
        accelerator=AcceleratorMetrics(
            vendor="nvidia",
            name="NVIDIA GB10",
            compute_capability="12.1",
            vram_total_bytes=TOTAL,
            vram_used_bytes=Memory.from_gb(8).in_bytes,
        )
    )


def _placed(
    node: NodeId, storage_gb: int = 60
) -> tuple[MlxRingInstance, PipelineShardMetadata]:
    card = ModelCard(
        model_id=ModelId("test/large-text"),
        storage_size=Memory.from_gb(storage_gb),
        n_layers=32,
        hidden_size=4096,
        supports_tensor=False,
        num_key_value_heads=8,
        tasks=[ModelTask.TextGeneration],
    )
    runner = RunnerId()
    shard = PipelineShardMetadata(
        model_card=card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=32,
        n_layers=32,
        resolved_backend=BACKEND,
    )
    instance = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            node_to_runner={node: runner},
            runner_to_shard={runner: shard},
        ),
        hosts_by_node={},
        ephemeral_port=50000,
        context_token_limit=CONTEXT,
    )
    return instance, shard


def test_gpu_pool_reserves_against_total_less_os_headroom() -> None:
    """The committed ceiling is the pool less 16 GB, not the Apple 75% fraction."""
    node = NodeId()
    instance, shard = _placed(node)
    memory = create_node_memory(Memory.from_gb(110).in_bytes, ram_total=TOTAL)
    footprint = estimate_shard_footprint(
        shard.model_card,
        1.0,
        resolved_backend=BACKEND,
        cache_layer_count=32,
        context_budget=CONTEXT,
    ).in_bytes

    usable = usable_vram_by_node(
        {node: _gb10()},
        {node: NodeResources(backends=frozenset({BACKEND}))},
        node_memory={node: memory},
        current_instances={instance.instance_id: instance},
    )[node].in_bytes

    ceiling = TOTAL - UMA_GPU_OS_HEADROOM.in_bytes
    assert usable == ceiling - footprint
    assert usable > int(TOTAL * GPU_WORKING_SET_FRACTION) - footprint


def test_system_ram_reservation_keeps_the_headroom_for_admission() -> None:
    """On a GB10 admission keeps the headroom; the pool input leaves it out."""
    node = NodeId()
    instance, shard = _placed(node)
    memory = {node: create_node_memory(Memory.from_gb(110).in_bytes, ram_total=TOTAL)}
    instances = {instance.instance_id: instance}
    footprint = estimate_shard_footprint(
        shard.model_card,
        1.0,
        resolved_backend=BACKEND,
        cache_layer_count=32,
        context_budget=shard_admission_context_tokens(shard, CONTEXT),
    ).in_bytes
    systems = {node: _gb10()}
    gb10 = gb10_node_ids(systems, memory)
    assert gb10 == frozenset({node})

    reserved = reserve_system_ram_usage(
        memory,
        instances,
        {node: Memory.from_gb(100)},
        unified_memory_gpu_nodes=frozenset({node}),
        gb10_nodes=gb10,
    )[node].ram_available.in_bytes
    apple_fraction = reserve_system_ram_usage(
        memory,
        instances,
        {node: Memory.from_gb(100)},
        unified_memory_gpu_nodes=frozenset({node}),
    )[node].ram_available.in_bytes

    pool_input = reserve_system_ram_usage(
        memory,
        instances,
        {node: Memory.from_gb(100)},
        unified_memory_gpu_nodes=frozenset({node}),
        gb10_nodes=gb10,
        gb10_pool_input=True,
    )[node].ram_available.in_bytes

    assert reserved == TOTAL - UMA_GPU_OS_HEADROOM.in_bytes - footprint
    assert pool_input == TOTAL - footprint
    assert apple_fraction == int(TOTAL * GPU_WORKING_SET_FRACTION) - footprint


def test_a_gb10_without_a_memory_reading_is_not_counted() -> None:
    """With no host reading the GB10 pool is unmeasured, so no ceiling applies."""
    node = NodeId()
    assert gb10_node_ids({node: _gb10()}, {}) == frozenset()


def test_master_inputs_charge_the_os_headroom_once() -> None:
    """Reserving host memory, then deriving the GPU pool, keeps 16 GB once.

    128 GB total, 56 GB free, one 64 GB placement: the pool is the smaller of
    free less the headroom (40 GB) and total less the headroom less the
    placement (48 GB), not free less the headroom twice.
    """
    node = NodeId()
    # A small model whose engine states 64 GB, so the placement is charged
    # exactly 64 GB whatever the estimate.
    instance, _shard = _placed(node, storage_gb=8)
    instances = {instance.instance_id: instance}
    systems = {node: _gb10()}
    resources = {node: NodeResources(backends=frozenset({BACKEND}))}
    memory = {node: create_node_memory(Memory.from_gb(56).in_bytes, ram_total=TOTAL)}
    committed = Memory.from_gb(64).in_bytes
    needs = {runner: committed for runner in instance.shard_assignments.runner_to_shard}

    reserved = reserve_system_ram_usage(
        memory,
        instances,
        usable_vram_by_node(systems, resources, node_memory=memory),
        unified_memory_gpu_nodes=frozenset({node}),
        gb10_nodes=gb10_node_ids(systems, memory),
        gb10_pool_input=True,
        package_needs=needs,
    )
    pool = usable_vram_by_node(
        systems,
        resources,
        node_memory=reserved,
        current_instances=instances,
        package_needs=needs,
    )[node].in_bytes

    headroom = UMA_GPU_OS_HEADROOM.in_bytes
    assert pool == min(
        Memory.from_gb(56).in_bytes - headroom, TOTAL - headroom - committed
    )


def test_cpu_admission_keeps_the_ceiling_when_gpu_work_is_committed() -> None:
    """A CPU lane cannot push a GB10's commitments past total less 16 GB.

    128 GB total, 70 GB free, 100 GB committed to GPU work: the admission
    budget is 12 GB (112 less 100), so a 20 GB CPU workload is refused.
    """
    node = NodeId()
    instance, _shard = _placed(node, storage_gb=8)
    instances = {instance.instance_id: instance}
    systems = {node: _gb10()}
    memory = {node: create_node_memory(Memory.from_gb(70).in_bytes, ram_total=TOTAL)}
    committed = Memory.from_gb(100).in_bytes
    needs = {runner: committed for runner in instance.shard_assignments.runner_to_shard}

    budget = reserve_system_ram_usage(
        memory,
        instances,
        {node: Memory.from_gb(100)},
        unified_memory_gpu_nodes=frozenset({node}),
        gb10_nodes=gb10_node_ids(systems, memory),
        package_needs=needs,
    )[node].ram_available.in_bytes

    assert budget == TOTAL - UMA_GPU_OS_HEADROOM.in_bytes - committed
    assert budget < Memory.from_gb(20).in_bytes
