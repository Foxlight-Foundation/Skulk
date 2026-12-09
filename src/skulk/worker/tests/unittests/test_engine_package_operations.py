# pyright: reportPrivateUsage=false
"""Worker execution of bounded engine package operations, cancellations and pin guards."""

import time
from pathlib import Path

import pytest

import skulk.engines.inventory as inventory_module
import skulk.facts as facts_module
import skulk.worker.main as worker_main
from skulk.engines.on_demand import constrain_resources_to_pins
from skulk.engines.tests.package_fixtures import install_test_package
from skulk.engines.updates import EngineUpdateService
from skulk.facts.derive import BackendDerivation
from skulk.facts.testing import make_facts
from skulk.shared.models.engine_memory_settings import engine_package_memory_settings
from skulk.shared.models.tests.test_engine_memory_settings import memory_card
from skulk.shared.types.commands import (
    ForwarderCommand,
    ForwarderDownloadCommand,
)
from skulk.shared.types.common import CommandId, NodeId
from skulk.shared.types.engine_pins import EnginePackagePin
from skulk.shared.types.events import (
    EnginePackageChangeCompleted,
    EnginePackageChangeRequested,
    EnginePackageOperationCancelRequested,
    EnginePackageOperationCompleted,
    EnginePackageOperationRequested,
    Event,
    IndexedEvent,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.store.config import StagingNodeConfig
from skulk.store.model_store_client import ModelStoreClient
from skulk.utils.channels import Receiver, channel
from skulk.worker.main import Worker

ENGINE_ID = "foxlight.tensorfold"
LANE = "rocm"
TAG = "tensorfold-rocm"
OWNER = NodeId("node-api")


def _worker(tmp_path: Path) -> tuple[Worker, Receiver[Event]]:
    _, indexed_receiver = channel[IndexedEvent]()
    event_sender, event_receiver = channel[Event]()
    command_sender, _ = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    worker = Worker(
        node_id=NodeId("node-worker"),
        event_receiver=indexed_receiver,
        event_sender=event_sender,
        command_sender=command_sender,
        download_command_sender=download_sender,
        store_client=ModelStoreClient(store_host="store.local"),
        staging_config=StagingNodeConfig(node_cache_path=str(tmp_path)),
    )
    worker._engine_updates = EngineUpdateService()
    return worker, event_receiver


async def test_worker_runs_guarded_activate_and_enforces_pin_and_active_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = tmp_path / "packages"
    facts = make_facts(platform="linux")
    monkeypatch.setattr(facts_module, "current_node_facts", lambda: facts)
    monkeypatch.setattr(facts_module, "refresh_node_facts", lambda: facts)
    monkeypatch.setattr(
        facts_module,
        "current_backend_derivation",
        lambda: BackendDerivation(
            backends=frozenset({TAG}),
            on_demand_backends=frozenset(),
            notes=(),
            conflicts=(),
        ),
    )

    first = install_test_package(tmp_path, packages, generation=1)
    second = install_test_package(tmp_path, packages, generation=2, activate=False)

    worker, event_receiver = _worker(tmp_path)

    async def _fake_gather() -> NodeResources:
        report = inventory_module.node_engine_package_report(root=packages)
        return NodeResources(
            backends=frozenset(report.builds),
            engine_builds=report.builds,
            engine_packages=report.packages,
            engine_package_operations=worker._engine_updates.list_operations(
                node_id=str(worker.node_id)
            ),
        )

    monkeypatch.setattr(worker, "_gather_node_resources", _fake_gather)
    worker._engine_packages_root = packages

    # Pin worker to first.digest -> unguarded ChangeEnginePackage(activate, second.digest) refuses!
    pin = EnginePackagePin(
        node_id=worker.node_id,
        engine_id=ENGINE_ID,
        lane=LANE,
        revision=1,
        pinned_build=first.digest,
    )
    worker.state = State(engine_package_pins={worker.node_id: {pin.slot: pin}})

    await worker._change_engine_package(
        EnginePackageChangeRequested(
            request_id=CommandId("req-pin-refuse"),
            target_node=worker.node_id,
            owner_node=OWNER,
            engine_id=ENGINE_ID,
            lane=LANE,
            action="activate",
            build=second.digest,
            expires_at=time.time() + 60,
        )
    )
    refused = event_receiver.receive_nowait()
    assert isinstance(refused, EnginePackageChangeCompleted)
    assert not refused.success
    assert refused.code == "pin_conflict"

    # Guarded EnginePackageOperationRequested with pin_action='pin_target' succeeds!
    await worker._run_engine_package_operation(
        EnginePackageOperationRequested(
            request_id=CommandId("req-op-act"),
            operation_id="worker-op-1",
            target_node=worker.node_id,
            owner_node=OWNER,
            kind="activate",
            engine_id=ENGINE_ID,
            lane=LANE,
            target_build=second.digest,
            expected_active_build=first.digest,
            pin_action="pin_target",
            expected_pin_revision=1,
            expires_at=time.time() + 60,
        )
    )
    completed = event_receiver.receive_nowait()
    assert isinstance(completed, EnginePackageOperationCompleted)
    assert completed.operation.phase == "completed"
    assert completed.operation.committed_active_build == second.digest
    assert completed.pin_action == "pin_target"
    assert completed.resources is not None
    assert completed.resources.engine_builds[TAG] == second.digest

    # Cancellation request on completed operation preserves committed_active_build!
    await worker._cancel_engine_package_operation(
        EnginePackageOperationCancelRequested(
            request_id=CommandId("req-op-cancel"),
            operation_id="worker-op-1",
            target_node=worker.node_id,
            owner_node=OWNER,
            expires_at=time.time() + 60,
        )
    )
    after_cancel = worker._engine_updates.get_operation("worker-op-1")
    assert after_cancel is not None
    assert after_cancel.phase == "completed"
    assert after_cancel.committed_active_build == second.digest


def test_local_shard_fit_error_uses_pinned_build_overhead_instead_of_active_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When active build A and pinned installed build P have different overheads, fit check uses P."""
    packages = tmp_path / "packages"
    active_overhead = 512 * 1024**2
    pinned_overhead = 2 * 1024**3

    active_build = install_test_package(
        tmp_path,
        packages,
        generation=1,
        overhead_bytes=active_overhead,
        activate=True,
    )
    pinned_build = install_test_package(
        tmp_path,
        packages,
        generation=2,
        overhead_bytes=pinned_overhead,
        activate=False,
    )

    facts = make_facts(platform="linux").model_copy(
        update={
            "engine_package_builds": {TAG: active_build.digest},
            "engine_package_overhead_bytes": {TAG: active_overhead},
        }
    )

    def _known_facts() -> object:
        return facts

    def _usable_vram() -> Memory:
        return Memory.from_gb(64)

    def _not_unified() -> bool:
        return False

    monkeypatch.setattr(facts_module, "known_node_facts", _known_facts)
    monkeypatch.setattr(worker_main, "_local_usable_vram", _usable_vram)
    monkeypatch.setattr(worker_main, "_local_unified_memory_gpu", _not_unified)

    report = inventory_module.node_engine_package_report(root=packages)
    base_resources = NodeResources(
        backends=frozenset({TAG}),
        engine_builds=report.builds,
        engine_memory_settings={
            TAG: engine_package_memory_settings(active_overhead),
        },
        engine_packages=report.packages,
    )
    pin = EnginePackagePin(
        node_id=NodeId("node-worker"),
        engine_id=ENGINE_ID,
        lane=LANE,
        revision=1,
        pinned_build=pinned_build.digest,
    )
    constrained = constrain_resources_to_pins(
        base_resources, {pin.slot: pin}, root=packages
    )
    assert constrained.engine_builds[TAG] == pinned_build.digest
    assert constrained.engine_memory_settings[TAG] == engine_package_memory_settings(
        pinned_overhead
    )

    worker, _ = _worker(tmp_path)
    worker._engine_packages_root = packages
    worker.state = State(engine_package_pins={worker.node_id: {pin.slot: pin}})

    pinned_shard = PipelineShardMetadata(
        model_card=memory_card(),
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=32,
        n_layers=32,
        resolved_backend=TAG,
        resolved_engine_build=pinned_build.digest,
        memory_settings=constrained.engine_memory_settings[TAG],
    )
    assert worker._local_shard_fit_error(pinned_shard) is None

    mismatched_shard = pinned_shard.model_copy(
        update={"memory_settings": engine_package_memory_settings(active_overhead)}
    )
    mismatch_error = worker._local_shard_fit_error(mismatched_shard)
    assert mismatch_error is not None
    assert "Engine/cache settings changed since placement" in mismatch_error
