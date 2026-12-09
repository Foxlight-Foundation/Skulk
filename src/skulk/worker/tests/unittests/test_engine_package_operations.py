# pyright: reportPrivateUsage=false
"""Worker execution of bounded engine package operations, cancellations and pin guards."""

import time
from pathlib import Path

import pytest

import skulk.engines.inventory as inventory_module
import skulk.facts as facts_module
from skulk.engines.tests.package_fixtures import install_test_package
from skulk.engines.updates import EngineUpdateService
from skulk.facts.derive import BackendDerivation
from skulk.facts.testing import make_facts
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
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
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
