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


@pytest.mark.parametrize("kind", ["activate", "rollback"])
@pytest.mark.parametrize(
    "race",
    [
        "expiry",
        "pin",
        "clear",
        "shutdown",
        "election",
        "cancel",
        "active",
        "retirement",
    ],
)
def test_commit_rechecks_worker_authority_under_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, race: str
) -> None:
    """Inject a race before each pointer change and preserve the last authorized state."""
    from skulk.engines.tests.test_profile_dispatch import register_test_reader
    from skulk.provisioning.engine_install import (
        activate_engine_generation,
        active_engine_generation,
        rollback_engine_generation,
    )
    from skulk.shared.topology import Topology
    from skulk.shared.types.common import SessionId

    root = tmp_path / "packages"
    first = install_test_package(tmp_path, root, generation=1)
    second = install_test_package(
        tmp_path, root, generation=2, activate=kind == "rollback"
    )
    third = install_test_package(tmp_path, root, generation=3, activate=False)
    worker, _ = _worker(tmp_path)
    node = worker.node_id
    t = Topology()
    t.add_node(node)
    t.add_node(OWNER)
    clock = time.time()
    view = register_test_reader(monkeypatch, node, NodeResources(), int(clock))
    register_test_reader(
        monkeypatch,
        OWNER,
        NodeResources(participation="management"),
        int(clock),
        view=view,
    )
    worker._telemetry_view = view
    initial = EnginePackagePin(
        node_id=node,
        engine_id=ENGINE_ID,
        lane=LANE,
        revision=1,
        pinned_build=first.digest,
    )
    worker.state = State(
        topology=t, engine_package_pins={node: {initial.slot: initial}}
    )
    active = active_engine_generation(ENGINE_ID, LANE, root=root)
    prior = rollback_engine_generation(ENGINE_ID, LANE, root=root)
    target = first.digest if kind == "rollback" else second.digest
    request = EnginePackageOperationRequested(
        request_id=CommandId("cmd"),
        operation_id="race",
        target_node=node,
        owner_node=OWNER,
        kind="rollback" if kind == "rollback" else "activate",
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=target,
        expected_active_build=active,
        expected_pin_revision=1,
        pin_action="pin_target",
        expires_at=clock + 60,
    )
    guard = worker._engine_commit_guard(request)

    def interfere() -> None:
        if race == "expiry":
            monkeypatch.setattr(time, "time", lambda: request.expires_at)
        elif race in {"pin", "clear"}:
            changed = initial.model_copy(
                update={
                    "revision": 2,
                    "pinned_build": None if race == "clear" else first.digest,
                }
            )
            worker.state = worker.state.model_copy(
                update={"engine_package_pins": {node: {changed.slot: changed}}}
            )
        elif race == "shutdown":
            worker._shutdown_requested = True
        elif race == "election":
            view.profile_readers.elect(
                SessionId(master_node_id=OWNER, election_clock=2)
            )
        elif race == "cancel":
            worker._engine_updates.cancel_operation("race")
        elif race == "active":
            activate_engine_generation(ENGINE_ID, LANE, third.digest, root=root)
        elif race == "retirement":
            view.prune(node)

    result = worker._engine_updates.run_operation(
        operation_id="race",
        node_id=node,
        kind=request.kind,
        engine_id=ENGINE_ID,
        lane=LANE,
        facts=make_facts(platform="linux"),
        root=root,
        target_build=target,
        expected_active_build=active,
        pin_action="pin_target",
        pin_state=initial,
        expected_pin_revision=1,
        before_flip_hook=interfere,
        authorize_commit=guard,
    )
    assert result.phase == ("cancelled" if race == "cancel" else "failed")
    if race != "cancel":
        assert result.error_code == (
            "active_build_changed"
            if race == "active"
            else "pin_revision_conflict"
            if race in {"pin", "clear"}
            else "node_unavailable"
        )
    assert active_engine_generation(ENGINE_ID, LANE, root=root) == (
        third.digest if race == "active" else active
    )
    assert rollback_engine_generation(ENGINE_ID, LANE, root=root) == (
        active if race == "active" else prior
    )


def test_profile_pointer_requires_live_registration_and_reconciled_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require an enabled, registered worker and acknowledged policy to activate a profile."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from skulk.engines.actions import EngineActionRefusedError
    from skulk.engines.tests.test_offline_placement import (
        _ENGINE,
        _TAG,
        _descriptor,
        _Store,
    )
    from skulk.engines.tests.test_profile_dispatch import register_test_reader
    from skulk.provisioning.engine_install import installed_engine_generation
    from skulk.provisioning.tests.test_engine_index import _trust
    from skulk.shared.topology import Topology
    from skulk.shared.types.engine_packages import NodeEnginePackage
    from skulk.shared.types.telemetry import NodeTelemetry

    key = Ed25519PrivateKey.generate()
    store = _Store(tmp_path / "packages", key, _trust(key))
    package = store.build(1, _descriptor())
    package.stage(store.root)
    staged = installed_engine_generation(_ENGINE, LANE, package.digest, root=store.root)
    worker, _ = _worker(tmp_path)
    node = worker.node_id
    t = Topology()
    t.add_node(node)
    t.add_node(OWNER)
    t.add_node(NodeId("legacy"))
    worker.state = State(topology=t)
    request = EnginePackageOperationRequested(
        request_id=CommandId("cmd"),
        operation_id="staged",
        target_node=node,
        owner_node=OWNER,
        kind="activate",
        engine_id=_ENGINE,
        lane=LANE,
        target_build=package.digest,
        expires_at=time.time() + 60,
    )
    with pytest.raises(EngineActionRefusedError, match="node_unavailable"):
        worker._engine_commit_guard(request)(staged)
    now = int(time.time())
    row = NodeEnginePackage(
        engine_id=_ENGINE,
        lane=LANE,
        backend_tag=_TAG,
        status="staged",
        installed_builds=(package.digest,),
    )
    raw = NodeResources(engine_packages=(row,))
    view = register_test_reader(monkeypatch, node, raw, now)
    register_test_reader(
        monkeypatch, OWNER, NodeResources(participation="management"), now, view=view
    )
    worker._telemetry_view = view
    with pytest.raises(EngineActionRefusedError, match="node_unavailable"):
        worker._engine_commit_guard(request)(staged)
    t.remove_node(NodeId("legacy"))
    worker._engine_commit_guard(request)(staged)
    old = NodeId("prior")
    prior = EnginePackagePin(
        node_id=old,
        engine_id=_ENGINE,
        lane=LANE,
        revision=2,
        pinned_build=package.digest,
    )
    pins = {old: {prior.slot: prior}}
    worker.state = worker.state.model_copy(update={"engine_package_pins": pins})
    with pytest.raises(EngineActionRefusedError, match="pin_revision_conflict"):
        worker._engine_commit_guard(request)(staged)
    pins[node] = {
        prior.slot: prior.model_copy(
            update={"node_id": node, "revision": 3, "pinned_build": None}
        )
    }
    with pytest.raises(EngineActionRefusedError, match="pin_revision_conflict"):
        worker._engine_commit_guard(request)(staged)
    updated = NodeResources(
        engine_packages=(row.model_copy(update={"pin_revision": 3}),)
    )
    view.apply(
        NodeTelemetry(node_id=node, info=view.profile_readers.advertise(node, updated))
    )
    guard = worker._engine_commit_guard(request)
    guard(staged)
    view.prune(OWNER)
    with pytest.raises(EngineActionRefusedError, match="node_unavailable"):
        guard(staged)
