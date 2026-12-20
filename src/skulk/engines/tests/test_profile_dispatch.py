# pyright: reportPrivateUsage=false
"""Profiled production placement and worker checks, with local disposable inputs."""

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import JsonValue

from skulk import facts
from skulk.engines import inventory, on_demand, profile_authority
from skulk.engines.artifact_facts import ArtifactBinding, ArtifactSelection
from skulk.engines.compatibility import evaluate_card_descriptor_compatibility
from skulk.engines.profile_authority import (
    PROFILE_READER,
    authorized_selection,
    check_worker_profile,
)
from skulk.engines.tests.test_offline_placement import (
    _ADMIN,
    _ENGINE,
    _HOST,
    _ID,
    _MARKER,
    _NODE,
    _TAG,
    _descriptor,
    _Store,
)
from skulk.engines.tests.test_offline_placement import (
    offline_store as offline_store,
)
from skulk.engines.tests.test_on_demand import STRIX
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.facts.testing import make_facts
from skulk.master.placement import (
    PlacementError,
    add_instance_to_placements,
    place_instance,
)
from skulk.master.tests.test_placement import place_instance_command
from skulk.provisioning.engine_install import installed_engine_generation
from skulk.shared import profile_readers
from skulk.shared.models.engine_memory_settings import engine_package_memory_settings
from skulk.shared.models.model_cards import registry_model_cards
from skulk.shared.models.registry import RegistryCatalog
from skulk.shared.topology import Topology
from skulk.shared.types.commands import CreateInstance
from skulk.shared.types.common import NodeId, SessionId
from skulk.shared.types.engine_packages import NodeEngineLoadResult
from skulk.shared.types.engine_pins import EnginePackagePin
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import MemoryUsage, NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.telemetry import NodeTelemetry, TelemetryView
from skulk.utils.info_gatherer.info_gatherer import StaticNodeInformation
from skulk.worker.runner.engine_package import request


def register_test_reader(
    monkeypatch: pytest.MonkeyPatch,
    node: NodeId,
    resources: NodeResources,
    observed: int,
    *,
    view: TelemetryView | None = None,
    installation: UUID | None = None,
    epoch: SessionId | None = None,
) -> TelemetryView:
    """Exercise the same election, identity and receipt path as a real node."""
    version = "2.6.1"
    monkeypatch.setenv("SKULK_ENGINE_PROFILE_VERSION", version)
    monkeypatch.setattr(profile_readers, "get_skulk_version", lambda: version)
    view = view or TelemetryView()
    roster = view.profile_readers
    session = (
        epoch or roster.session or SessionId(master_node_id=node, election_clock=1)
    )
    roster.elect(session)
    sender = profile_readers.ReaderRoster()
    sender.elect(session)
    sender.installation = installation or uuid4()
    if node == session.master_node_id:
        roster.installation = sender.installation
        roster.boot = sender.boot
    timestamp = datetime.fromtimestamp(observed, timezone.utc)
    for info in (
        StaticNodeInformation(
            node_install_id=sender.installation,
            model="test",
            chip="test",
            os_version="test",
            os_build_version="test",
            skulk_version=version,
            skulk_commit="test",
        ),
        MemoryUsage.from_bytes(
            ram_total=1 << 36, ram_available=1 << 35, swap_total=0, swap_available=0
        ),
        sender.advertise(node, resources),
    ):
        view.apply(NodeTelemetry(node_id=node, info=info), received_at=timestamp)
    return view


def _target(root: Path, width: int | None = 2048) -> RegistryCatalog:
    files: list[JsonValue] = []
    for name, data in (
        (
            "config.json",
            b'{"model_type":"wrapper","text_config":{"model_type":"text"}}',
        ),
        ("model.safetensors.index.json", b"{}"),
        ("mtp.safetensors", b"pinned companion"),
    ):
        (root / name).write_bytes(data)
        files.append(
            {
                "path": name,
                "object_id": "sha256:" + hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
        )
    selection = ArtifactSelection.model_validate_json(
        canonical_json(
            {
                "repository": "example/demo",
                "revision": "a" * 40,
                "root": None,
                "selected_file": None,
                "index_file": "model.safetensors.index.json",
                "files": files,
            }
        )
    )
    binding = ArtifactBinding.from_selection(selection, card_id=_ID, bundle_id=None)
    return RegistryCatalog.model_validate_json(
        canonical_json(
            {
                "schema_version": 2,
                "snapshot_id": "local",
                "generated_at": "2026-12-01T00:00:00Z",
                "published_by": "test",
                "note": "Test fixture",
                "card_metadata": {
                    _ID: {
                        "provenance": "community",
                        "artifact_selection": selection.model_dump(mode="json"),
                        "artifact_facts": {
                            "schema_version": 1,
                            "extractor_version": 1,
                            "binding": binding.model_dump(mode="json"),
                            "complete_components": ["config"],
                            "facts": {
                                **({"hidden_size": width} if width is not None else {}),
                                "architecture": "text",
                                "model_type": "wrapper",
                                "config": "present",
                            },
                        },
                    }
                },
                "cards": [
                    {
                        "schema_version": 1,
                        "card_id": _ID,
                        "alias": "community/unseen",
                        "model_ref": "community/unseen",
                        "artifact": {
                            "repository": "example/demo",
                            "revision": "a" * 40,
                            "format": "mlx",
                            "quantization": "bf16",
                        },
                        "card": {
                            "source_revision": "a" * 40,
                            "storage_size": {"in_bytes": 1024**3},
                            "n_layers": 2,
                            "hidden_size": 2048,
                            "supports_tensor": False,
                            "tasks": ["TextGeneration"],
                            "family": "legacy",
                            "quantization": "bf16",
                            "placement": {"compatible_backends": ["llama_cpp"]},
                        },
                    }
                ],
            }
        )
    )


def test_production_profile_dispatch(
    store: _Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Revalidate the complete placement and selection before the worker can load."""
    directory = tmp_path / "model"
    directory.mkdir()
    catalog = _target(directory)
    monkeypatch.setattr(profile_authority, "current_engine_catalog", lambda: catalog)
    monkeypatch.setattr(inventory, "get_skulk_version", lambda: _HOST.skulk_version)
    monkeypatch.setattr(on_demand, "get_skulk_version", lambda: _HOST.skulk_version)
    monkeypatch.setattr(on_demand, "current_platform", lambda: _HOST.platform)
    monkeypatch.setattr(on_demand, "retained_engine_trust_or_none", lambda: store.trust)
    monkeypatch.setattr(
        facts, "known_node_facts", lambda: make_facts(platform="linux", gpus=(STRIX,))
    )

    def loader_root(*args: object) -> Path:
        return directory

    monkeypatch.setattr(request, "build_model_path", loader_root)
    (card,) = registry_model_cards(catalog)
    _, evidence = authorized_selection(card)
    assert evidence.reason_code is None
    build = store.build(1, _descriptor())
    planner = store.planner(build)
    build.stage(store.root)
    build.activate(store.root)
    package = installed_engine_generation(
        _ENGINE, "rocm", build.digest, root=store.root
    )
    report = inventory.node_engine_package_report(root=store.root)
    assert package.descriptor
    assert (
        evaluate_card_descriptor_compatibility(card, package.descriptor).result
        == "compatible"
    )
    topology = Topology()
    topology.add_node(_NODE)
    topology.add_node(_ADMIN)
    ready = frozenset({PROFILE_READER})
    worker = NodeResources(
        backends=frozenset({_TAG}),
        engine_packages=report.packages,
        engine_builds=report.builds,
        hardware_classes=ready,
        engine_memory_settings={_TAG: engine_package_memory_settings(1024**2)},
    )
    now = int(time.time())
    view = register_test_reader(monkeypatch, _NODE, worker, now)
    resources = view.node_resources
    worker = resources[_NODE]
    memory = {_NODE: planner.memory}
    device = {_NODE: Memory.from_gb(64)}

    def place():
        (instance,) = place_instance(
            place_instance_command(card),
            topology,
            {},
            memory,
            {_NODE: planner.network},
            node_resources=resources,
            node_vram=device,
        ).values()
        return instance

    with pytest.raises(PlacementError):
        place()
    resources[_ADMIN] = NodeResources(
        backends=frozenset(), participation="management", hardware_classes=ready
    )
    register_test_reader(monkeypatch, _ADMIN, resources[_ADMIN], now - 40, view=view)
    resources[_ADMIN] = resources[_ADMIN].observed_at(now - 60)
    with pytest.raises(PlacementError):
        place()
    resources[_ADMIN] = resources[_ADMIN].observed_at(now - 40)
    assert profile_authority.reader_deadline(topology, resources, now) == now + 20
    catalog = _target(directory, width=None)
    assert (
        evaluate_card_descriptor_compatibility(card, package.descriptor).reason_code
        == "profile_facts_missing"
    )
    assert (
        next(iter(place().shard_assignments.runner_to_shard.values())).engine_profile
        is not None
    )
    metadata = catalog.card_metadata[_ID].model_copy(
        update={"artifact_selection": None}
    )
    catalog = catalog.model_copy(update={"card_metadata": {_ID: metadata}})
    assert (
        evaluate_card_descriptor_compatibility(card, package.descriptor).reason_code
        == "profile_selection_unavailable"
    )
    from skulk.engines.compatibility_profiles import parse_profiled_descriptor

    other_format = parse_profiled_descriptor(
        canonical_json(_descriptor(artifact_formats=["gguf"]))
    )
    ruled_out = evaluate_card_descriptor_compatibility(card, other_format)
    assert (
        ruled_out.result == "incompatible"
        and ruled_out.reason_code == "artifact_format_unsupported"
    )
    forged = card.model_copy(update={"registry_artifact_format": "gguf"})
    assert (
        evaluate_card_descriptor_compatibility(forged, package.descriptor).reason_code
        == "profile_selection_unavailable"
    )
    with pytest.raises(PlacementError):
        place()
    resources[_NODE] = worker.model_copy(
        update={"backends": worker.backends | {"llama_cpp"}}
    )
    (fallback,) = place().shard_assignments.runner_to_shard.values()
    assert fallback.resolved_backend == "llama_cpp" and fallback.engine_profile is None
    resources[_NODE] = worker
    catalog = _target(directory)
    instance = place()
    (shard,) = instance.shard_assignments.runner_to_shard.values()
    assert shard.engine_profile and shard.engine_options == {"slots": 2}
    assert _MARKER not in (shard.engine_chat_features or ())
    add_instance_to_placements(
        CreateInstance(instance=instance),
        topology,
        {},
        memory,
        node_resources=resources,
        node_vram=device,
    )
    # A legacy refusal without a verified scope cannot remove a profiled route.
    legacy = NodeEngineLoadResult(
        build=build.digest,
        model_id=str(card.model_id),
        outcome="refused",
        code="unsupported_model",
        at_unix_ms=1,
    )

    def refuse(result: NodeEngineLoadResult) -> None:
        resources[_NODE] = worker.model_copy(
            update={
                "engine_packages": (
                    report.packages[0].model_copy(
                        update={"unsupported_models": (result,)}
                    ),
                ),
            }
        )

    refuse(legacy)
    place()
    exact = legacy.model_copy(
        update={"artifact_identity": "profile:" + shard.engine_profile.digest}
    )
    refuse(exact)
    with pytest.raises(PlacementError):
        place()
    with pytest.raises(PlacementError, match="exact load"):
        add_instance_to_placements(
            CreateInstance(instance=instance),
            topology,
            {},
            memory,
            node_resources=resources,
            node_vram=device,
        )
    refuse(exact.model_copy(update={"code": "out_of_memory"}))
    place()
    resources[_NODE] = worker
    state = State(topology=topology)

    def check() -> None:
        check_worker_profile(
            instance,
            _NODE,
            package,
            active=build.digest,
            state=state,
            telemetry=view,
            activating=True,
        )

    check()
    with pytest.raises(ValueError, match="inputs_changed"):
        check_worker_profile(
            instance,
            _NODE,
            package,
            active="f" * 64,
            state=state,
            telemetry=view,
            activating=True,
        )
    with monkeypatch.context() as scoped:
        from skulk.engines import offer_store

        def unavailable(
            *_args: object, **_kwargs: object
        ) -> dict[str, offer_store.VerifiedOffer]:
            return {}

        scoped.setattr(offer_store, "verified_engine_package_offers", unavailable)
        with pytest.raises(ValueError, match="worker_offer_changed"):
            check_worker_profile(
                instance,
                _NODE,
                package,
                active=None,
                state=state,
                telemetry=view,
                activating=True,
            )
    (directory / "mtp.safetensors").write_bytes(b"forged companion")
    with pytest.raises(ValueError, match="file_changed"):
        check()
    catalog = _target(directory, width=2560)
    with pytest.raises(ValueError, match="contradiction"):
        check()
    with pytest.raises(PlacementError):
        place()
    catalog = _target(directory)
    policy = EnginePackagePin(
        node_id=_NODE, engine_id=_ENGINE, lane="rocm", revision=2, pinned_build=None
    )
    state = State(topology=topology, engine_package_pins={_NODE: {policy.slot: policy}})
    with pytest.raises(ValueError, match="inputs_changed"):
        check()
    state = State(topology=topology)
    del view.node_resources[_ADMIN]
    with pytest.raises(ValueError, match="inputs_changed"):
        check()


@pytest.mark.parametrize(
    "case",
    [
        "active",
        "revoked_winner",
        "first_launch",
        "failed_load",
        "replaced",
        "revoked_retained",
        "missing_held",
        "missing_ack",
        "new_pin",
        "changed_catalog",
        "retired",
        "changed_conditions",
        "different_pointer",
    ],
)
async def test_worker_recreates_only_a_successfully_loaded_profile(
    store: _Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Exercise the worker's initial dispatch, local ready proof and retry after an update."""
    from unittest.mock import AsyncMock

    import skulk.worker.main as worker_main
    from skulk.engines.load_results import EngineLoadResults
    from skulk.provisioning.engine_install import active_engine_generation
    from skulk.shared.types.tasks import LoadModel
    from skulk.shared.types.worker.runners import (
        RunnerFailed,
        RunnerLoading,
        RunnerReady,
    )
    from skulk.worker.plan import _create_runner
    from skulk.worker.runner.runner_supervisor import RunnerSupervisor
    from skulk.worker.tests.unittests.test_engine_package_operations import _worker

    directory = tmp_path / "model"
    directory.mkdir()
    catalog = _target(directory)
    (card,) = registry_model_cards(catalog)
    trust = store.trust
    monkeypatch.setattr(profile_authority, "current_engine_catalog", lambda: catalog)
    monkeypatch.setattr(inventory, "get_skulk_version", lambda: _HOST.skulk_version)
    monkeypatch.setattr(on_demand, "get_skulk_version", lambda: _HOST.skulk_version)
    monkeypatch.setattr(on_demand, "current_platform", lambda: _HOST.platform)
    monkeypatch.setattr(on_demand, "retained_engine_trust_or_none", lambda: trust)
    monkeypatch.setattr(
        facts, "known_node_facts", lambda: make_facts(platform="linux", gpus=(STRIX,))
    )

    def path(*_args: object) -> Path:
        return directory

    monkeypatch.setattr(request, "build_model_path", path)
    monkeypatch.setattr(worker_main, "build_model_path", path)
    monkeypatch.setattr(
        worker_main, "_require_installed_artifact_for_load", AsyncMock()
    )
    old = store.build(1, _descriptor())
    new = store.build(2, _descriptor(option_defaults={"slots": 7}))
    planner = store.planner(old, new)
    old.stage(store.root)
    old.activate(store.root)
    topology = Topology()
    topology.add_node(_NODE)
    report = inventory.node_engine_package_report(root=store.root)
    initial = NodeResources(
        backends=frozenset({_TAG}),
        engine_packages=report.packages,
        engine_builds=report.builds,
        engine_memory_settings={_TAG: engine_package_memory_settings(1024**2)},
    )
    view = register_test_reader(monkeypatch, _NODE, initial, int(time.time()))
    (instance,) = place_instance(
        place_instance_command(card),
        topology,
        {},
        {_NODE: planner.memory},
        {_NODE: planner.network},
        node_resources=view.node_resources,
        node_vram={_NODE: Memory.from_gb(64)},
    ).values()
    worker, _ = _worker(tmp_path)
    worker.node_id = _NODE
    worker._engine_packages_root = store.root
    worker._telemetry_view = view
    worker._engine_load_results = EngineLoadResults()
    key = instance.instance_id
    worker.state = State(topology=topology, instances={key: instance})
    monkeypatch.setattr(
        worker, "_engine_package_stated_need", AsyncMock(return_value=None)
    )

    def fit(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(worker, "_local_shard_fit_error", fit)
    start = AsyncMock()
    monkeypatch.setattr(RunnerSupervisor, "start_task", start)

    def create() -> RunnerSupervisor:
        task = _create_runner(_NODE, worker.runners, worker.state.instances)
        assert task
        runner = object.__new__(RunnerSupervisor)
        runner.bound_instance = task.bound_instance
        runner.shard_metadata = task.bound_instance.bound_shard
        runner.status = RunnerLoading()
        assert runner.shard_metadata.resolved_engine_build == old.digest
        worker.runners[task.bound_instance.bound_runner_id] = runner
        return runner

    if case != "first_launch":
        first = create()
        await worker._start_runner_task(LoadModel(instance_id=key))
        start.assert_awaited_once()
        first._note_load_end(
            RunnerFailed(error_message="refused")
            if case == "failed_load"
            else RunnerReady()
        )
        worker._note_engine_package_loads()
        worker.runners.clear()
        start.reset_mock()

    new.stage(store.root)
    new.activate(store.root)
    if case in ("revoked_winner", "revoked_retained"):
        revoked = old if case == "revoked_retained" else new
        trust = trust.model_copy(update={"revoked_artifacts": (revoked.digest,)})
    report = inventory.node_engine_package_report(root=store.root)
    (package,) = report.packages
    if case == "missing_held":
        package = package.model_copy(update={"installed_builds": (new.digest,)})
    elif case == "missing_ack":
        package = package.model_copy(update={"pin_revision": 1})
    elif case == "new_pin":
        pin = EnginePackagePin(
            node_id=_NODE,
            engine_id=_ENGINE,
            lane="rocm",
            revision=1,
            pinned_build=new.digest,
        )
        worker.state = worker.state.model_copy(
            update={"engine_package_pins": {_NODE: {pin.slot: pin}}}
        )
    elif case == "changed_catalog":
        catalog = _target(directory, width=2560)
    elif case == "replaced":
        worker.state = worker.state.model_copy(
            update={"instances": {key: instance.model_copy()}}
        )
    row = initial.model_copy(
        update={"engine_packages": (package,), "engine_builds": report.builds}
    )
    if case == "changed_conditions":
        row = row.model_copy(update={"hardware_classes": frozenset({"different"})})
    if case == "different_pointer":
        row = initial
    view.apply(
        NodeTelemetry(node_id=_NODE, info=view.profile_readers.advertise(_NODE, row))
    )
    if case == "retired":
        view.prune(_NODE)
    if case in ("active", "revoked_winner"):
        retained = installed_engine_generation(
            _ENGINE, "rocm", old.digest, root=store.root
        )
        with pytest.raises(ValueError, match="inputs_changed"):
            check_worker_profile(
                instance,
                _NODE,
                retained,
                active=new.digest,
                state=worker.state,
                telemetry=view,
                activating=True,
                previous_load=instance,
            )
    retry = create()
    await worker._start_runner_task(LoadModel(instance_id=key))
    assert active_engine_generation(_ENGINE, "rocm", root=store.root) == new.digest
    if case in ("active", "revoked_winner"):
        start.assert_awaited_once()
    else:
        start.assert_not_awaited()
        assert isinstance(retry.status, RunnerFailed)


def test_profile_runtime_evidence(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require positive device evidence for declared runtime constraints."""
    from skulk.engines.compatibility_profiles import (
        parse_profiled_descriptor,
        profile_runtime_ready,
    )
    from skulk.facts.testing import AMD_STRIX, APPLE_GPU, NVIDIA_A40

    def descriptor(**requirements: JsonValue):
        return parse_profiled_descriptor(
            canonical_json(_descriptor(runtime_requirements=dict(requirements)))
        )

    amd = make_facts(platform="linux", gpus=(AMD_STRIX,))
    mac = make_facts(platform="darwin", gpus=(APPLE_GPU,))
    cuda = make_facts(platform="linux", gpus=(NVIDIA_A40,))
    assert profile_runtime_ready(None, "rocm", amd)
    assert profile_runtime_ready(descriptor(), "rocm", amd)
    assert profile_runtime_ready(descriptor(requires_unified_memory=True), "metal", mac)
    assert not profile_runtime_ready(
        descriptor(requires_unified_memory=True), "rocm", amd
    )
    assert not profile_runtime_ready(descriptor(min_driver_version="1.0"), "cuda", cuda)
    assert not profile_runtime_ready(descriptor(instruction_sets=["avx2"]), "rocm", amd)
    floor = descriptor(min_device_memory_bytes=16 * 2**30)
    assert profile_runtime_ready(floor, "cuda", cuda)
    assert not profile_runtime_ready(floor, "rocm", amd)
    assert not profile_runtime_ready(floor, "metal", mac)
    assert not profile_runtime_ready(floor, "rocm", cuda)
    monkeypatch.setattr(inventory, "get_skulk_version", lambda: _HOST.skulk_version)
    build = store.build(
        1, _descriptor(runtime_requirements={"min_device_memory_bytes": 16 * 2**30})
    )
    build.stage(store.root)
    build.activate(store.root)
    report = inventory.node_engine_package_report(root=store.root, facts=amd)
    assert not report.builds
    assert report.packages[0].problem == "runtime_requirements_unproven"


@pytest.mark.parametrize(
    ("outcome", "required", "loads"),
    [
        ("compatible", True, True),
        ("unknown", True, True),
        ("incompatible", True, False),
        ("unsupported_model", True, False),
        ("busy", True, False),
        ("exit", True, False),
        ("timeout", True, False),
        ("timeout", False, True),
    ],
)
def test_profile_inspection_before_load(
    store: _Store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    required: bool,
    loads: bool,
) -> None:
    """Run a real disposable adapter. Never issue load after an incomplete required check."""
    from skulk.engines.tests.package_fixtures import ECHO_ADAPTER
    from skulk.shared.backends import engine_load_refusal_code
    from skulk.shared.types.events import Event
    from skulk.shared.types.tasks import LoadModel, Task, TaskId
    from skulk.shared.types.worker.instances import BoundInstance
    from skulk.utils.channels import mp_channel
    from skulk.worker.runner.engine_package.runner import Runner

    model = tmp_path / "model"
    model.mkdir()
    catalog = _target(model, width=2048 if required else None)
    monkeypatch.setattr(profile_authority, "current_engine_catalog", lambda: catalog)
    monkeypatch.setattr(inventory, "get_skulk_version", lambda: _HOST.skulk_version)
    monkeypatch.setattr(on_demand, "retained_engine_trust_or_none", lambda: store.trust)

    def model_path(*_args: object) -> Path:
        return model

    monkeypatch.setattr(request, "build_model_path", model_path)
    record = tmp_path / "operations"
    # The host, not the adapter, provides the private receipt. The adapter
    # records inspect and load outside the state directory so a restart is visible.
    adapter = ECHO_ADAPTER.replace(
        b'    elif kind == "stop":',
        rb"""
    elif kind in ("inspect", "load"):
        with open(os.path.join(os.environ["SKULK_ENGINE_STATE"],"selection-v1.json")) as f:
            assert json.load(f)["model"] == request["model"]
        with open(RECORD, "a") as f:
            print(kind, file=f)
        if kind == "load":
            send({**base, "endpoint_port": 12345, "applied": request["settings"]})
        elif OUTCOME == "timeout":
            import time
            time.sleep(10)
        elif OUTCOME == "exit":
            sys.exit(1)
        elif OUTCOME in ("unsupported_model", "busy"):
            send({**base, "type": "error", "code": OUTCOME, "message": "fixture"})
        else:
            send({**base, "result": OUTCOME})
    elif kind == "unload":
        send({**base, "released": True})
    elif kind == "stop":""",
    )
    adapter = f"RECORD={str(record)!r}\nOUTCOME={outcome!r}\n".encode() + adapter
    profile: dict[str, JsonValue] = {
        "schema_version": 1,
        "profiles": [
            {
                "all": [
                    {"field": "model_type", "op": "eq", "value": "wrapper"},
                    {"field": "hidden_size", "op": "eq", "value": 2048},
                ]
            }
        ],
    }
    if required:
        profile["requires_inspection"] = True
    descriptor = _descriptor(
        inspect={"supported": True, "timeout_seconds": 1},
        operations={
            "chat": {
                "interface_version": 2,
                "features": ["text"],
                "required_features": [_MARKER],
                "extensions": {_MARKER: profile},
            }
        },
    )
    build = store.build(1, descriptor, adapter=adapter)
    plan = store.planner(build)
    build.stage(store.root)
    build.activate(store.root)
    installed = installed_engine_generation(
        _ENGINE, "rocm", build.digest, root=store.root
    )
    assert installed.descriptor is not None
    (card,) = registry_model_cards(catalog)
    verdict = evaluate_card_descriptor_compatibility(card, installed.descriptor)
    assert verdict.reason_code == (
        "profile_inspection_required" if required else "profile_facts_missing"
    )
    report = inventory.node_engine_package_report(root=store.root)
    topology = Topology()
    topology.add_node(_NODE)
    resources = NodeResources(
        backends=frozenset({_TAG}),
        engine_packages=report.packages,
        engine_builds=report.builds,
        hardware_classes=frozenset({PROFILE_READER}),
        engine_memory_settings={_TAG: engine_package_memory_settings(1024**2)},
    )
    resources = register_test_reader(
        monkeypatch, _NODE, resources, int(time.time())
    ).node_resources[_NODE]
    (instance,) = place_instance(
        place_instance_command(card),
        topology,
        {},
        {_NODE: plan.memory},
        {_NODE: plan.network},
        node_resources={_NODE: resources},
        node_vram={_NODE: Memory.from_gb(64)},
    ).values()
    bound = BoundInstance(
        instance=instance,
        bound_runner_id=instance.shard_assignments.node_to_runner[_NODE],
        bound_node_id=_NODE,
    )
    event_sender, event_receiver = mp_channel[Event]()
    task_sender, task_receiver = mp_channel[Task]()
    cancel_sender, cancel_receiver = mp_channel[TaskId]()
    events: list[Event] = []
    monkeypatch.setattr(event_sender, "send", events.append)
    runner = Runner(
        bound,
        event_sender,
        task_receiver,
        cancel_receiver,
        installed,
        context_token_limit=instance.context_token_limit,
        state_root=tmp_path / "state",
    )
    try:
        task = LoadModel(instance_id=instance.instance_id)
        if loads:
            runner.handle_task(task)
        else:
            with pytest.raises(RuntimeError) as exc:
                runner.handle_task(task)
            if outcome in ("incompatible", "unsupported_model"):
                assert engine_load_refusal_code(str(exc.value)) == "unsupported_model"
            else:
                assert "Required package inspection did not complete" in str(exc.value)
                assert engine_load_refusal_code(str(exc.value)) is None
        assert record.read_text().splitlines() == (
            ["inspect", "load"] if loads else ["inspect"]
        )
    finally:
        runner._teardown_server()
        for channel in (
            event_sender,
            event_receiver,
            task_sender,
            task_receiver,
            cancel_sender,
            cancel_receiver,
        ):
            channel.close()


@pytest.mark.parametrize("active", [False, True])
def test_export_needs_exact_worker_ack_for_profile(
    monkeypatch: pytest.MonkeyPatch, store: _Store, tmp_path: Path, active: bool
) -> None:
    """Withhold readiness until the worker acknowledges the effective pin or clear."""
    import json

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from skulk.engines import worker_observation as exporter
    from skulk.engines.offer_store import VerifiedOffer
    from skulk.engines.verified_offers import prove_offer
    from skulk.extensions.capability_store import StoreTrustClient
    from skulk.provisioning.engine_index import verify_engine_index
    from skulk.provisioning.tests.engine_package_fixtures import NOW
    from skulk.shared.types.engine_packages import NodeEnginePackage
    from skulk.shared.types.engine_pins import EnginePackagePin

    build = store.build(1, _descriptor())
    build.stage(store.root)
    if active:
        build.activate(store.root)
    index = verify_engine_index(store.index(build), store.trust, now=NOW)
    (entry,) = index.claims.entries
    _, descriptor = prove_offer(entry, build.docs, store.trust, NOW)
    assert descriptor

    def offered(*_args: object, **_kwargs: object) -> dict[str, VerifiedOffer]:
        return {_TAG: VerifiedOffer(entry, descriptor)}

    monkeypatch.setattr(exporter, "verified_engine_package_offers", offered)
    from typing import cast

    from skulk.extensions.runtime_artifacts import RuntimeTrust
    from skulk.provisioning.engine_packages import EngineHost

    def host(_facts: object) -> EngineHost:
        return _HOST

    def retained(*_args: object, **_kwargs: object) -> RuntimeTrust:
        return store.trust

    monkeypatch.setattr(exporter, "engine_host_of", host)
    monkeypatch.setattr(exporter, "on_demand_gates_pass", lambda: True)
    monkeypatch.setattr(inventory, "get_skulk_version", lambda: _HOST.skulk_version)
    monkeypatch.setattr(
        exporter,
        "known_node_facts",
        lambda: make_facts(platform="linux", gpus=(STRIX,)),
    )
    monkeypatch.setattr(StoreTrustClient, "last_known_good", retained)
    scope = exporter.ObservationScope(
        observer="test", worker="worker", engine_id=_ENGINE, lane="rocm"
    )
    key = Ed25519PrivateKey.generate()
    topology = Topology()
    topology.add_node(_NODE)
    pkg = NodeEnginePackage(
        engine_id=_ENGINE,
        lane="rocm",
        backend_tag=_TAG,
        status="active" if active else "offered",
        build=build.digest,
    )
    raw = NodeResources(
        backends=frozenset({_TAG}),
        engine_packages=(pkg,),
        engine_builds={_TAG: build.digest} if active else {},
        installable_engine_builds={} if active else {_TAG: build.digest},
        on_demand_backends=frozenset() if active else frozenset({_TAG}),
    )
    view = register_test_reader(monkeypatch, _NODE, raw, int(time.time()))
    pins: dict[NodeId, dict[str, EnginePackagePin]] = {}

    def observe() -> bool:
        path = exporter.export_worker_observation(
            tmp_path / "private",
            scope,
            key=key,
            node_id=_NODE,
            pins=lambda: pins,
            root=store.root,
            reader_state=lambda: (topology, view),
        )
        data = cast(dict[str, JsonValue], json.loads(path.read_bytes())["signed"])
        if not active and data["pinned_digest"]:
            # A direct pin can select a verified staged copy. Only unpinned
            # first use requires a separately verified stable offer here.
            assert data["installed"] == [build.digest] and data["offer_digest"] is None
        else:
            assert data["active_digest" if active else "offer_digest"] == build.digest
        return data["readers_ready"] is True

    assert observe()
    previous = NodeId("old")
    prior = EnginePackagePin(
        node_id=previous,
        engine_id=_ENGINE,
        lane="rocm",
        revision=3,
        pinned_build=build.digest,
    )
    pins[previous] = {prior.slot: prior}
    assert not observe()
    for revision, digest in ((4, None), (5, build.digest), (6, build.digest)):
        pin = prior.model_copy(
            update={"node_id": _NODE, "revision": revision, "pinned_build": digest}
        )
        pins[_NODE] = {pin.slot: pin}
        assert not observe()
        acknowledged = pkg.model_copy(
            update={"pin_revision": revision, "pinned_build": digest}
        )
        fresh = raw.model_copy(update={"engine_packages": (acknowledged,)})
        view.apply(
            NodeTelemetry(
                node_id=_NODE, info=view.profile_readers.advertise(_NODE, fresh)
            )
        )
        assert observe()
    view.prune(_NODE)
    assert not observe()
    pins.clear()
    with pytest.raises(ValueError, match="regression"):
        observe()
    assert not (tmp_path / "private/observation.json").exists()
