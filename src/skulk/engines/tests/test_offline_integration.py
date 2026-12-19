# pyright: reportPrivateUsage=false
"""Compare isolated compatibility decisions with existing host entry points.

Only the reader version, retained index and model directory are simulated.
Inventory, placement, stamped build lookup and request construction use Skulk.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import JsonValue

from skulk.engines import inventory, on_demand
from skulk.engines.artifact_facts import ArtifactBinding, ArtifactSelection
from skulk.engines.compatibility import node_descriptors_by_build
from skulk.engines.compatibility_profiles import negotiate_profiled_operation
from skulk.engines.descriptor import negotiate_operation
from skulk.engines.estimate import bind_descriptor_load_settings
from skulk.engines.offline_placement import (
    OfflineRefusal,
    ReplanRequiredError,
    RuntimeFacts,
)
from skulk.engines.tests.package_fixtures import install_test_package
from skulk.engines.tests.test_offline_placement import (
    _ENGINE,
    _HOST,
    _ID,
    _MARKER,
    _NODE,
    _SELECTION,
    _TAG,
    _catalog,
    _descriptor,
    _pinned,
    _Store,
)
from skulk.engines.tests.test_offline_placement import (
    offline_store as offline_store,
)
from skulk.engines.tests.test_on_demand import STRIX
from skulk.engines.verified_offers import PackageUnavailableError
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.facts.testing import make_facts
from skulk.master.placement import PlacementError
from skulk.master.tests.test_placement import place_instance_command
from skulk.provisioning.engine_index import verify_engine_index
from skulk.provisioning.engine_install import rollback_engine
from skulk.provisioning.tests.engine_package_fixtures import NOW
from skulk.shared.backends import ENGINE_PACKAGES_DISABLE_ENV
from skulk.shared.models.engine_memory_settings import engine_package_memory_settings
from skulk.shared.types.engine_packages import NodeEngineLoadResult, NodeEnginePackage
from skulk.shared.types.profiling import NodeResources
from skulk.worker.runner.bootstrap import installed_engine_package
from skulk.worker.runner.engine_package import request


def _fixed(value: object):
    def read(*_: object) -> object:
        return value

    return read


def _reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inventory, "get_skulk_version", lambda: _HOST.skulk_version)
    monkeypatch.setattr(on_demand, "get_skulk_version", lambda: _HOST.skulk_version)


def test_discovery_update_and_complete_pin(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An update recommendation is independent of the active and pinned slots."""
    _reader(monkeypatch)
    old = store.build(1, _descriptor())
    new = store.build(2, _descriptor(option_defaults={"slots": 6}))
    planner = store.planner(old, new)
    index = verify_engine_index(store.index(old, new), store.trust, now=NOW)
    monkeypatch.setattr(on_demand, "_kept_index", _fixed(index))
    monkeypatch.setattr(on_demand, "retained_engine_trust_or_none", _fixed(store.trust))
    facts = make_facts(platform="linux", gpus=(STRIX,))
    offered = on_demand.engine_package_offers(
        facts,
        channels=frozenset({"stable"}),
        platform_name=_HOST.platform,
        now=NOW,
        root=store.root,
    )
    assert (
        offered[_TAG].manifest_digest == planner.worker.resolve().digest == new.digest
    )
    (report,) = on_demand.offered_engine_package_reports(offered)
    assert report.status == "offered" and report.overhead_bytes == 2 * 1024**2
    # Index-only telemetry does not establish whether that offer has a descriptor.
    assert report.descriptor is None
    assert planner.worker.resolve().descriptor is not None
    pinned_offers = on_demand.engine_package_offers(
        facts,
        channels=frozenset({"stable"}),
        platform_name=_HOST.platform,
        now=NOW,
        root=store.root,
        pinned_builds={(_ENGINE, "rocm"): old.digest},
    )
    assert pinned_offers[_TAG].manifest_digest == old.digest

    old.stage(store.root)
    old.activate(store.root)
    new.stage(store.root)
    held = inventory.node_engine_package_report(root=store.root)
    assert held.builds == {_TAG: old.digest}
    facts = facts.model_copy(update={"engine_package_builds": held.builds})
    assert not on_demand.engine_package_offers(
        facts,
        channels=frozenset({"stable"}),
        platform_name=_HOST.platform,
        now=NOW,
        root=store.root,
    )
    recommendations = on_demand.recommended_engine_packages(
        facts, channels=frozenset({"stable"}), platform_name=_HOST.platform, now=NOW
    )
    (row,) = on_demand.with_available_engine_updates(held.packages, {}, recommendations)
    assert row.update_available and row.available_build == new.digest
    assert planner.place().shard.resolved_engine_build == old.digest
    assert set(row.installed_builds) == {old.digest, new.digest}

    pinned = _pinned(planner, new.digest, 1)
    pin = pinned.worker.pin
    assert pin
    active = NodeResources(
        backends=frozenset({_TAG}),
        engine_packages=(row,),
        engine_builds=held.builds,
        engine_memory_settings={_TAG: engine_package_memory_settings(1024**2)},
    )
    legacy = on_demand.constrain_resources_to_pins(
        active, {pin.slot: pin}, root=store.root
    )
    assert legacy.engine_builds[_TAG] == new.digest
    assert legacy.engine_memory_settings[_TAG].package_overhead_bytes == 2 * 1024**2
    assert set(node_descriptors_by_build(legacy)) == {new.digest}
    assert legacy.engine_packages[0].pin_revision == 1
    assert on_demand.constrain_resources_to_pins(legacy, {pin.slot: pin}) == legacy
    cleared = pin.model_copy(update={"revision": 2, "pinned_build": None})
    assert (
        _TAG
        not in on_demand.constrain_resources_to_pins(
            legacy, {pin.slot: cleared}
        ).backends
    )
    recovered = on_demand.constrain_resources_to_pins(
        active, {pin.slot: cleared}, root=store.root
    )
    assert recovered.engine_builds[_TAG] == old.digest
    assert recovered.engine_packages[0].pin_revision == 2
    # Never borrow the old descriptor or trust the new digest on its own.
    plan = replace(pinned, resources=legacy).place()
    assert plan.shard.resolved_engine_build == new.digest
    assert plan.shard.engine_options == {"slots": 6}
    assert pinned.revalidate(plan) == "activate"


def test_worker_reopens_exact_running_generation(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New admission changes with the pointer. A running stamp remains exact."""
    _reader(monkeypatch)
    old = store.build(1, _descriptor())
    new = store.build(2, _descriptor(option_defaults={"slots": 9}))
    old.stage(store.root)
    old.activate(store.root)
    planner = store.planner(old, new)
    running = planner.place()
    new.stage(store.root)
    new.activate(store.root)
    active = planner.place()
    assert active.shard.engine_options != running.shard.engine_options
    with pytest.raises(ReplanRequiredError):
        planner.revalidate(running)
    for expected in (new.digest, old.digest):
        report = inventory.node_engine_package_report(root=store.root)
        assert report.builds[_TAG] == expected
        for plan in (running, active):
            shard = plan.shard
            held = installed_engine_package(
                shard.resolved_backend,
                shard.resolved_engine_build,
                packages_root=store.root,
            )
            assert held and held.digest == shard.resolved_engine_build
            assert (
                held.descriptor
                and held.descriptor.option_defaults == shard.engine_options
            )
        if expected == new.digest:
            rollback_engine(_ENGINE, "rocm", root=store.root)
    assert planner.revalidate(running) == "load"
    with pytest.raises(ReplanRequiredError):
        planner.revalidate(active)


def test_worker_load_settings_consume_only_host_marker(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the compatibility marker out of the serving dialect and preserve chat features."""
    _reader(monkeypatch)
    descriptor = _descriptor()
    operations = descriptor["operations"]
    assert isinstance(operations, dict)
    chat = operations["chat"]
    assert isinstance(chat, dict)
    chat.update(
        {"features": ["text", "tools", "multi_stream"], "max_parallel_streams": 4}
    )
    build = store.build(1, descriptor)
    build.stage(store.root)
    build.activate(store.root)
    planner = store.planner(build)
    monkeypatch.setenv(request.MAX_PARALLEL_STREAMS_ENV, "3")
    plan = planner.place(explicit=True)
    decision = plan.preview.decision
    assert decision and decision.parallel_streams == 3
    assert planner.revalidate(plan) == "load"
    held = installed_engine_package(_TAG, decision.build, packages_root=store.root)
    assert held and held.descriptor
    assert not negotiate_operation(held.descriptor, "chat").supported
    consumed = negotiate_profiled_operation(held.descriptor, "chat")
    serving = consumed.serving_descriptor
    assert serving and consumed.profile
    assert _MARKER not in (plan.shard.engine_chat_features or ())
    monkeypatch.setattr(request, "build_model_path", _fixed(store.root.parent))
    identity, settings = request.package_load_request(
        plan.shard,
        plan.instance.context_token_limit,
        held.claims.drafting,
        descriptor=serving,
    )
    assert identity.source_revision == plan.shard.model_card.source_revision
    assert settings.parallel_streams == decision.parallel_streams
    assert settings.options_digest == decision.options_sha256
    assert settings.drafting == decision.drafting
    assert bind_descriptor_load_settings(settings, serving) == settings
    monkeypatch.setenv(request.MAX_PARALLEL_STREAMS_ENV, "1")
    with pytest.raises(ReplanRequiredError, match="worker_inputs_changed"):
        planner.revalidate(plan)


def test_disabled_worker_ambiguous_tag_and_damaged_lane(
    store: _Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Suppress placement on disabled, ambiguous or damaged package lanes."""
    build = store.build(1, _descriptor())
    planner = store.planner(build)
    with monkeypatch.context() as patch:
        patch.setenv(ENGINE_PACKAGES_DISABLE_ENV, "1")
        assert planner.preview().unavailable == "packages_disabled"
    management = replace(planner, resources=NodeResources(participation="management"))
    assert management.preview().unavailable == "worker_participation_required"
    root = build.stage(store.root)
    build.activate(store.root)
    plan = planner.place()
    with monkeypatch.context() as patch:
        patch.setenv(ENGINE_PACKAGES_DISABLE_ENV, "1")
        with pytest.raises(ReplanRequiredError, match="packages_disabled"):
            planner.revalidate(plan)
    path = root / "descriptor.json"
    raw = path.read_bytes()
    path.write_bytes(b"{}")
    assert planner.preview().unavailable == "installation_damaged"
    path.write_bytes(raw)
    assert planner.revalidate(plan) == "load"
    install_test_package(tmp_path, store.root, engine_id="another.example", lane="rocm")
    assert planner.preview().unavailable == "backend_tag_ambiguous"
    with pytest.raises(ReplanRequiredError):
        planner.revalidate(plan)


def test_explicit_instances_require_same_authority_and_build(store: _Store) -> None:
    """Reject manual placement with a different authorization or generation."""
    planner = store.planner(store.build(1, _descriptor()))
    plan = planner.place()
    assert planner.place(exact=plan.instance).shard == plan.shard
    with pytest.raises(ReplanRequiredError, match="scope_changed"):
        planner.place(exact=plan.instance.model_copy(update={"context_token_limit": 8}))
    assignments = plan.instance.shard_assignments
    runner = assignments.node_to_runner[_NODE]
    for updates in (
        {"resolved_engine_build": "d" * 64},
        {"end_layer": 0},
        {"model_card": plan.shard.model_card.model_copy(update={"hidden_size": 64})},
        {"engine_chat_features": ("text", "unverified")},
    ):
        altered = plan.shard.model_copy(update=updates)
        exact = plan.instance.model_copy(
            update={
                "shard_assignments": assignments.model_copy(
                    update={"runner_to_shard": {runner: altered}}
                )
            }
        )
        with pytest.raises((ReplanRequiredError, PlacementError)):
            planner.place(exact=exact)
        with pytest.raises(ReplanRequiredError):
            planner.revalidate(replace(plan, instance=exact))


def test_structural_exclusion_requires_positive_evidence(store: _Store) -> None:
    """Keep a derivative eligible until verified structure contradicts the package."""
    build = store.build(
        1, _descriptor(excluded_structural_features=["strata_model_manifest"])
    )
    base = store.planner(build)
    assert base.preview().eligible
    files: list[JsonValue] = [
        {
            "path": "nested/model.strata.json",
            "size_bytes": 12,
            "object_id": "sha256:" + "a" * 64,
        }
    ]
    selection = ArtifactSelection.model_validate_json(
        canonical_json(
            {
                "repository": _SELECTION.repository,
                "revision": _SELECTION.revision,
                "selected_file": None,
                "index_file": None,
                "root": "nested",
                "files": files,
            }
        )
    )
    bundle_id = "bundle_" + "b" * 52
    binding = ArtifactBinding.from_selection(
        selection, card_id=_ID, bundle_id=bundle_id
    )
    catalog = _catalog(
        binding=binding.model_dump(mode="json"),
        bundle={
            "bundle_id": bundle_id,
            "files": files,
            "root": "nested",
            "download_size": 12,
        },
    )
    planner = replace(
        base,
        catalog=catalog,
        selection=selection,
        command=place_instance_command(catalog.card(_ID)),
    )
    preview = planner.preview()
    assert preview.evidence_reason is None
    assert (
        preview.verdict and preview.verdict.reason_code == "structural_feature_excluded"
    )
    with pytest.raises(PackageUnavailableError, match="structural_feature_excluded"):
        planner.place(explicit=True)
    # A stale optional record cannot erase structural evidence in the bundle.
    assert not replace(planner, selection=None).preview().eligible
    changed = selection.files[0].model_copy(update={"object_id": "sha256:" + "b" * 64})
    with pytest.raises(ValueError, match="selection_bundle_changed"):
        replace(
            planner, selection=selection.model_copy(update={"files": (changed,)})
        ).preview()


def test_unknown_derivative_retries_only_outside_exact_refusal(store: _Store) -> None:
    """Permit a retry when evidence changes and retain an exact refusal otherwise."""
    build = store.build(1, _descriptor())
    base = store.planner(build)
    planner = replace(
        base, catalog=_catalog({"hidden_size": 2048, "architecture": "text"})
    )
    legacy = NodeEngineLoadResult(
        build=build.digest,
        outcome="refused",
        code="unsupported_model",
        model_id=str(planner.command.model_card.model_id),
        at_unix_ms=1,
    )
    row = NodeEnginePackage(
        engine_id=_ENGINE,
        lane="rocm",
        backend_tag=_TAG,
        build=build.digest,
        status="offered",
        unsupported_models=(legacy,),
    )
    planner = replace(
        planner, resources=NodeResources(backends=frozenset(), engine_packages=(row,))
    )
    plan = planner.place()
    assert plan.preview.verdict and plan.preview.verdict.result == "unknown"
    assert plan.preview.decision
    assert planner.revalidate(plan) == "stage"
    refused = OfflineRefusal(
        plan.preview.decision, plan.instance.context_token_limit, "unsupported_model"
    )
    blocked = replace(planner, refusals=(refused,))
    preview = blocked.preview()
    assert not preview.eligible
    assert preview.verdict and preview.verdict.reason_code == "unsupported_model"
    fallback = replace(
        blocked,
        resources=NodeResources(backends=frozenset({"llama_cpp", "llama_cpp-vulkan"})),
    )
    assert fallback.place(preview).shard.resolved_backend == "llama_cpp-vulkan"
    with pytest.raises(PackageUnavailableError, match="unsupported_model"):
        blocked.place(explicit=True)
    with pytest.raises(PlacementError):
        blocked.place()
    with pytest.raises(ReplanRequiredError):
        blocked.revalidate(plan)
    for code in (
        "inspect_timeout",
        "out_of_memory",
        "settings_invalid",
        "engine_failed",
    ):
        assert (
            replace(planner, refusals=(replace(refused, code=code),)).revalidate(plan)
            == "stage"
        )
    for retry in (
        replace(blocked, catalog=_catalog()),
        replace(
            blocked,
            command=planner.command.model_copy(update={"engine_options": {"slots": 4}}),
        ),
        replace(
            blocked,
            runtime=RuntimeFacts(driver="6.4", device_memory_bytes=64 * 1024**3),
        ),
        replace(
            blocked,
            selection=_SELECTION.model_copy(
                update={"index_file": _SELECTION.files[0].path}
            ),
        ),
        replace(blocked, refusals=(replace(refused, context_token_limit=8),)),
    ):
        assert retry.place().shard.resolved_engine_build == build.digest
