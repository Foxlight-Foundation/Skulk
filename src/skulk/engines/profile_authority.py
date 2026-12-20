"""Host-only authority for the optional operation profile. No adapter inputs are trusted."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from typing import cast

from skulk.engines.artifact_facts import (
    ArtifactBinding,
    ArtifactEvidence,
    ArtifactSelection,
    read_artifact_facts,
)
from skulk.engines.compatibility import (
    evaluate_profiled_card,
    model_primary_operation,
)
from skulk.engines.compatibility_profiles import negotiate_profiled_operation
from skulk.engines.descriptor import (
    EnginePackageDescriptor,
    verify_stamped_engine_options,
)
from skulk.engines.dialect import (
    negotiated_chat_features,
    negotiated_chat_parallel_streams,
)
from skulk.provisioning.engine_install import InstalledEngine
from skulk.shared.models.model_cards import (
    ModelCard,
    authorized_model_card_digest,
    current_engine_catalog,
    iter_registry_model_cards,
    same_authorized_model_card,
)
from skulk.shared.profile_readers import PROFILE_READER as PROFILE_READER
from skulk.shared.topology import Topology
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import NodeEnginePackage
from skulk.shared.types.engine_pins import EnginePackagePinMap, engine_pin_slot
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.telemetry import TelemetryView
from skulk.shared.types.worker.instances import Instance
from skulk.shared.types.worker.shards import EngineProfileStamp, ShardMetadata


def reader_deadline(
    topology: Topology,
    resources: Mapping[NodeId, NodeResources],
    now: int,
) -> int | None:
    """Return the earliest local expiry. Unobserved, stale or future rows fail closed."""
    members = set(topology.list_nodes())
    if not members or not members <= resources.keys():
        return None
    roster = next(iter(resources.values())).reader_roster
    if (
        not roster
        or not roster.session
        or roster.session.master_node_id not in resources
    ):
        return None
    # Include observers even if not eligible for model placement or election.
    current = dict(roster.current)
    if (
        roster.members != set(resources)
        or resources[roster.session.master_node_id].participation == "capability"
        or current.keys() != resources.keys()
        or len({r.installation for r in current.values()}) != len(current)
    ):
        return None
    deadline = now + 60
    for node, row in resources.items():
        if row.reader_roster is not roster:
            return None
        expiry = roster.deadline(node, row, now)
        if expiry is None:
            return None
        deadline = min(deadline, expiry)
    return deadline


def readers_ready(
    topology: Topology, resources: Mapping[NodeId, NodeResources]
) -> bool:
    """Check all current readers against their local evidence deadlines at dispatch time."""
    return reader_deadline(topology, resources, int(time.time())) is not None


def _acknowledged_lane(
    node: NodeId,
    row: NodeResources,
    tag: str,
    digest: str,
    pins: EnginePackagePinMap | None,
) -> NodeEnginePackage | None:
    packages = [p for p in row.engine_packages if p.backend_tag == tag]
    roster = row.reader_roster
    if not roster or len(packages) != 1:
        return None
    package = packages[0]
    slot = engine_pin_slot(package.engine_id, package.lane)
    pin = pins.get(node, {}).get(slot) if pins else None
    if (
        roster.needs_rebind(node, slot, pins)
        or package.pinned_build != (pin.pinned_build if pin else None)
        or package.pinned_build not in (None, digest)
        or package.pin_revision != (pin.revision if pin else 0)
    ):
        return None
    return package


def acknowledged_package(
    node: NodeId,
    row: NodeResources,
    tag: str,
    digest: str,
    pins: EnginePackagePinMap | None,
) -> bool:
    """Require the actual worker report, including a same-digest pin or clear."""
    package = _acknowledged_lane(node, row, tag, digest, pins)
    if package is None:
        return False
    offered = tag in row.on_demand_backends
    effective = (row.installable_engine_builds if offered else row.engine_builds).get(
        tag
    )
    return (
        package.status == ("offered" if offered else "active")
        and package.build == effective == digest
    )


def _retained_load_acknowledged(
    node: NodeId,
    row: NodeResources,
    installed: InstalledEngine,
    active: str,
    pins: EnginePackagePinMap,
) -> bool:
    """Check an already loaded generation without borrowing the winner's descriptor."""
    claims = installed.claims
    tag = claims.backend_tag
    lane = _acknowledged_lane(node, row, tag, installed.digest, pins)
    if (
        lane is None
        or (lane.engine_id, lane.lane) != (claims.engine_id, claims.lane)
        or tag in row.on_demand_backends
        or installed.digest not in lane.installed_builds
        or active not in lane.installed_builds
    ):
        return False
    if lane.status == "active":
        return lane.build == row.engine_builds.get(tag) == active
    # A revoked winner has no advertised digest. The worker independently
    # read its pointer and verified the retained generation on disk.
    return (
        lane.status == "unusable"
        and lane.problem == "artifact_revoked"
        and lane.build is None
        and tag not in row.engine_builds
    )


class SelectionUnavailableError(ValueError):
    """The current authorized envelope has a format but no exact selection."""

    def __init__(self, artifact_format: str | None) -> None:
        super().__init__("selection_unavailable")
        self.artifact_format = artifact_format


def authorized_selection(card: ModelCard) -> tuple[ArtifactSelection, ArtifactEvidence]:
    """Resolve the exact card from local verified registry data, never the caller."""
    key = card.registry_card_id
    if not key:
        raise ValueError("profile_card_unauthorized")
    catalog = current_engine_catalog()
    # Exhaust the iterator so corruption elsewhere invalidates the whole target.
    matches = [
        item
        for item in iter_registry_model_cards(catalog)
        if item.registry_card_id == key
    ]
    if len(matches) != 1 or not same_authorized_model_card(matches[0], card):
        raise ValueError("profile_card_unauthorized")
    approved = matches[0]
    metadata = catalog.card_metadata.get(key)
    bundle = approved.artifact_bundle
    summary = metadata.artifact_facts if metadata else None
    inventory = metadata.artifact_selection if metadata else None
    if bundle:
        indexes = [
            item.path
            for item in bundle.files
            if item.path.endswith(".safetensors.index.json")
        ]
        if len(indexes) > 1:
            raise ValueError("selection_ambiguous")
        inventory = {
            "repository": str(approved.artifact_repository),
            "revision": approved.source_revision,
            "root": bundle.root,
            "selected_file": approved.gguf_file,
            "index_file": indexes[0] if indexes else None,
            "files": [
                {"path": f.path, "size_bytes": f.size_bytes, "object_id": f.object_id}
                for f in bundle.files
            ],
        }
    if inventory is None:
        raise SelectionUnavailableError(approved.registry_artifact_format)
    encoded = json.dumps(
        inventory,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if not bundle and len(encoded) > 65536:
        raise ValueError("selection_oversized")
    selection = ArtifactSelection.model_validate_json(encoded)
    if not bundle and (
        selection.selected_file is not None
        or selection.index_file != "model.safetensors.index.json"
        or tuple(sorted(selection.files, key=lambda entry: entry.path.encode("utf-8")))
        != selection.files
    ):
        raise ValueError("selection_unbound")
    if (
        selection.repository != str(approved.artifact_repository)
        or selection.revision != approved.source_revision
        or selection.root != (bundle.root if bundle else None)
        or selection.selected_file != approved.gguf_file
    ):
        raise ValueError("selection_source_changed")
    if bundle:
        files = {f.path: f for f in selection.files}
        if len(files) != len(bundle.files) or any(
            f.path not in files
            or f.size_bytes != files[f.path].size_bytes
            or (f.object_id is not None and f.object_id != files[f.path].object_id)
            for f in bundle.files
        ):
            raise ValueError("selection_bundle_changed")
    binding = ArtifactBinding.from_selection(
        selection, card_id=key, bundle_id=bundle.bundle_id if bundle else None
    )
    evidence = read_artifact_facts(
        summary,
        expected=binding,
        artifact_format=approved.registry_artifact_format,
    )
    if bundle is None and evidence.reason_code is not None:
        raise ValueError("selection_evidence_unbound")
    return selection, evidence


def profile_stamp(
    shard: ShardMetadata,
    descriptor: EnginePackageDescriptor,
    context: int | None,
    *,
    node_id: str,
    conditions: str,
    pin_revision: int,
    pinned_build: str | None,
    overhead_bytes: int,
) -> tuple[EngineProfileStamp, ArtifactSelection]:
    """Recompute from local authority. Bind every load-relevant placement input."""
    card = shard.model_card
    operation = model_primary_operation(card)
    negotiated = negotiate_profiled_operation(descriptor, operation or "chat")
    serving = negotiated.serving_descriptor
    if operation != "chat" or serving is None or negotiated.profile is None:
        raise ValueError("profile_operation_unavailable")
    if (
        not shard.resolved_engine_build
        or not shard.resolved_backend
        or pinned_build not in (None, shard.resolved_engine_build)
        or shard.world_size != 1
        or shard.device_rank != 0
        or shard.start_layer != 0
        or shard.end_layer != card.n_layers
        or shard.n_layers != card.n_layers
    ):
        raise ValueError("profile_placement_changed")
    selection, evidence = authorized_selection(card)
    verdict = evaluate_profiled_card(
        card, serving, operation, negotiated.profile, evidence
    )
    if verdict.result == "incompatible":
        raise ValueError(verdict.reason_code or "profile_incompatible")
    options = verify_stamped_engine_options(
        shard.engine_options, shard.engine_options_digest
    )
    if frozenset(shard.engine_chat_features or ()) != negotiated_chat_features(serving):
        raise ValueError("profile_dialect_changed")
    policy = shard.memory_settings
    if policy is None or policy.package_overhead_bytes != overhead_bytes:
        raise ValueError("profile_memory_changed")
    payload = {
        "card": authorized_model_card_digest(card),
        "operation": operation,
        "selection": selection.selection_sha256(),
        "evidence": evidence.evidence_sha256,
        "node": node_id,
        "conditions": conditions,
        "pin_revision": pin_revision,
        "pinned": pinned_build,
        "backend": shard.resolved_backend,
        "build": shard.resolved_engine_build,
        "options": options,
        "context": context,
        "streams": negotiated_chat_parallel_streams(serving),
        "memory": policy.model_dump(mode="json"),
        "descriptor": descriptor.model_dump(mode="python"),
    }

    def ordered(value: object) -> list[str]:
        if isinstance(value, frozenset):
            return sorted(str(item) for item in cast(frozenset[str], value))
        raise ValueError("profile_descriptor_invalid")

    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=ordered, allow_nan=False
    ).encode()
    return EngineProfileStamp(
        digest=hashlib.sha256(encoded).hexdigest(),
        node_id=node_id,
        conditions=conditions,
        pin_revision=pin_revision,
        pinned_build=pinned_build,
        overhead_bytes=overhead_bytes,
    ), selection


def revalidate_profile(
    shard: ShardMetadata,
    descriptor: EnginePackageDescriptor,
    context: int | None,
    *,
    overhead_bytes: int,
) -> ArtifactSelection:
    """Recompute the shard authorization and return the bound selection or raise ValueError."""
    stamp = shard.engine_profile
    if stamp is None:
        raise ValueError("profile_authorization_missing")
    current, selection = profile_stamp(
        shard,
        descriptor,
        context,
        node_id=stamp.node_id,
        conditions=stamp.conditions,
        pin_revision=stamp.pin_revision,
        pinned_build=stamp.pinned_build,
        overhead_bytes=overhead_bytes,
    )
    if current != stamp:
        raise ValueError("profile_authorization_changed")
    return selection


def check_worker_profile(
    instance: Instance,
    node_id: NodeId,
    installed: InstalledEngine,
    *,
    active: str | None,
    state: State,
    telemetry: TelemetryView | None,
    activating: bool,
    previous_load: Instance | None = None,
) -> None:
    """Reject stale authorization immediately before pointer commit and load.

    Only a worker's own successful load of this exact live placement can
    authorize a replacement runner to reopen a retained generation.
    """
    from skulk.engines.compatibility import node_conditions_for_backend
    from skulk.engines.compatibility_profiles import (
        has_profile_requirement,
        profile_runtime_ready,
    )
    from skulk.engines.on_demand import (
        check_installed_build_not_revoked,
        engine_host_of,
        retained_engine_trust_or_none,
    )
    from skulk.engines.selection_receipt import verify_selection_bytes
    from skulk.engines.verified_offers import package_requirements
    from skulk.facts import known_node_facts
    from skulk.provisioning.engine_packages import engine_host_refusal
    from skulk.shared.types.engine_pins import engine_package_pin
    from skulk.worker.runner.engine_package.request import package_load_request

    runner = instance.shard_assignments.node_to_runner.get(node_id)
    shard = instance.shard(runner) if runner else None
    claims = installed.claims
    if (
        shard is None
        or shard.resolved_engine_build != installed.digest
        or shard.resolved_backend != claims.backend_tag
    ):
        raise ValueError("worker_build_changed")
    pin = engine_package_pin(
        state.engine_package_pins, node_id, claims.engine_id, claims.lane
    )
    pinned = pin.pinned_build if pin else None
    if pinned not in (None, installed.digest):
        raise ValueError("worker_pin_changed")
    descriptor = installed.descriptor
    if descriptor is None or not has_profile_requirement(descriptor, "chat"):
        if shard.engine_profile:
            raise ValueError("profile_missing")
        return
    stamp = shard.engine_profile
    facts = known_node_facts()
    host = engine_host_of(facts) if facts else None
    if (
        stamp is None
        or stamp.node_id != str(node_id)
        or telemetry is None
        or not readers_ready(state.topology, telemetry.node_resources)
        or node_id not in telemetry.node_resources
        or not telemetry.profile_readers.local_reader(node_id)
        or host is None
        or engine_host_refusal(package_requirements(claims), host)
        or facts is None
        or not profile_runtime_ready(descriptor, claims.lane, facts)
        or stamp.pin_revision != (pin.revision if pin else 0)
        or stamp.pinned_build != pinned
        or stamp.conditions
        != node_conditions_for_backend(
            telemetry.node_resources[node_id], claims.backend_tag
        )
    ):
        raise ValueError("worker_inputs_changed")
    row = telemetry.node_resources[node_id]
    if (
        not activating
        and previous_load is instance
        and state.instances.get(instance.instance_id) is instance
        and pinned is None
        and active is not None
        and active != installed.digest
    ):
        if not _retained_load_acknowledged(
            node_id, row, installed, active, state.engine_package_pins
        ):
            raise ValueError("worker_inputs_changed")
    elif not acknowledged_package(
        node_id, row, claims.backend_tag, installed.digest, state.engine_package_pins
    ) or (
        pinned is None
        and active != installed.digest
        and (not activating or active is not None)
    ):
        raise ValueError("worker_inputs_changed")
    trust = retained_engine_trust_or_none()
    if trust is None:
        raise ValueError("worker_trust_missing")
    check_installed_build_not_revoked(installed, trust)
    selection = revalidate_profile(
        shard,
        descriptor,
        instance.context_token_limit,
        overhead_bytes=claims.conservative_overhead_bytes,
    )
    model, settings = package_load_request(
        shard, instance.context_token_limit, claims.drafting, descriptor=descriptor
    )
    if settings.parallel_streams != negotiated_chat_parallel_streams(descriptor):
        raise ValueError("worker_stream_limit_changed")
    if activating:
        verify_selection_bytes(model, selection)
        if not readers_ready(state.topology, telemetry.node_resources):
            raise ValueError("worker_reader_expired")
        if active is None and pinned is None:
            # A staged copy alone cannot authorize first use. The original
            # verified winner may have expired or changed during verification.
            from skulk.engines.offer_store import verified_engine_package_offers

            offer = verified_engine_package_offers(
                facts.model_copy(update={"engine_package_builds": {}})
            ).get(claims.backend_tag)
            if offer is None or offer.entry.manifest_digest != installed.digest:
                raise ValueError("worker_offer_changed")
