"""Opt-in, private operator export. No enrollment, background job or public API."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Final

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from skulk.engines.compatibility_profiles import (
    has_profile_requirement,
    profile_runtime_ready,
)
from skulk.engines.inventory import read_engine_package_inventory
from skulk.engines.offer_store import verified_engine_package_offers
from skulk.engines.on_demand import (
    check_installed_build_not_revoked,
    engine_host_of,
    on_demand_gates_pass,
)
from skulk.engines.verified_offers import package_requirements
from skulk.extensions.capability_store import StoreTrustClient
from skulk.facts import known_node_facts
from skulk.provisioning.engine_index import EngineIndexClient
from skulk.provisioning.engine_install import (
    ENGINE_PACKAGES_DIR,
    active_engine_generation,
    installed_engine_generations,
    verify_installed_engine,
)
from skulk.provisioning.engine_packages import EngineId, EngineLane, engine_host_refusal
from skulk.provisioning.engine_trust import engine_trust_client
from skulk.shared.backends import engine_packages_disabled
from skulk.shared.topology import Topology
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_pins import (
    EnginePackagePin,
    EnginePackagePinMap,
    engine_package_pin,
)
from skulk.shared.types.telemetry import TelemetryView
from skulk.utils.runtime_files import (
    RuntimeLock,
    read_private,
    remove_private,
    write_private,
)

_Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
_Counter = Annotated[int, Field(ge=0, le=2**53 - 1)]
_MAX: Final = 16384


class ObservationScope(BaseModel):
    """Opaque operator identities and the one engine lane covered by an observation key."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    observer: _Name = Field(
        description="Operator-assigned identifier of the signing observer."
    )
    worker: _Name = Field(
        description="Opaque installation identifier assigned by the operator."
    )
    engine_id: EngineId = Field(description="Publisher-qualified engine identifier.")
    lane: EngineLane = Field(
        description="Accelerator lane covered by this observation."
    )


class _Cursor(BaseModel):
    """Last issued observation and policy for replay checks across restarts."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    scope: ObservationScope = Field(
        description="Exact identity for which the sequence is valid."
    )
    sequence: _Counter = Field(
        description="Last issued observation sequence for this scope."
    )
    issued_at: _Counter = Field(
        description="Unix seconds when the previous observation was issued."
    )
    pin_revision: _Counter = Field(
        description="Latest observed policy revision, including an explicit clear."
    )
    pinned_digest: str | None = Field(
        description="Exact selected manifest digest or null for an unpinned lane."
    )


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def observation_message(signed: dict[str, JsonValue]) -> bytes:
    """Encode the signed fields as canonical, domain-separated bytes for Ed25519."""
    return b"foxlight-worker-v1\n" + _encode(signed)


def _capture(
    scope: ObservationScope,
    pin: EnginePackagePin | None,
    root: Path,
    trust_client: StoreTrustClient,
    index_client: EngineIndexClient,
    now: int,
) -> tuple[dict[str, JsonValue], str | None]:
    facts = known_node_facts()
    if facts is None or engine_packages_disabled():
        raise ValueError("worker_inventory_unavailable")
    host = engine_host_of(facts)
    engine, lane = scope.engine_id, scope.lane
    if (
        host is None
        or lane not in host.lanes
        or any(
            re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) is None
            for version in (host.skulk_version, host.python_version)
        )
    ):
        raise ValueError("worker_lane_unavailable")
    targets = (
        {
            t
            for t in host.compute_targets
            if t.startswith("sm_" if lane == "cuda" else "gfx")
        }
        if lane in ("cuda", "rocm")
        else {"generic"}
    )
    if len(targets) != 1:
        raise ValueError("worker_target_ambiguous")
    trust = trust_client.last_known_good(now=now)
    inventory = read_engine_package_inventory(root=root)
    tag = engine.partition(".")[2] + "-" + lane
    if any(
        item.lane == lane
        and item.engine_id.partition(".")[2] == engine.partition(".")[2]
        for item in inventory.unusable
    ):
        raise ValueError("worker_lane_unusable")
    current = inventory.active.get(tag)
    if current and current.claims.engine_id != engine:
        raise ValueError("worker_lane_ambiguous")
    active = current.digest if current else None
    digests = installed_engine_generations(engine, lane, root=root)
    if len(digests) > 64:
        raise ValueError("worker_inventory_too_large")
    installed: list[JsonValue] = []
    profiles: set[str] = set()
    for digest in digests:
        build = verify_installed_engine(root / engine / lane / digest, deep=True)
        if (build.claims.engine_id, build.claims.lane, build.digest) != (
            engine,
            lane,
            digest,
        ):
            raise ValueError("worker_generation_changed")
        check_installed_build_not_revoked(build, trust)
        if engine_host_refusal(
            package_requirements(build.claims), host
        ) is None and profile_runtime_ready(build.descriptor, lane, facts):
            installed.append(digest)
            if build.descriptor and has_profile_requirement(build.descriptor):
                profiles.add(digest)
    if active is not None and active not in installed:
        raise ValueError("worker_active_unusable")
    pinned = pin.pinned_build if pin else None
    allow = on_demand_gates_pass()
    offer = None
    if allow and (pinned or active) not in installed:
        # An explicit pin may name a published build alongside an active one.
        candidate = verified_engine_package_offers(
            facts.model_copy(update={"engine_package_builds": {}}),
            trust_client=trust_client,
            index_client=index_client,
            now=now,
            channels=frozenset({"stable"}),
            pinned_builds={(engine, lane): pinned} if pinned else None,
        ).get(tag)
        if candidate and candidate.entry.engine_id == engine:
            offer = candidate.entry.manifest_digest
            if candidate.descriptor and has_profile_requirement(candidate.descriptor):
                profiles.add(offer)
    if (
        active_engine_generation(engine, lane, root=root) != active
        or installed_engine_generations(engine, lane, root=root) != digests
    ):
        raise ValueError("worker_inventory_changed")
    effective = pinned or active or offer
    return {
        **scope.model_dump(mode="json"),
        "schema_version": 1,
        "platform": host.platform,
        "target": next(iter(targets)),
        "runtime": host.skulk_version,
        "python": host.python_version,
        "protocol": [*host.control_protocols],
        "allow_install": allow,
        "installed": installed,
        "active_digest": active,
        "offer_digest": offer,
        "pinned_digest": pinned,
        "pin_revision": pin.revision if pin else 0,
    }, effective if effective in profiles else None


def readiness_deadline(
    topology: Topology,
    telemetry: TelemetryView,
    node_id: NodeId,
    now: int,
) -> int | None:
    """Never extend a resource's original lifetime by exporting it again."""
    from skulk.engines.profile_authority import reader_deadline

    resources = dict(telemetry.node_resources)
    times = dict(telemetry.node_resources_received_at)
    if (
        not telemetry.profile_readers.local_reader(node_id)
        or node_id not in topology.list_nodes()
        or not resources.keys() <= times.keys()
    ):
        return None
    timed = {
        node: row.observed_at(int(times[node].timestamp()))
        for node, row in resources.items()
    }
    return reader_deadline(topology, timed, now)


def observed_readiness(
    topology: Topology,
    telemetry: TelemetryView,
    node_id: NodeId,
    now: int,
) -> bool:
    """Check the local worker and all readers at Unix time now without extending their evidence."""
    return readiness_deadline(topology, telemetry, node_id, now) is not None


def export_worker_observation(
    directory: Path,
    scope: ObservationScope,
    *,
    key: Ed25519PrivateKey,
    node_id: NodeId,
    pins: Callable[[], EnginePackagePinMap],
    reader_state: Callable[[], tuple[Topology, TelemetryView]] | None = None,
    root: Path = ENGINE_PACKAGES_DIR,
    ttl: int = 60,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
) -> Path:
    """Sign one sample in a dedicated, persistent, owner-only directory.

    Pass the worker's live pin reader. Mount only observation.json read-only.
    The operator supplies an independent Ed25519 key and opaque scope names.
    """
    if type(ttl) is not int or not 1 <= ttl <= 60 or not directory.is_absolute():
        raise ValueError("invalid_observation_configuration")
    lock = RuntimeLock(directory, "catalog.lock")
    path = directory / "observation.json"
    cursor = directory / "cursor.json"
    try:
        try:
            prior = _Cursor.model_validate_json(read_private(cursor, _MAX))
        except FileNotFoundError:
            if path.exists():
                raise ValueError("missing_observation_cursor") from None
            prior = None

        def policy() -> EnginePackagePin | None:
            return engine_package_pin(pins(), node_id, scope.engine_id, scope.lane)

        pin = policy()
        now = int(time.time())
        current = _Cursor(
            scope=scope,
            sequence=prior.sequence + 1 if prior else 1,
            issued_at=now,
            pin_revision=pin.revision if pin else 0,
            pinned_digest=pin.pinned_build if pin else None,
        )
        if prior and (
            scope != prior.scope
            or now < prior.issued_at
            or current.pin_revision < prior.pin_revision
            or (
                current.pin_revision == prior.pin_revision
                and current.pinned_digest != prior.pinned_digest
            )
        ):
            raise ValueError("observation_regression")
        signed, profiled = _capture(
            scope,
            pin,
            root,
            trust_client or engine_trust_client(),
            index_client or EngineIndexClient(),
            now,
        )
        if policy() != pin or not now <= int(time.time()) < now + ttl:
            raise ValueError("observation_stale")
        deadline = None
        from skulk.shared.profile_readers import enabled_version

        if reader_state is not None and signed["runtime"] == enabled_version():
            topology, telemetry = reader_state()
            from skulk.engines.profile_authority import acknowledged_package

            deadline = readiness_deadline(topology, telemetry, node_id, now)
            if deadline is not None and profiled:
                row = telemetry.node_resources[node_id]
                tag = scope.engine_id.partition(".")[2] + "-" + scope.lane
                if not acknowledged_package(node_id, row, tag, profiled, pins()):
                    deadline = None
            if policy() != pin:
                raise ValueError("observation_stale")
        expiry = min(now + ttl, deadline) if deadline is not None else now + ttl
        if int(time.time()) >= expiry:
            raise ValueError("observation_stale")
        signed.update(
            sequence=current.sequence,
            issued_at=now,
            expires_at=expiry,
            readers_ready=deadline is not None,
        )
        document = _encode(
            {"signed": signed, "signature": key.sign(observation_message(signed)).hex()}
        )
        if len(document) > _MAX:
            raise ValueError("observation_too_large")
        write_private(cursor, current.model_dump_json().encode())
        write_private(path, document)
        return path
    except Exception:
        remove_private(path)
        raise
    finally:
        lock.close()
