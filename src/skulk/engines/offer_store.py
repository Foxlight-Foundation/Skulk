"""Durable, bounded proof for first use. Only refresh may contact the store."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import httpx

from skulk.engines.compatibility_profiles import (
    has_profile_requirement,
    profile_runtime_ready,
    safe_profile_range,
)
from skulk.engines.descriptor import EnginePackageDescriptor
from skulk.engines.on_demand import (
    engine_package_offers,
    recommended_engine_packages,
    with_available_engine_updates,
)
from skulk.engines.verified_offers import (
    OfferDocuments,
    prove_offer,
)
from skulk.extensions.capability_store import (
    StoreTrustClient,
    StoreTrustUnavailableError,
)
from skulk.extensions.runtime_artifacts import RuntimeTrust
from skulk.provisioning.engine_index import (
    EngineChannel,
    EngineIndexClient,
    EngineIndexEntry,
    VerifiedEngineIndex,
)
from skulk.provisioning.engine_packages import (
    MAX_ENGINE_DESCRIPTOR_BYTES,
    MAX_ENGINE_MANIFEST_BYTES,
    EnginePackageRefusedError,
    verify_engine_manifest,
)
from skulk.provisioning.engine_trust import engine_trust_client
from skulk.shared.types.engine_packages import NodeEnginePackage
from skulk.shared.types.node_facts import NodeFacts
from skulk.utils.runtime_files import read_private, remove_private, write_private


@dataclass(frozen=True)
class VerifiedOffer:
    """An index entry verified against its manifest and any required descriptor bytes."""

    entry: EngineIndexEntry
    descriptor: EnginePackageDescriptor | None


def _read(reader: EngineIndexClient, entry: EngineIndexEntry) -> OfferDocuments:
    path = reader.cache_dir / "offers" / entry.manifest_digest
    manifest = read_private(
        path, 4 + MAX_ENGINE_MANIFEST_BYTES + MAX_ENGINE_DESCRIPTOR_BYTES
    )
    size = int.from_bytes(manifest[:4], "big")
    if not 0 < size <= MAX_ENGINE_MANIFEST_BYTES or len(manifest) < 4 + size:
        raise ValueError("invalid offer record")
    return OfferDocuments(manifest[4 : 4 + size], manifest[4 + size :] or None)


def retained_offer(
    reader: EngineIndexClient, entry: EngineIndexEntry, trust: RuntimeTrust, now: int
) -> VerifiedOffer | None:
    """Always recheck exact identity, freshness and revocations even at one digest."""
    try:
        _, descriptor = prove_offer(entry, _read(reader, entry), trust, now)
        if (
            descriptor
            and has_profile_requirement(descriptor)
            and not safe_profile_range(entry.skulk_versions)
        ):
            return None
        return VerifiedOffer(entry, descriptor)
    except (ValueError, OSError, RecursionError):
        return None


def refresh_offer_documents(
    reader: EngineIndexClient,
    index: VerifiedEngineIndex,
    trust: RuntimeTrust,
    *,
    now: int | None = None,
) -> None:
    """Persist one verified manifest/descriptor pair atomically per listed build."""
    directory = reader.cache_dir / "offers"
    live = {entry.manifest_digest for entry in index.claims.entries}
    if directory.is_dir() and not directory.is_symlink():
        for path in directory.iterdir():
            if (
                len(path.name) == 64
                and set(path.name) <= set("0123456789abcdef")
                and path.name not in live
            ):
                remove_private(path)
    for entry in index.claims.entries:
        current = now if now is not None else int(time.time())
        if retained_offer(reader, entry, trust, current) is not None:
            continue
        try:
            manifest = reader.fetch_metadata(
                entry, "manifest.json", MAX_ENGINE_MANIFEST_BYTES
            )
            package = verify_engine_manifest(manifest, trust, now=current)
            if package.digest != entry.manifest_digest:
                continue
            pin = package.claims.descriptor
            descriptor = (
                reader.fetch_metadata(entry, pin.filename, pin.size) if pin else None
            )
            prove_offer(entry, OfferDocuments(manifest, descriptor), trust, current)
            write_private(
                directory / package.digest,
                len(manifest).to_bytes(4, "big") + manifest + (descriptor or b""),
            )
        except (
            httpx.HTTPError,
            EnginePackageRefusedError,
            OSError,
            ValueError,
            RecursionError,
        ):
            # Failure on one lane cannot prevent unrelated packages from working.
            continue


def verified_engine_package_offers(
    facts: NodeFacts,
    *,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    now: int | None = None,
    channels: frozenset[EngineChannel] | None = None,
    platform_name: str | None = None,
    pinned_builds: Mapping[tuple[str, str], str] | None = None,
) -> dict[str, VerifiedOffer]:
    """Select the ordinary winner first. Never substitute an older ready build."""
    current = now if now is not None else int(time.time())
    reader = index_client or EngineIndexClient()
    client = trust_client or engine_trust_client()
    try:
        trust = client.last_known_good(now=current)
    except (StoreTrustUnavailableError, OSError, ValueError):
        return {}
    candidates = engine_package_offers(
        facts,
        trust_client=client,
        index_client=reader,
        now=current,
        channels=channels,
        platform_name=platform_name,
        pinned_builds=pinned_builds,
    )
    return {
        tag: verified
        for tag, entry in candidates.items()
        if (verified := retained_offer(reader, entry, trust, current)) is not None
        and profile_runtime_ready(verified.descriptor, entry.lane, facts)
    }


def discovery_reports(
    held: tuple[NodeEnginePackage, ...],
    offers: Mapping[str, VerifiedOffer],
    recommendations: Mapping[str, EngineIndexEntry],
) -> tuple[NodeEnginePackage, ...]:
    """A staged lane may still require first use of a different exact build."""
    rows = with_available_engine_updates(
        held, {tag: proof.entry for tag, proof in offers.items()}, recommendations
    )
    result: list[NodeEnginePackage] = []
    for row in rows:
        proof = offers.get(row.backend_tag)
        if (
            proof is not None
            and row.status in ("staged", "offered")
            and (row.engine_id, row.lane) == (proof.entry.engine_id, proof.entry.lane)
        ):
            entry = proof.entry
            row = row.model_copy(
                update={
                    "status": "offered",
                    "build": entry.manifest_digest,
                    "engine_version": entry.engine_version,
                    "generation": entry.generation,
                    "channel": entry.channel,
                    "download_bytes": entry.download_bytes,
                    "overhead_bytes": entry.conservative_overhead_bytes,
                    "descriptor": proof.descriptor.model_dump(mode="json")
                    if proof.descriptor
                    else None,
                }
            )
        result.append(row)
    return tuple(result)


def package_facts(facts: NodeFacts) -> NodeFacts:
    """Refresh only engine facts, including readiness, revocations and held lanes."""
    from skulk.engines.inventory import node_engine_package_report

    inventory = node_engine_package_report(facts=facts)
    host = facts.model_copy(update={"engine_package_builds": inventory.builds})
    offers = verified_engine_package_offers(host)
    blocked = {
        row.backend_tag for row in inventory.packages if row.status == "unusable"
    }
    offers = {tag: proof for tag, proof in offers.items() if tag not in blocked}
    rows = discovery_reports(
        inventory.packages, offers, recommended_engine_packages(host)
    )
    reported = {row.backend_tag: row.build for row in rows if row.status == "offered"}
    return host.model_copy(
        update={
            "engine_package_installable_builds": {
                tag: proof.entry.manifest_digest
                for tag, proof in offers.items()
                if reported.get(tag) == proof.entry.manifest_digest
            },
            "engine_package_overhead_bytes": {
                **{
                    tag: proof.entry.conservative_overhead_bytes
                    for tag, proof in offers.items()
                },
                **inventory.overhead_bytes,
            },
            "engine_package_problems": inventory.problems,
            "engine_packages": rows,
        }
    )
