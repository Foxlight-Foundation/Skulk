"""Verification shared by production discovery and offline engine delivery.

Refresh consumes bytes supplied by the trusted discovery process. The cache
retains only bounded, verified documents. A lane resolves one whole build from
a worker's local inventory or current signed offer, never from a caller's tag
to digest mapping. An unavailable offer is distinct from a verified schema 1.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, final

from pydantic import TypeAdapter

from skulk.engines.compatibility_profiles import parse_profiled_descriptor
from skulk.engines.descriptor import EnginePackageDescriptor
from skulk.engines.inventory import read_engine_package_inventory
from skulk.engines.on_demand import (
    check_installed_build_not_revoked,
    on_demand_gates_pass,
)
from skulk.extensions.runtime_artifacts import RuntimeTrust
from skulk.provisioning.engine_index import (
    EngineChannel,
    EngineIndexEntry,
    EngineIndexRefusedError,
    VerifiedEngineIndex,
    installable_engine_packages,
    verify_engine_index,
)
from skulk.provisioning.engine_install import (
    installed_engine_generation,
    verify_installed_engine,
)
from skulk.provisioning.engine_packages import (
    EngineHost,
    EngineHostRequirements,
    EngineId,
    EngineLane,
    EnginePackageClaims,
    EnginePackageRefusedError,
    engine_host_refusal,
    verify_engine_manifest,
)
from skulk.shared.backends import engine_packages_disabled, package_engine_of
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_pins import EnginePackagePin


class PackageUnavailableError(ValueError):
    """The package cannot be selected. This is never a model refusal."""


@final
@dataclass(frozen=True)
class OfferDocuments:
    """Exact file bytes, keyed externally by the canonical manifest digest."""

    manifest: bytes
    descriptor: bytes | None = None


def _descriptor(
    claims: EnginePackageClaims, raw: bytes | None
) -> EnginePackageDescriptor | None:
    pin = claims.descriptor
    if pin is None:
        if raw is not None:
            raise PackageUnavailableError("unexpected_descriptor")
        return None
    if raw is None:
        raise PackageUnavailableError("descriptor_pending")
    if len(raw) != pin.size or hashlib.sha256(raw).hexdigest() != pin.sha256:
        raise PackageUnavailableError("descriptor_mismatch")
    try:
        return parse_profiled_descriptor(raw)
    except (EnginePackageRefusedError, ValueError, RecursionError) as error:
        raise PackageUnavailableError("descriptor_invalid") from error


def package_requirements(claims: EnginePackageClaims) -> EngineHostRequirements:
    """Derive the host constraints that an index entry must repeat from its signed manifest."""
    return EngineHostRequirements(
        platform=claims.platform,
        lane=claims.lane,
        compute_targets=claims.compute_targets,
        skulk_versions=claims.skulk_versions,
        control_protocol=claims.control_protocol,
        python_requires=claims.adapter.python_requires,
    )


def prove_offer(
    entry: EngineIndexEntry, docs: OfferDocuments, trust: RuntimeTrust, now: int
) -> tuple[EnginePackageClaims, EnginePackageDescriptor | None]:
    """Verify the listing against its signed files and current trust at Unix time now.

    Return manifest claims and the optional descriptor. Raise PackageUnavailableError
    for pending, inconsistent, expired or untrusted evidence. This performs no I/O."""
    try:
        package = verify_engine_manifest(docs.manifest, trust, now=now)
    except EnginePackageRefusedError as error:
        raise PackageUnavailableError(error.code) from error
    claims = package.claims
    if package.digest != entry.manifest_digest:
        raise PackageUnavailableError("manifest_mismatch")
    if (
        entry.engine_id != claims.engine_id
        or entry.engine_version != claims.engine_version
        or entry.generation != claims.generation
        or entry.requirements != package_requirements(claims)
        or entry.conservative_overhead_bytes != claims.conservative_overhead_bytes
    ):
        raise PackageUnavailableError("index_manifest_disagreement")
    return claims, _descriptor(claims, docs.descriptor)


@final
@dataclass(frozen=True)
class OfferCache:
    """One immutable refresh result. Missing bytes can arrive at the same revision.

    Readers compare readiness as well as the digest. A bad replacement never
    borrows old metadata. Revalidate against current trust and time on use,
    including when the index has not changed.
    """

    _index: VerifiedEngineIndex | None = None
    _documents: Mapping[str, OfferDocuments] = field(
        default_factory=dict[str, OfferDocuments]
    )
    readiness: Mapping[str, str] = field(default_factory=dict[str, str])

    def refresh(
        self,
        index_document: bytes,
        documents: Mapping[str, OfferDocuments],
        *,
        trust: RuntimeTrust,
        now: int,
    ) -> OfferCache:
        """Verify supplied files for listed builds, pruning delisted entries."""
        index = verify_engine_index(index_document, trust, now=now)
        previous = self._index
        if previous is not None and (
            index.claims.revision < previous.claims.revision
            or (
                index.claims.revision == previous.claims.revision
                and index.digest != previous.digest
            )
        ):
            raise PackageUnavailableError("index_rollback_or_equivocation")
        ready: dict[str, OfferDocuments] = {}
        states: dict[str, str] = {}
        for entry in index.claims.entries:
            digest = entry.manifest_digest
            docs = documents.get(digest, self._documents.get(digest))
            if docs is None:
                states[digest] = "manifest_pending"
                continue
            try:
                claims, _ = prove_offer(entry, docs, trust, now)
            except PackageUnavailableError as error:
                states[digest] = str(error)
                continue
            ready[digest] = docs
            states[digest] = f"verified_schema_{claims.schema_version}"
        return OfferCache(index, MappingProxyType(ready), MappingProxyType(states))

    def offer(
        self,
        worker: WorkerLane,
        pinned_digest: str | None,
    ) -> tuple[str, EnginePackageClaims, EnginePackageDescriptor | None]:
        """Choose at most the original index winner or the exact explicit pin."""
        if (
            self._index is None
            or not worker.allow_install
            or not on_demand_gates_pass()
        ):
            raise PackageUnavailableError(
                "pin_unavailable" if pinned_digest else "no_offer"
            )
        try:
            index = verify_engine_index(
                self._index.document, worker.trust, now=worker.now
            )
        except EngineIndexRefusedError as error:
            raise PackageUnavailableError(error.code) from error
        if pinned_digest is None:
            entry = installable_engine_packages(
                index, worker.host, channels=worker.channels
            ).get(worker.backend)
        else:
            entry = next(
                (
                    item
                    for item in index.claims.entries
                    if item.manifest_digest == pinned_digest
                ),
                None,
            )
        if entry is None or (entry.engine_id, entry.lane) != (
            worker.engine_id,
            worker.lane,
        ):
            raise PackageUnavailableError(
                "pin_unavailable" if pinned_digest else "no_offer"
            )
        digest = entry.manifest_digest
        docs = self._documents.get(digest)
        if docs is None:
            raise PackageUnavailableError(
                self.readiness.get(digest, "manifest_pending")
            )
        claims, descriptor = prove_offer(entry, docs, worker.trust, worker.now)
        return digest, claims, descriptor


@final
@dataclass(frozen=True)
class SelectedBuild:
    """An exact package and the pointer and pin seen during resolution."""

    digest: str
    claims: EnginePackageClaims
    descriptor: EnginePackageDescriptor | None
    source: Literal["active", "staged", "offered"]
    active_digest: str | None
    pin_revision: int
    pinned_digest: str | None


@final
@dataclass(frozen=True)
class WorkerLane:
    """Local worker inputs. The pinned slot includes unpin tombstones.

    The root is mandatory so offline replay never defaults to the user's store.
    Explicit pins can select a held generation without any current index.
    """

    node_id: NodeId
    engine_id: str
    lane: EngineLane
    host: EngineHost
    root: Path
    trust: RuntimeTrust
    now: int
    offers: OfferCache = field(default_factory=OfferCache)
    pin: EnginePackagePin | None = None
    channels: frozenset[EngineChannel] = frozenset({"stable"})
    allow_install: bool = False
    packaged: bool = False

    @property
    def backend(self) -> str:
        """Return the placement tag formed from this engine name and accelerator lane."""
        return f"{self.engine_id.partition('.')[2]}-{self.lane}"

    def resolve(self) -> SelectedBuild:
        """Choose the complete pin, otherwise the active build, then first use."""
        TypeAdapter(EngineId).validate_python(self.engine_id)
        TypeAdapter(EngineLane).validate_python(self.lane)
        if package_engine_of(self.backend) != self.engine_id.partition(".")[2]:
            raise PackageUnavailableError("reserved_backend")
        pin = self.pin
        if pin and (pin.node_id, pin.engine_id, pin.lane) != (
            self.node_id,
            self.engine_id,
            self.lane,
        ):
            raise PackageUnavailableError("pin_scope_mismatch")
        pinned = pin.pinned_build if pin else None
        try:
            if engine_packages_disabled():
                raise PackageUnavailableError("packages_disabled")
            directory = self.root / self.engine_id
            if directory.is_symlink() or (directory / self.lane).is_symlink():
                raise PackageUnavailableError("installation_damaged")
            # Use the same tag ownership, switch and active compatibility
            # checks as worker discovery. Never treat an unusable active
            # generation as permission to install another one.
            inventory = read_engine_package_inventory(
                root=self.root,
                skulk_version=self.host.skulk_version,
                python_version=self.host.python_version,
            )
            for issue in inventory.unusable:
                if (issue.engine_id, issue.lane) == (self.engine_id, self.lane):
                    raise PackageUnavailableError(issue.reason)
            active = inventory.active.get(self.backend)
            if active and active.claims.engine_id != self.engine_id:
                raise PackageUnavailableError("backend_tag_ambiguous")
            active_digest = active.digest if active else None
            digest = pinned or active_digest
            installed = active
            offer = None
            if digest is None:
                offer = self.offers.offer(self, None)
                digest = offer[0]
            if digest != active_digest:
                try:
                    installed = installed_engine_generation(
                        self.engine_id, self.lane, digest, root=self.root
                    )
                except EnginePackageRefusedError as error:
                    if error.code != "generation_missing":
                        raise
                    installed = None
            source: Literal["active", "staged", "offered"]
            if installed is None:
                digest, claims, descriptor = offer or self.offers.offer(self, pinned)
                source = "offered"
            else:
                # Match the installation contract: expiry forbids *new*
                # installs, but an intact held build survives it. Revocations
                # still apply to every file including the descriptor.
                installed = verify_installed_engine(installed.root, deep=True)
                claims = installed.claims
                if (
                    claims.engine_id,
                    claims.lane,
                    installed.digest,
                ) != (
                    self.engine_id,
                    self.lane,
                    digest,
                ):
                    raise PackageUnavailableError("installed_scope_mismatch")
                check_installed_build_not_revoked(installed, self.trust)
                raw = None
                if claims.descriptor is not None:
                    if claims.descriptor.sha256 in self.trust.revoked_artifacts:
                        raise PackageUnavailableError("artifact_revoked")
                    raw = (installed.root / "descriptor.json").read_bytes()
                descriptor = _descriptor(claims, raw)
                source = "active" if digest == active_digest else "staged"
        except EnginePackageRefusedError as error:
            raise PackageUnavailableError(error.code) from error
        except OSError as error:
            raise PackageUnavailableError("installation_damaged") from error
        refusal = engine_host_refusal(package_requirements(claims), self.host)
        if refusal:
            raise PackageUnavailableError(refusal.code)
        if self.packaged and claims.adapter.python_requires is not None:
            raise PackageUnavailableError("adapter_python_unsupported")
        assert digest is not None
        return SelectedBuild(
            digest,
            claims,
            descriptor,
            source,
            active_digest,
            pin.revision if pin else 0,
            pinned,
        )
