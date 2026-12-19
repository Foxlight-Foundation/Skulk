"""Single-worker replay of verified package selection and Skulk placement.

This module is not imported by the live master or worker. The offline caller
provides each reader's actual capability, trusted local catalog, selection,
pin, inventory, resources and clock. No fact or descriptor rides a command.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, final

from packaging.version import InvalidVersion, Version

from skulk.engines.artifact_facts import ArtifactSelection
from skulk.engines.compatibility import (
    evaluate_card_descriptor_compatibility,
    evaluate_profiled_card,
    model_primary_operation,
)
from skulk.engines.compatibility_profiles import (
    COMPATIBILITY_FEATURE,
    negotiate_profiled_operation,
    safe_profile_range,
)
from skulk.engines.descriptor import (
    EngineOptionsError,
    EnginePackageDescriptor,
    ModelCompatibilityVerdict,
    RuntimeTechnicalRequirements,
    canonical_options_digest,
    resolve_engine_options,
)
from skulk.engines.load_results import is_cacheable_incompatibility_code
from skulk.engines.offline_catalog import CatalogSnapshot
from skulk.engines.verified_offers import (
    PackageUnavailableError,
    SelectedBuild,
    WorkerLane,
)
from skulk.master.placement import (
    PlacementError,
    add_instance_to_placements,
    model_platform_backends,
    place_instance,
    require_instance_model_card_identity,
)
from skulk.provisioning.engine_packages import EngineHost
from skulk.shared.backends import package_engine_of
from skulk.shared.models.engine_memory_settings import engine_package_memory_settings
from skulk.shared.models.model_cards import authorized_model_card_digest
from skulk.shared.topology import Topology
from skulk.shared.types.commands import CreateInstance, PlaceInstance
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.engine_options import (
    ModelEngineOptionsMap,
    model_engine_options_for_backend,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import MemoryUsage, NodeNetworkInfo, NodeResources
from skulk.shared.types.worker.instances import Instance
from skulk.shared.types.worker.shards import ShardMetadata
from skulk.worker.runner.engine_package.request import resolve_parallel_streams


class ReplanRequiredError(ValueError):
    """Local inputs no longer agree with the authorized offline placement."""


@final
@dataclass(frozen=True)
class ReaderSet:
    """Complete reader roster, including API, master and management nodes."""

    members: frozenset[NodeId]
    capabilities: Mapping[NodeId, frozenset[str]]

    def check(self, node_id: NodeId, build: SelectedBuild) -> None:
        # A local simulation floor, not an assertion about a future release.
        # An explicit lower bound must exclude existing 2.6.0 dev readers.
        """Raise PackageUnavailableError if the build admits old hosts or a reader is missing."""
        if not safe_profile_range(build.claims.skulk_versions):
            raise PackageUnavailableError("unsafe_host_floor")
        if node_id not in self.members or any(
            COMPATIBILITY_FEATURE not in self.capabilities.get(member, frozenset())
            for member in self.members
        ):
            raise PackageUnavailableError("reader_unsupported")


@final
@dataclass(frozen=True)
class RuntimeFacts:
    """Measured host conditions beyond the manifest's host constraints."""

    driver: str | None = None
    instruction_sets: frozenset[str] = frozenset()
    device_memory_bytes: int | None = None
    unified_memory: bool = False

    def check(self, needs: RuntimeTechnicalRequirements) -> None:
        """Raise PackageUnavailableError for unmet or unverifiable runtime requirements."""
        if needs.requires_unified_memory and not self.unified_memory:
            raise PackageUnavailableError("unified_memory_required")
        if not set(needs.instruction_sets).issubset(self.instruction_sets):
            raise PackageUnavailableError("instruction_set_required")
        if needs.min_device_memory_bytes and (
            (self.device_memory_bytes or 0) < needs.min_device_memory_bytes
        ):
            raise PackageUnavailableError("device_memory_required")
        if needs.min_driver_version:
            try:
                if self.driver is None or Version(self.driver) < Version(
                    needs.min_driver_version
                ):
                    raise PackageUnavailableError("driver_required")
            except InvalidVersion as error:
                raise PackageUnavailableError("driver_unverified") from error


@final
@dataclass(frozen=True)
class Decision:
    """Exact binding for this operation, independent of installation progress."""

    node_id: NodeId
    backend: str
    build: str
    descriptor_sha256: str | None
    overhead_bytes: int
    pin_revision: int
    pinned_digest: str | None
    operation: str
    card_sha256: str
    selection_sha256: str | None
    evidence_sha256: str | None
    options_sha256: str
    host: EngineHost
    runtime: RuntimeFacts
    hardware_classes: frozenset[str]
    requested_context_tokens: int | None
    architecture: str | None
    parallel_streams: int
    drafting: bool
    profiled: bool


@final
@dataclass(frozen=True)
class Preview:
    """Package assessment before ordinary placement and memory admission."""

    decision: Decision | None = None
    verdict: ModelCompatibilityVerdict | None = None
    source: Literal["active", "staged", "offered"] | None = None
    active_digest: str | None = None
    evidence_reason: str | None = None
    unavailable: str | None = None

    @property
    def eligible(self) -> bool:
        """Return whether this preview may proceed to placement and local admission."""
        return self.verdict is not None and self.verdict.result != "incompatible"


@final
@dataclass(frozen=True)
class OfflinePlan:
    """Local sidecar for replay. A built-in fallback has no package authority."""

    preview: Preview
    shard: ShardMetadata
    instance: Instance


@final
@dataclass(frozen=True)
class OfflineRefusal:
    """Only a verified worker result for this exact load can exclude a profile."""

    decision: Decision
    context_token_limit: int | None
    code: str

    def applies_to(self, decision: Decision) -> bool:
        """Match a cacheable refusal only against its exact profiled decision."""
        return (
            decision.profiled
            and decision.selection_sha256 is not None
            and self.decision == decision
            and is_cacheable_incompatibility_code(self.code)
        )


@final
@dataclass(frozen=True)
class OfflinePlacement:
    """Evaluate one lane on one worker, optionally alongside its built-ins."""

    worker: WorkerLane
    catalog: CatalogSnapshot
    selection: ArtifactSelection | None
    command: PlaceInstance
    resources: NodeResources
    memory: MemoryUsage
    network: NodeNetworkInfo
    readers: ReaderSet | None = None
    runtime: RuntimeFacts = RuntimeFacts()
    model_options: ModelEngineOptionsMap | None = None
    refusals: tuple[OfflineRefusal, ...] = ()
    model_engine_orders: Mapping[ModelId, Sequence[str]] | None = None

    def _evaluate(self) -> tuple[Preview, EnginePackageDescriptor | None]:
        card = self.command.model_card
        authorized = self.catalog.authorize(card, self.selection)
        if self.resources.participation != "full":
            return Preview(unavailable="worker_participation_required"), None
        operation = model_primary_operation(card)
        if operation is None:
            return Preview(unavailable="operation_unsupported"), None
        try:
            build = self.worker.resolve()
            descriptor = build.descriptor
            profile = None
            serving = None
            if descriptor is None:
                if operation != "chat":
                    raise PackageUnavailableError("operation_unsupported")
                legacy = self.resources.model_copy(
                    update={
                        "backends": frozenset({self.worker.backend}),
                        "engine_packages": (),
                        "engine_builds": {self.worker.backend: build.digest},
                    }
                )
                if self.worker.backend not in model_platform_backends(card, legacy):
                    raise PackageUnavailableError("legacy_route_absent")
                verdict = ModelCompatibilityVerdict("unknown", "legacy_schema_1")
            else:
                negotiated = negotiate_profiled_operation(descriptor, operation)
                serving = negotiated.serving_descriptor
                if serving is None:
                    raise PackageUnavailableError(
                        negotiated.negotiated.refusal_code or "operation_unsupported"
                    )
                self.runtime.check(descriptor.runtime_requirements)
                profile = negotiated.profile
                if profile is None:
                    verdict = evaluate_card_descriptor_compatibility(
                        card, descriptor, operation=operation
                    )
                else:
                    if self.readers is None:
                        raise PackageUnavailableError("reader_unsupported")
                    self.readers.check(self.worker.node_id, build)
                    verdict = evaluate_profiled_card(
                        card, serving, operation, profile, authorized.evidence
                    )
                    # The old planner otherwise re-infers architecture from
                    # family and component absence from partial card lists.
                    # Both are already checked above for this exact card.
                    # Keep this operation-only view local to place_instance.
                    serving = serving.model_copy(
                        update={
                            "operations": {operation: serving.operations[operation]},
                            "allow_unlisted_architectures": True,
                            "required_components": (),
                        }
                    )
            options = resolve_engine_options(
                descriptor,
                model_options=model_engine_options_for_backend(
                    self.model_options, card.model_id, self.worker.backend
                ),
                launch_overrides=self.command.engine_options,
            )
        except PackageUnavailableError as error:
            return Preview(unavailable=str(error)), None
        except EngineOptionsError as error:
            return Preview(unavailable=error.code), None
        pin = build.claims.descriptor
        decision = Decision(
            node_id=self.worker.node_id,
            backend=self.worker.backend,
            build=build.digest,
            descriptor_sha256=pin.sha256 if pin else None,
            overhead_bytes=build.claims.conservative_overhead_bytes,
            pin_revision=build.pin_revision,
            pinned_digest=build.pinned_digest,
            operation=operation,
            card_sha256=authorized.card_sha256,
            selection_sha256=authorized.selection_sha256,
            evidence_sha256=authorized.evidence.evidence_sha256 if profile else None,
            options_sha256=options.options_digest,
            host=self.worker.host,
            runtime=self.runtime,
            hardware_classes=self.resources.hardware_classes,
            requested_context_tokens=self.command.requested_context_tokens,
            architecture=self.resources.architecture,
            parallel_streams=resolve_parallel_streams(serving),
            drafting=build.claims.drafting,
            profiled=profile is not None,
        )
        preview = Preview(
            decision,
            verdict,
            build.source,
            build.active_digest,
            authorized.evidence.reason_code if profile else None,
        )
        refused_limits = {
            result.context_token_limit
            for result in self.refusals
            if result.applies_to(decision)
        }
        if preview.eligible and refused_limits:
            # Compare the actual admitted context. The requested setting
            # alone does not capture the host's current memory ceiling.
            try:
                admission = self._admit(preview, serving, explicit=True)
            except PlacementError:
                # Ordinary admission still applies, independently of the
                # remembered result. Never turn an OOM into a model veto.
                return preview, serving
            if admission.instance.context_token_limit in refused_limits:
                refusal = ModelCompatibilityVerdict(
                    "incompatible",
                    "unsupported_model",
                    "worker refused this exact load",
                )
                return replace(preview, verdict=refusal), None
        return preview, serving

    def preview(self) -> Preview:
        """Resolve current worker inputs without installing or loading anything."""
        return self._evaluate()[0]

    def _resources(self, preview: Preview, explicit: bool) -> NodeResources:
        """Project verified evidence and built-ins only. Discard stale reports."""
        base = self.resources
        tags = {
            tag
            for tag in base.backends
            if not explicit and package_engine_of(tag) is None
        }
        pending = set(base.on_demand_backends) & tags
        installed = {
            key: value for key, value in base.engine_builds.items() if key in tags
        }
        offers = {
            key: value
            for key, value in base.installable_engine_builds.items()
            if key in tags
        }
        settings = dict(base.engine_memory_settings)
        decision = preview.decision
        if decision and preview.eligible:
            tag = decision.backend
            tags.add(tag)
            if preview.source == "active":
                installed[tag] = decision.build
            else:
                pending.add(tag)
                offers[tag] = decision.build
            settings[tag] = engine_package_memory_settings(decision.overhead_bytes)
        return base.model_copy(
            update={
                "backends": frozenset(tags),
                "on_demand_backends": frozenset(pending),
                "engine_builds": installed,
                "installable_engine_builds": offers,
                "engine_memory_settings": settings,
                "engine_packages": tuple(
                    package.model_copy(update={"descriptor": None})
                    for package in base.engine_packages
                    # Current live results lack the independent selection
                    # digest. Only exact offline evidence may veto a profile.
                    if package.unsupported_models
                    and not (decision and decision.profiled)
                ),
            }
        )

    def place(
        self,
        previous: Preview | None = None,
        *,
        explicit: bool = False,
        exact: Instance | None = None,
    ) -> OfflinePlan:
        """Run the real single-host planner, retaining its ordinary admission gates."""
        explicit = explicit or exact is not None
        preview, serving = self._evaluate()
        if previous is not None and previous != preview:
            raise ReplanRequiredError("preview_changed")
        if explicit and not preview.eligible:
            reason = preview.verdict.reason_code if preview.verdict else None
            raise PackageUnavailableError(
                preview.unavailable or reason or "package_unavailable"
            )
        return self._admit(preview, serving, explicit=explicit, exact=exact)

    def _admit(
        self,
        preview: Preview,
        serving: EnginePackageDescriptor | None,
        *,
        explicit: bool,
        exact: Instance | None = None,
    ) -> OfflinePlan:
        """Run automatic placement and validate an exact request against that scope."""
        node = self.worker.node_id
        topology = Topology()
        topology.add_node(node)
        decision = preview.decision
        descriptors = (
            {decision.build: serving}
            if preview.eligible and decision and serving
            else {}
        )
        resources = {node: self._resources(preview, explicit)}
        observed = (
            {node: Memory.from_bytes(self.runtime.device_memory_bytes)}
            if self.runtime.device_memory_bytes is not None
            else None
        )
        shared = observed if self.runtime.unified_memory else None
        vram = None if self.runtime.unified_memory else observed
        unified = {node} if self.runtime.unified_memory else set[NodeId]()
        placements = place_instance(
            self.command,
            topology,
            {},
            {node: self.memory},
            {node: self.network},
            node_resources=resources,
            model_engine_orders=self.model_engine_orders,
            model_engine_options=self.model_options,
            engine_descriptors=descriptors,
            node_vram=vram,
            shared_gpu_memory=shared,
            unified_memory_gpu_nodes=unified,
        )
        (instance,) = placements.values()
        (expected,) = instance.shard_assignments.runner_to_shard.values()
        if explicit:
            assert decision is not None
            candidate = exact if exact is not None else instance
            require_instance_model_card_identity(candidate, self.command.model_card)
            assignments = candidate.shard_assignments
            if (
                set(assignments.node_to_runner) != {node}
                or set(assignments.runner_to_shard)
                != {assignments.node_to_runner[node]}
                or type(candidate) is not type(instance)
                or candidate.system_role != self.command.system_role
                or candidate.context_token_limit != instance.context_token_limit
            ):
                raise ReplanRequiredError("exact_placement_scope_changed")
            # The live CreateInstance path may retain an earlier digest
            # when a pin is absent. A new authorization must be exact.
            supplied = assignments.runner_to_shard[assignments.node_to_runner[node]]
            self._check_shard(supplied, decision)
            if (
                supplied.model_copy(update={"model_card": expected.model_card})
                != expected
            ):
                raise ReplanRequiredError("exact_shard_changed")
            validated = add_instance_to_placements(
                CreateInstance(instance=candidate),
                topology,
                {},
                {node: self.memory},
                node_resources=resources,
                model_engine_orders=self.model_engine_orders,
                model_engine_options=self.model_options,
                engine_options=self.command.engine_options,
                engine_descriptors=descriptors,
                node_vram=vram,
                shared_gpu_memory=shared,
                unified_memory_gpu_nodes=unified,
            )
            instance = validated[candidate.instance_id]
        (shard,) = instance.shard_assignments.runner_to_shard.values()
        if shard.resolved_backend == self.worker.backend:
            if not decision or not preview.eligible:
                raise ReplanRequiredError("unexpected_package")
            self._check_shard(shard, decision)
        elif explicit or (
            shard.resolved_backend and package_engine_of(shard.resolved_backend)
        ):
            raise ReplanRequiredError("backend_changed")
        return OfflinePlan(preview, shard, instance)

    @staticmethod
    def _check_shard(shard: ShardMetadata, decision: Decision) -> None:
        if (
            shard.resolved_backend != decision.backend
            or shard.resolved_engine_build != decision.build
            or authorized_model_card_digest(shard.model_card) != decision.card_sha256
            or canonical_options_digest(shard.engine_options) != decision.options_sha256
            or (
                shard.engine_options_digest != decision.options_sha256
                and (
                    decision.descriptor_sha256 is not None
                    or shard.engine_options_digest is not None
                )
            )
            or shard.memory_settings
            != engine_package_memory_settings(decision.overhead_bytes)
        ):
            raise ReplanRequiredError("shard_changed")

    def revalidate(self, plan: OfflinePlan) -> Literal["stage", "activate", "load"]:
        """Rebuild authority locally before every transition, without executing it.

        Only progress toward the chosen digest is expected. A pinned build can
        replace the former active pointer, but no third build may intervene.
        """
        prior = plan.preview
        if not prior.eligible or prior.decision is None:
            raise ReplanRequiredError("no_package_authority")
        try:
            self._check_shard(plan.shard, prior.decision)
            fresh = self.place(exact=plan.instance)
        except (EngineOptionsError, PlacementError, ValueError) as error:
            raise ReplanRequiredError(str(error)) from error
        current = fresh.preview
        if (
            current.decision != prior.decision
            or current.verdict != prior.verdict
            or fresh.instance.context_token_limit != plan.instance.context_token_limit
            # The card was compared separately ignoring only its snapshot.
            # Check all other stamped fields including rank, layers and dialect.
            or fresh.shard.model_copy(update={"model_card": plan.shard.model_card})
            != plan.shard
            or current.active_digest not in {prior.active_digest, prior.decision.build}
            or (prior.source == "active" and current.source != "active")
            or (prior.source == "staged" and current.source == "offered")
        ):
            raise ReplanRequiredError("worker_inputs_changed")
        if current.source == "offered":
            return "stage"
        if current.source == "staged":
            return "activate"
        return "load"
