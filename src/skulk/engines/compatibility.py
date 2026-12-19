"""Broad package-descriptor model matching, artifact facts, and optional ``inspect``.

This module implements the broad compatibility rules (``BC1``–``BC6``, ``CM1``–``CM3``):

* Compatibility is decided from generic verified artifact facts (container format,
  architecture, encoding/quantization, structural properties, present components)
  and the signed Schema 2 ``descriptor.json`` bound to an exact package build digest.
* Model repository names and curated engine-support matrices are never required to
  match a Schema 2 descriptor: derivatives, fine-tunes, merges and re-quantizations
  match automatically when their technical artifact properties fit.
* Missing, stale, differently scoped, or failed qualification records never veto a
  compatible model, encoding, operation, or device.
* Unknown compatibility (e.g. an unlisted architecture on a general format loader with
  ``allow_unlisted_architectures=True``) is never excluded; when model files are
  present and the package declares ``inspect.supported=True``, a bounded metadata-only
  ``inspect`` call may refine it, and any timeout degrades back to ``unknown``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, Literal, final

from pydantic import JsonValue

from skulk.engines.adapter import (
    AdapterFailedError,
    AdapterRefusedError,
    AdapterSession,
)
from skulk.engines.artifact_facts import ArtifactEvidence
from skulk.engines.compatibility_profiles import (
    CompatibilityProfile,
    negotiate_profiled_operation,
)
from skulk.engines.descriptor import (
    DEFAULT_HOST_OPERATIONS,
    CompatibilityResult,
    EnginePackageDescriptor,
    HostOperationSpec,
    ModelCompatibilityVerdict,
    classify_model_compatibility,
    parse_engine_descriptor,
)
from skulk.engines.launch import (
    ENGINE_STATE_DIR,
    AdapterLaunch,
    adapter_session,
    engine_state_directory,
    plan_adapter_launch,
)
from skulk.engines.protocol import ModelIdentity
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.provisioning.engine_install import InstalledEngine
from skulk.shared.backends import package_engine_of
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    card_serves_embeddings,
    card_serves_speech,
    registry_supported_backends_for_node,
)
from skulk.shared.types.profiling import NodeResources

_TOKENIZER_FILENAMES: Final[frozenset[str]] = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "spiece.model",
        "sentencepiece.bpe.model",
        "tekken.json",
    }
)
_STRATA_MANIFEST_FILENAMES: Final[frozenset[str]] = frozenset(
    {
        "model.strata.json",
        "strata.json",
        "strata_manifest.json",
        "strata.manifest.json",
    }
)


@final
@dataclass(frozen=True)
class ModelArtifactFacts:
    """Generic verified artifact facts extracted from a ``ModelCard``.

    Every field comes from structural card/artifact metadata rather than
    hardcoded model repository names.
    """

    artifact_format: str | None
    architecture: str | None
    encoding: str | None
    structural_features: frozenset[str]
    available_components: frozenset[str] | None
    artifact_identity: str


def model_artifact_identity(card: ModelCard) -> str:
    """Return an exact immutable fingerprint for one model card's artifact bytes.

    Two cards sharing the same ``model_id`` alias (for example after an upstream
    revision update, a different selected GGUF quant, or changed bundle digests)
    produce distinct identities so scoped negative results never poison updated
    artifacts behind the same alias.
    """
    bundle = card.artifact_bundle
    bundle_files: list[JsonValue] | None = (
        [
            [item.path, item.size_bytes, item.object_id]
            for item in sorted(bundle.files, key=lambda entry: entry.path)
        ]
        if bundle is not None
        else None
    )
    payload: dict[str, JsonValue] = {
        "model_id": str(card.model_id),
        "source_repository": (
            str(card.source_repository) if card.source_repository is not None else None
        ),
        "source_revision": card.source_revision,
        "gguf_file": card.gguf_file,
        "quantization": card.quantization,
        "storage_size_bytes": card.storage_size.in_bytes,
        "registry_card_id": card.registry_card_id,
        "bundle_id": bundle.bundle_id if bundle is not None else None,
        "bundle_files": bundle_files,
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def model_primary_operation(card: ModelCard) -> str | None:
    """Map a model card's primary serving task to a descriptor operation name.

    Extra intrinsic capabilities on a chat card (such as ``vision`` or
    ``tooling`` metadata) do not prevent a text-capable package from serving an
    ordinary ``chat`` operation.
    """
    if card.music is not None:
        return "music"
    if card.separation is not None:
        return "separation"
    if card.image is not None:
        return "image"
    if card.video is not None:
        return "video"
    if card_serves_speech(card):
        return "speech"
    if card_serves_embeddings(card) and ModelTask.TextGeneration not in card.tasks:
        return "embeddings"
    if ModelTask.TextGeneration in card.tasks:
        return "chat"
    return None


def _extract_artifact_format(card: ModelCard) -> str | None:
    if card.registry_artifact_format:
        return card.registry_artifact_format.strip().lower()
    if card.gguf_file:
        return "gguf"
    if card.artifact_bundle is not None:
        names = [PurePosixPath(item.path).name.lower() for item in card.artifact_bundle.files]
        if any(name.endswith(".gguf") for name in names):
            return "gguf"
        if any(
            name.endswith((".strata", ".strata.json"))
            or name in _STRATA_MANIFEST_FILENAMES
            for name in names
        ):
            return "strata_pack"
        if any(name.endswith(".safetensors") for name in names):
            return "safetensors"
    if (
        ModelTask.TextGeneration in card.tasks
        and card.music is None
        and card.separation is None
        and card.image is None
        and card.video is None
        and not card_serves_speech(card)
    ):
        return "safetensors"
    return None


def _extract_architecture(card: ModelCard) -> str | None:
    if card.registry_gguf_metadata is not None:
        header_arch = card.registry_gguf_metadata.header.architecture.strip()
        if header_arch and not header_arch.lower().startswith("unknown:"):
            return header_arch
    if card.registry_architecture is not None:
        reg_arch = card.registry_architecture.strip()
        if reg_arch and not reg_arch.lower().startswith("unknown:"):
            return reg_arch
    family = card.family.strip()
    if family and not family.lower().startswith("unknown:"):
        return family.lower().replace("-", "_").replace(".", "_")
    return None


def _extract_encoding(card: ModelCard) -> str | None:
    raw = card.quantization.strip()
    return raw.lower() if raw else None


def _extract_structural_features(
    card: ModelCard, extra: AbstractSet[str] = frozenset()
) -> frozenset[str]:
    features = {item.strip().lower() for item in extra if item.strip()}
    if card.artifact_bundle is not None:
        for item in card.artifact_bundle.files:
            name = PurePosixPath(item.path).name.lower()
            if name in _STRATA_MANIFEST_FILENAMES or name.endswith(".strata.json"):
                features.add("strata_model_manifest")
    return frozenset(features)


def _extract_available_components(
    card: ModelCard,
    artifact_format: str | None,
    override: AbstractSet[str] | None = None,
) -> frozenset[str] | None:
    if override is not None:
        return frozenset(item.strip().lower() for item in override if item.strip())
    if card.artifact_bundle is not None:
        found: set[str] = set()
        for item in card.artifact_bundle.files:
            name = PurePosixPath(item.path).name.lower()
            if name in _TOKENIZER_FILENAMES or name.endswith(".gguf"):
                found.add("tokenizer")
            if name == "config.json":
                found.add("config")
        return frozenset(found)
    if card.components:
        found = {
            component.component_name.strip().lower()
            for component in card.components
            if component.component_name.strip()
        }
        if any("tokenizer" in name for name in found):
            found.add("tokenizer")
        return frozenset(found)
    incomplete_tokenizer = any(
        claim.scope == "artifact"
        and claim.status == "incomplete"
        and "tokenizer" in claim.capability_id.lower()
        for claim in card.registry_capability_claims
    )
    if incomplete_tokenizer:
        return frozenset()
    if artifact_format == "gguf":
        return frozenset({"tokenizer"})
    if (
        ModelTask.TextGeneration in card.tasks
        or ModelTask.TextEmbedding in card.tasks
    ):
        return frozenset({"tokenizer"})
    return None


def extract_model_artifact_facts(
    card: ModelCard,
    *,
    extra_structural_features: AbstractSet[str] = frozenset(),
    available_components: AbstractSet[str] | None = None,
) -> ModelArtifactFacts:
    """Derive generic verified artifact facts from ``card`` without model allowlists."""
    artifact_format = _extract_artifact_format(card)
    return ModelArtifactFacts(
        artifact_format=artifact_format,
        architecture=_extract_architecture(card),
        encoding=_extract_encoding(card),
        structural_features=_extract_structural_features(
            card, extra_structural_features
        ),
        available_components=_extract_available_components(
            card, artifact_format, available_components
        ),
        artifact_identity=model_artifact_identity(card),
    )


def node_conditions_fingerprint(
    *,
    platform: str | None = None,
    lane: str | None = None,
    architecture: str | None = None,
    hardware_classes: AbstractSet[str] = frozenset(),
) -> str:
    """Canonical bounded fingerprint of relevant node execution conditions."""
    from skulk.shared.profile_readers import stable_class

    hw_list: list[JsonValue] = [
        stable_class(item).lower() for item in sorted(hardware_classes) if item
    ]
    payload: dict[str, JsonValue] = {
        "platform": platform.lower() if platform else None,
        "lane": lane.lower() if lane else None,
        "architecture": architecture.lower() if architecture else None,
        "hardware_classes": hw_list,
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest()[:32]


def node_conditions_for_backend(
    resources: NodeResources, backend_tag: str
) -> str:
    """Compute relevant node conditions for one backend lane on ``resources``."""
    lane = backend_tag.rsplit("-", 1)[-1] if "-" in backend_tag else None
    return node_conditions_fingerprint(
        lane=lane,
        architecture=resources.architecture,
        hardware_classes=resources.hardware_classes,
    )


def node_descriptors_by_build(
    resources: NodeResources,
    explicit: Mapping[str, EnginePackageDescriptor] | None = None,
) -> dict[str, EnginePackageDescriptor]:
    """Return verified Schema 2 descriptors keyed strictly by exact build digest.

    A descriptor on newer build B is bound exclusively to build B's digest and
    can never be attributed to older build A (``CM3``).
    """
    descriptors: dict[str, EnginePackageDescriptor] = {}
    for package in resources.engine_packages:
        if (
            package.status in ("active", "offered")
            and package.build is not None
            and package.descriptor is not None
        ):
            descriptors[package.build] = parse_engine_descriptor(
                canonical_json(package.descriptor)
            )
    if explicit:
        descriptors.update(explicit)
    return descriptors


def selected_package_build_for_tag(
    resources: NodeResources, backend_tag: str
) -> str | None:
    """Return the exact manifest digest selected for ``backend_tag`` on ``resources``."""
    return resources.engine_builds.get(backend_tag) or (
        resources.installable_engine_builds.get(backend_tag)
        if backend_tag in resources.on_demand_backends
        else None
    )


def evaluate_profiled_card(
    card: ModelCard,
    serving: EnginePackageDescriptor,
    operation: str,
    profile: CompatibilityProfile,
    evidence: ArtifactEvidence,
) -> ModelCompatibilityVerdict:
    """Combine hard descriptor limits and the independent profile verdict.

    Only bound observations establish architecture and component status.
    A task default or a partial file list cannot establish absence. Evaluate
    both checks before returning unknown so contradictions always win.
    """
    facts = dict(evidence.facts)
    if card.registry_artifact_format:
        facts["format"] = card.registry_artifact_format
    outcome = profile.evaluate(facts)
    if outcome.result == "incompatible":
        return outcome
    architecture = facts.get("architecture")
    components = frozenset(serving.required_components)
    if any(facts.get(key) == "absent" for key in components):
        return ModelCompatibilityVerdict("incompatible", "missing_required_component")
    legacy = extract_model_artifact_facts(card)
    broad = classify_model_compatibility(
        serving,
        operation=operation,
        artifact_format=card.registry_artifact_format,
        architecture=architecture if isinstance(architecture, str) else None,
        encoding=legacy.encoding,
        structural_features=legacy.structural_features,
        available_components=components
        if all(facts.get(key) == "present" for key in components)
        else None,
    )
    if broad.result == "incompatible":
        return broad
    if outcome.result == "unknown":
        return outcome
    if broad.result == "unknown":
        return broad
    if serving.structural_requirements or serving.excluded_structural_features:
        # V1 does not prove an exhaustive inventory of structure. A filename
        # alone cannot promote a route to confirmed compatibility.
        return ModelCompatibilityVerdict(
            "unknown", "structural_requirements_unverified"
        )
    if legacy.encoding is None and (serving.encodings or serving.excluded_encodings):
        return ModelCompatibilityVerdict("unknown", "encoding_unverified")
    return outcome


def evaluate_card_descriptor_compatibility(
    card: ModelCard,
    descriptor: EnginePackageDescriptor,
    *,
    operation: str | None = None,
    extra_structural_features: AbstractSet[str] = frozenset(),
    available_components: AbstractSet[str] | None = None,
    host_operations: Mapping[str, HostOperationSpec] = DEFAULT_HOST_OPERATIONS,
) -> ModelCompatibilityVerdict:
    """Classify one ``ModelCard`` against one build's Schema 2 ``descriptor``."""
    resolved_op = operation if operation is not None else model_primary_operation(card)
    if resolved_op is None:
        return ModelCompatibilityVerdict(
            result="incompatible",
            reason_code="operation_unsupported",
            detail="model card declares no operation served by engine packages",
        )
    negotiated = negotiate_profiled_operation(
        descriptor, resolved_op, host_operations=host_operations
    )
    if not negotiated.negotiated.supported:
        return ModelCompatibilityVerdict(
            "incompatible",
            negotiated.negotiated.refusal_code or "operation_unsupported",
            negotiated.negotiated.reason or "",
        )
    if negotiated.profile and negotiated.serving_descriptor:
        from skulk.engines.profile_authority import (
            SelectionUnavailableError,
            authorized_selection,
        )

        try:
            _, evidence = authorized_selection(card)
        except SelectionUnavailableError as error:
            # The current signed envelope alone can rule a format out. Lack of
            # an exact selection cannot turn that negative into a possible load.
            verdict = classify_model_compatibility(
                negotiated.serving_descriptor,
                operation=resolved_op,
                artifact_format=error.artifact_format,
                architecture=None,
                host_operations=host_operations,
            )
            if verdict.reason_code == "artifact_format_unsupported":
                return verdict
            return ModelCompatibilityVerdict("unknown", "profile_selection_unavailable")
        except (OSError, ValueError):
            return ModelCompatibilityVerdict("unknown", "profile_selection_unavailable")
        return evaluate_profiled_card(
            card,
            negotiated.serving_descriptor,
            resolved_op,
            negotiated.profile,
            evidence,
        )
    facts = extract_model_artifact_facts(
        card,
        extra_structural_features=extra_structural_features,
        available_components=available_components,
    )
    return classify_model_compatibility(
        descriptor,
        artifact_format=facts.artifact_format,
        architecture=facts.architecture,
        encoding=facts.encoding,
        structural_features=facts.structural_features,
        available_components=facts.available_components,
        operation=resolved_op,
        host_operations=host_operations,
    )


@final
@dataclass(frozen=True)
class PackageCompatibilityAssessment:
    """Separated compatibility, uncertainty, readiness and qualification view (BC1–BC5).

    ``qualification`` is strictly observational and never gates eligibility.
    """

    backend_tag: str
    build_digest: str | None
    compatibility: CompatibilityResult
    reason_code: str | None
    detail: str
    readiness: Literal["ready", "on_demand", "unavailable"]
    qualification: Literal["qualified", "unqualified", "not_applicable"]
    inspect_available: bool


def assess_model_package_compatibility(
    card: ModelCard,
    resources: NodeResources,
    *,
    operation: str | None = None,
    engine_descriptors: Mapping[str, EnginePackageDescriptor] | None = None,
) -> tuple[PackageCompatibilityAssessment, ...]:
    """Assess every packaged backend lane advertised by ``resources`` for ``card``."""
    descriptors = node_descriptors_by_build(resources, engine_descriptors)
    qualified_backends = registry_supported_backends_for_node(
        card,
        node_backends=resources.backends,
        engine_builds=resources.engine_builds,
        hardware_classes=resources.hardware_classes,
    )
    assessments: list[PackageCompatibilityAssessment] = []
    for tag in sorted(resources.backends):
        if package_engine_of(tag) is None:
            continue
        build = selected_package_build_for_tag(resources, tag)
        readiness: Literal["ready", "on_demand", "unavailable"] = (
            "unavailable"
            if build is None
            else ("on_demand" if tag in resources.on_demand_backends else "ready")
        )
        qualification: Literal["qualified", "unqualified", "not_applicable"] = (
            "qualified"
            if tag in qualified_backends
            else ("unqualified" if card.registry_card_id is not None else "not_applicable")
        )
        descriptor = descriptors.get(build) if build is not None else None
        if descriptor is None:
            assessments.append(
                PackageCompatibilityAssessment(
                    backend_tag=tag,
                    build_digest=build,
                    compatibility="unknown",
                    reason_code="descriptor_absent",
                    detail="package build has no Schema 2 descriptor",
                    readiness=readiness,
                    qualification=qualification,
                    inspect_available=False,
                )
            )
            continue
        verdict = evaluate_card_descriptor_compatibility(
            card, descriptor, operation=operation
        )
        assessments.append(
            PackageCompatibilityAssessment(
                backend_tag=tag,
                build_digest=build,
                compatibility=verdict.result,
                reason_code=verdict.reason_code,
                detail=verdict.detail,
                readiness=(
                    "unavailable"
                    if verdict.reason_code == "profile_selection_unavailable"
                    else readiness
                ),
                qualification=qualification,
                inspect_available=descriptor.inspect.supported,
            )
        )
    return tuple(assessments)


def inspect_installed_engine_model(
    installed: InstalledEngine,
    *,
    model: ModelIdentity,
    options: Mapping[str, JsonValue] | None = None,
    state_root: Path = ENGINE_STATE_DIR,
    state_directory: Path | None = None,
    session_factory: Callable[[AdapterLaunch], AbstractContextManager[AdapterSession]]
    | None = None,
) -> ModelCompatibilityVerdict:
    """Run optional bounded metadata-only ``inspect`` when files are present (CM3).

    * If the package does not declare ``inspect.supported=True``, returns ``unknown``
      without launching an adapter.
    * If the model directory does not exist on disk yet, returns ``unknown`` without
      launching an adapter.
    * If ``inspect`` times out or the adapter fails transiently, returns ``unknown``
      and never fabricates ``incompatible``.
    """
    descriptor = installed.descriptor
    if descriptor is None or not descriptor.inspect.supported:
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code="inspect_unsupported",
            detail="package descriptor does not declare metadata-only inspect support",
        )
    from skulk.engines.compatibility_profiles import has_profile_requirement

    if has_profile_requirement(descriptor):
        return ModelCompatibilityVerdict("unknown", "profile_authorization_required")
    if not Path(model.directory).is_dir():
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code="model_files_absent",
            detail="local model files are not staged yet for metadata inspection",
        )
    workdir = (
        state_directory
        if state_directory is not None
        else engine_state_directory(installed.digest, root=state_root) / "inspect"
    )
    launch = plan_adapter_launch(installed, state_directory=workdir)
    open_session = session_factory if session_factory is not None else adapter_session
    try:
        with open_session(launch) as session:
            if (session.version or 1) < 2:
                return ModelCompatibilityVerdict(
                    result="unknown",
                    reason_code="inspect_unsupported",
                    detail="adapter negotiated control protocol 1 without inspect",
                )
            response = session.inspect(
                model=model,
                options=options,
                deadline_seconds=float(descriptor.inspect.timeout_seconds),
            )
    except AdapterRefusedError as refused:
        if refused.code == "unsupported_model":
            return ModelCompatibilityVerdict(
                result="incompatible",
                reason_code=refused.code,
                detail=refused.reason,
            )
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code=refused.code,
            detail=refused.reason,
        )
    except AdapterFailedError as failed:
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code=(
                "inspect_timeout" if failed.reason == "timeout" else "inspect_failed"
            ),
            detail=str(failed),
        )
    return ModelCompatibilityVerdict(
        result=response.result,
        reason_code=response.reason_code,
        detail=response.detail,
    )
