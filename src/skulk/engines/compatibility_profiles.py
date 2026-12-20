"""Compatibility profiles for Schema 2 package operations.

The profile verdict concerns only technical predicates. Existing operation,
format, runtime, authorization and resource checks remain independent.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Self, TypedDict, cast, final

from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from skulk.engines.artifact_facts import FactValue, validate_fact
from skulk.engines.descriptor import (
    DEFAULT_HOST_OPERATIONS,
    MAX_EXTENSIONS_BYTES,
    EnginePackageDescriptor,
    HostOperationSpec,
    ModelCompatibilityVerdict,
    NegotiatedOperation,
    OperationDescriptor,
    negotiate_operation,
    parse_engine_descriptor,
)
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.shared.types.node_facts import NodeFacts

COMPATIBILITY_FEATURE: Final = "foxlight.compatibility_v1"
_RESERVED_PREFIX: Final = "foxlight.compatibility_"


class _Wire(BaseModel):
    """Strict objects accepted inside a signed compatibility extension."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


@final
class _Predicate(_Wire):
    """One comparison over a closed set of artifact fields and scalar types."""

    field: str = Field(
        description="Technical property from the closed artifact vocabulary."
    )
    op: Literal["eq", "in", "gte", "lte"] = Field(
        description="Equality, set membership, or an inclusive integer bound."
    )
    value: (
        FactValue | Annotated[tuple[FactValue, ...], Field(min_length=1, max_length=16)]
    ) = Field(
        description="Scalar operand or a list of distinct members for the in operator."
    )

    @model_validator(mode="after")
    def validate_comparison(self) -> Self:
        """Require scalar comparisons or a distinct, homogeneous membership set."""
        if isinstance(self.value, tuple):
            if self.op != "in" or len(set(self.value)) != len(self.value):
                raise ValueError("expected unique membership values for 'in'")
            for item in self.value:
                validate_fact(self.field, item)
        else:
            if self.op == "in":
                raise ValueError("expected an array for 'in'")
            validate_fact(self.field, self.value)
            if self.op in {"gte", "lte"} and type(self.value) is not int:
                raise ValueError("range comparisons require an integer field")
        return self

    def matches(self, actual: FactValue) -> bool:
        """Compare a known, validated observation to this condition."""
        if isinstance(self.value, tuple):
            return actual in self.value
        if self.op == "eq":
            return actual == self.value
        assert isinstance(actual, int) and isinstance(self.value, int)
        return actual >= self.value if self.op == "gte" else actual <= self.value


@final
class _Alternative(_Wire):
    """Every predicate in this alternative must hold."""

    all: tuple[_Predicate, ...] = Field(
        min_length=1,
        max_length=32,
        description="Predicates that one artifact must satisfy together.",
    )

    @model_validator(mode="after")
    def distinct(self) -> Self:
        """Ignore membership order when comparing predicates in one alternative."""
        keys = {
            (
                condition.field,
                condition.op,
                frozenset(condition.value)
                if isinstance(condition.value, tuple)
                else condition.value,
            )
            for condition in self.all
        }
        if len(keys) != len(self.all):
            raise ValueError("duplicate condition")
        return self


@final
class CompatibilityProfile(_Wire):
    """A validated, immutable set of alternative technical requirements."""

    schema_version: int = Field(
        ge=1, le=1, description="Version of the operation compatibility rules."
    )
    profiles: tuple[_Alternative, ...] = Field(
        min_length=1,
        max_length=16,
        description="Alternative sets of requirements. One complete match is sufficient.",
    )
    requires_inspection: bool = Field(
        default=False,
        exclude_if=operator.not_,
        description="When present, must be true and requires a completed local inspection before load.",
    )

    @field_validator("requires_inspection")
    @classmethod
    def explicit_inspection_only(cls, value: bool) -> bool:
        """The wire permits literal true or omission. Strict parsing rejects 1."""
        if value is not True:
            raise ValueError("requires_inspection must be true when present")
        return value

    @classmethod
    def parse(cls, value: JsonValue) -> Self:
        """Validate a v1 extension value within the operation extension budget."""
        if len(canonical_json({COMPATIBILITY_FEATURE: value})) > MAX_EXTENSIONS_BYTES:
            raise ValueError("compatibility extension exceeds the operation budget")
        return cls.model_validate_json(canonical_json(value))

    def evaluate(self, facts: Mapping[str, FactValue]) -> ModelCompatibilityVerdict:
        """Evaluate normalized facts without guessing missing observations.

        A missing value cannot hide a contradiction later in the same branch.
        Report one failing field per excluded alternative, or the missing fields
        from the first alternative that remains possible.
        """
        for field, value in facts.items():
            validate_fact(field, value)
        conflicts: list[str] = []
        unresolved: str | None = None
        for index, alternative in enumerate(self.profiles, start=1):
            missing: set[str] = set()
            for condition in alternative.all:
                if condition.field not in facts:
                    missing.add(condition.field)
                elif not condition.matches(facts[condition.field]):
                    conflicts.append(f"profile {index} conflicts on {condition.field}")
                    break
            else:
                if not missing:
                    if self.requires_inspection:
                        return ModelCompatibilityVerdict(
                            result="unknown",
                            reason_code="profile_inspection_required",
                            detail=f"profile {index} matched and requires local inspection",
                        )
                    return ModelCompatibilityVerdict(
                        result="compatible", detail=f"profile {index} matched"
                    )
                if unresolved is None:
                    unresolved = f"profile {index} needs {', '.join(sorted(missing))}"
        if unresolved is not None:
            return ModelCompatibilityVerdict(
                result="unknown", reason_code="profile_facts_missing", detail=unresolved
            )
        return ModelCompatibilityVerdict(
            result="incompatible",
            reason_code="profile_contradiction",
            detail=", ".join(conflicts),
        )


def evaluate_compatibility_profile(
    profile: JsonValue, facts: Mapping[str, FactValue]
) -> ModelCompatibilityVerdict:
    """Run a shared offline vector, raising ValueError on malformed input.

    Pass the value of the operation extension and normalized observations.
    Use read_artifact_facts to establish provenance for registry observations.
    """
    return CompatibilityProfile.parse(profile).evaluate(facts)


@final
@dataclass(frozen=True)
class ProfiledOperation:
    """Serving negotiation plus the separate, mandatory artifact check.

    A supported operation with no profile keeps its legacy matching policy.
    An unsupported operation cannot be used even if its profile is absent.
    """

    negotiated: NegotiatedOperation
    profile: CompatibilityProfile | None
    serving_descriptor: EnginePackageDescriptor | None = None


def _unique_members(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate descriptor key")
    return result


class _RawOperation(TypedDict, total=False):
    required_features: list[str]


class _RawDescriptor(TypedDict):
    operations: dict[str, _RawOperation]


def parse_profiled_descriptor(document: bytes) -> EnginePackageDescriptor:
    """Read offline descriptor bytes before operation-level negotiation.

    Reject ambiguous input before Schema 2 normalizes features into sets.
    As with parse_engine_descriptor, signature and digest checks are external.
    """
    descriptor = parse_engine_descriptor(document)
    # Schema 2 checks the size and structure, but normalizes requirement lists
    # into sets. Check original arrays before handing the descriptor to callers.
    raw = cast(_RawDescriptor, json.loads(document, object_pairs_hook=_unique_members))
    for operation in raw["operations"].values():
        if operation.get("required_features", []).count(COMPATIBILITY_FEATURE) > 1:
            raise ValueError("duplicate compatibility requirement")
    return descriptor


def _reserved_features(
    descriptor: EnginePackageDescriptor, declared: OperationDescriptor
) -> frozenset[str]:
    return frozenset(
        key
        for key in (
            *descriptor.extensions,
            *declared.extensions,
            *declared.required_features,
            *declared.features,
        )
        if key.startswith(_RESERVED_PREFIX)
    )


def _required_profile(
    descriptor: EnginePackageDescriptor,
    declared: OperationDescriptor,
    reserved: frozenset[str],
) -> CompatibilityProfile | None:
    if not reserved:
        return None
    if (
        reserved != frozenset({COMPATIBILITY_FEATURE})
        or COMPATIBILITY_FEATURE in descriptor.extensions
        or COMPATIBILITY_FEATURE in declared.features
        or COMPATIBILITY_FEATURE not in declared.required_features
        or COMPATIBILITY_FEATURE not in declared.extensions
    ):
        raise ValueError("unsupported, optional or unpaired compatibility requirement")
    profile = CompatibilityProfile.parse(declared.extensions[COMPATIBILITY_FEATURE])
    if profile.requires_inspection and not descriptor.inspect.supported:
        raise ValueError("required inspection is not supported by this descriptor")
    return profile


def negotiate_profiled_operation(
    descriptor: EnginePackageDescriptor,
    operation: str,
    *,
    host_operations: Mapping[str, HostOperationSpec] = DEFAULT_HOST_OPERATIONS,
) -> ProfiledOperation:
    """Validate the host-only requirement before negotiating the serving dialect.

    The signed descriptor remains untouched. Invalid required rules disable the
    requested operation. Legacy operations use ordinary negotiation unchanged.
    """
    declared = descriptor.operations.get(operation)
    profile = None
    if declared is not None:
        reserved = _reserved_features(descriptor, declared)
        try:
            profile = _required_profile(descriptor, declared, reserved)
        except ValueError:
            return ProfiledOperation(
                negotiated=NegotiatedOperation(
                    operation=operation,
                    supported=False,
                    interface_version=declared.interface_version,
                    negotiated_features=frozenset(),
                    ignored_features=frozenset(),
                    missing_required_features=reserved,
                    max_parallel_streams=None,
                    refusal_code="feature_unsupported",
                    reason="Invalid or unsupported compatibility requirement",
                ),
                profile=None,
            )
        if profile is not None:
            serving = declared.model_copy(
                update={
                    "required_features": declared.required_features
                    - {COMPATIBILITY_FEATURE},
                    "extensions": {
                        key: value
                        for key, value in declared.extensions.items()
                        if key != COMPATIBILITY_FEATURE
                    },
                }
            )
            descriptor = descriptor.model_copy(
                update={"operations": {**descriptor.operations, operation: serving}}
            )
    negotiated = negotiate_operation(
        descriptor, operation, host_operations=host_operations
    )
    return ProfiledOperation(
        negotiated,
        profile if negotiated.supported else None,
        descriptor if negotiated.supported else None,
    )


def has_profile_requirement(
    descriptor: EnginePackageDescriptor,
    operation: str | None = None,
) -> bool:
    """Treat reserved markers as mandatory only on the affected operation."""
    return any(
        _reserved_features(descriptor, declared)
        for name, declared in descriptor.operations.items()
        if operation is None or operation == name
    )


def profile_runtime_ready(
    descriptor: EnginePackageDescriptor | None, lane: str, facts: NodeFacts
) -> bool:
    """Require positive evidence for declared runtime minima on profiled chat.

    NodeFacts has no driver or instruction-set evidence. When the adapter's
    device is not known, every candidate must meet the declared memory floor.
    """
    if descriptor is None or not has_profile_requirement(descriptor, "chat"):
        return True
    needs = descriptor.runtime_requirements
    if needs.min_driver_version or needs.instruction_sets:
        return False
    if not (needs.min_device_memory_bytes or needs.requires_unified_memory):
        return True
    devices = {
        "metal": facts.gpus_of("apple"),
        "cuda": facts.gpus_of("nvidia"),
        "rocm": facts.gpus_of("amd"),
        "vulkan": tuple(gpu for gpu in facts.gpus if gpu.vendor != "apple"),
    }.get(lane, ())
    if not devices:
        return False
    for gpu in devices:
        # GTT can also be reported for discrete GPUs. It cannot establish a
        # unified architecture or a dedicated device memory floor on its own.
        if needs.requires_unified_memory and gpu.vendor != "apple":
            return False
        if (gpu.vram_total_bytes or 0) < (needs.min_device_memory_bytes or 0):
            return False
    return True


def safe_profile_range(versions: str) -> bool:
    """Return whether the package range explicitly excludes legacy profile readers."""
    return any(
        (bound.operator == ">" and Version(bound.version) >= Version("2.6.0"))
        or (
            bound.operator in {">=", "~="}
            and Version(bound.version) >= Version("2.6.1")
        )
        for bound in SpecifierSet(versions)
    )


def delivery_descriptor(document: bytes, versions: str) -> EnginePackageDescriptor:
    """Validate signed descriptor bytes and refuse profiles with an unsafe host floor."""
    from skulk.provisioning.engine_packages import EnginePackageRefusedError

    try:
        descriptor = parse_profiled_descriptor(document)
        if has_profile_requirement(descriptor) and not safe_profile_range(versions):
            raise ValueError("profile range admits legacy readers")
        return descriptor
    except (ValueError, RecursionError) as exc:
        raise EnginePackageRefusedError(
            "descriptor_invalid", "invalid profile descriptor or unsafe reader range"
        ) from exc
