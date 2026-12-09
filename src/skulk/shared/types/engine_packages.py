"""What a node reports about engine packages: the ones it holds and the ones it may install."""

import json
from collections.abc import Iterable
from typing import Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from skulk.utils.pydantic_ext import CamelCaseModel

MAX_NODE_ENGINE_PACKAGES: Final = 64
"""Most package lanes one node reports. A node holds a handful; the bound keeps
a damaged packages folder from growing its telemetry."""

MAX_REPORTED_ENGINE_BUILDS: Final = 16
"""Most installed builds reported for one lane."""

MAX_REPORTED_UNSUPPORTED_MODELS: Final = 32
"""Most models one lane reports as refused by one of its builds."""

MAX_ENGINE_OPERATIONS: Final = 128
"""Most engine package operations one node retains in its bounded registry."""

MAX_REPORTED_ENGINE_OPERATIONS: Final = 32
"""Most active and recent engine package operations reported in telemetry."""

UNSUPPORTED_MODEL_CODE: Final = "unsupported_model"
"""The refusal code that says a build cannot load a model at all. It is the
one refusal a node remembers and placement acts on: it depends on the build
and the model only, so asking the same build again repeats it."""

_DIGEST: Final = r"^[0-9a-f]{64}$"

ENGINE_BUILD_PATTERN: Final = _DIGEST
"""Shape of a build identity: the SHA-256 of a package's signed manifest."""

ENGINE_ID_PATTERN: Final = r"^[a-z0-9]+(?:-[a-z0-9]+)*\.[a-z0-9]+(?:_[a-z0-9]+)*$"
"""Shape of ``publisher.engine``, the same one a signed manifest must have."""

ENGINE_OPERATION_ID_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
"""Shape of a caller-supplied or generated idempotent operation identifier."""

EnginePackageLane = Literal["metal", "cuda", "rocm", "vulkan", "cpu"]
"""The accelerator classes a package build may execute on."""

EnginePackageChannel = Literal["stable", "candidate"]
"""Promotion channel of a published package build."""

EnginePackageStatus = Literal["active", "staged", "unusable", "offered"]
"""Lifecycle status of one package lane on one node."""

EnginePackageAction = Literal["activate", "rollback", "remove"]
"""What a person may ask a node to do with a package it holds."""

EnginePackageOperationKind = Literal[
    "stage", "update", "activate", "rollback", "remove", "refresh"
]
"""All bounded engine package operations a node's update service tracks."""

EnginePackageOperationPhase = Literal[
    "queued",
    "verifying_metadata",
    "downloading",
    "unpacking",
    "activating",
    "completed",
    "cancelled",
    "failed",
]
"""Progress and terminal phases of one engine package operation."""

EnginePinAction = Literal["keep", "pin_target", "clear"]
"""How a guarded activation or rollback interacts with the lane's pin."""


def _is_none(value: object) -> bool:
    """Omit absent optional fields on the wire so Schema 1/unscoped payloads stay unchanged."""
    return value is None


class NodeEngineLoadResult(CamelCaseModel):
    """How the last model load on one engine package build ended on one node.

    Evidence about one build and one model, kept by the node since it
    started. As a lane's last load result it never makes a node more or less
    eligible for anything; the same record under ``unsupported_models`` does,
    scoped to its exact build, artifact identity, operation, resolved options,
    and relevant node conditions.
    """

    model_config = ConfigDict(frozen=True)

    build: str = Field(
        pattern=_DIGEST, description="Manifest digest of the build that was loaded."
    )
    outcome: Literal["loaded", "refused", "failed"] = Field(
        description=(
            "loaded: the model became ready. refused: the engine answered the "
            "load with a typed refusal; see code. failed: the runner ended "
            "while loading for another reason, which the node's log holds."
        )
    )
    code: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z_]+$",
        description="The engine's typed refusal code. Present only for refused.",
    )
    model_id: str = Field(
        min_length=1, max_length=256, description="The model that was loaded."
    )
    at_unix_ms: int = Field(
        ge=0, description="When the load ended, by the node's own clock."
    )
    artifact_identity: str | None = Field(
        default=None,
        max_length=128,
        exclude_if=_is_none,
        description=(
            "Exact artifact fingerprint (source revision, selected file, bundle "
            "identity and quantization) so updated artifact bytes behind the same "
            "model_id alias are never poisoned by an earlier refusal."
        ),
    )
    operation: str | None = Field(
        default=None,
        max_length=64,
        exclude_if=_is_none,
        description=(
            "Requested operation (for example 'chat') this result applies to, so a "
            "refusal for one operation never poisons another working operation."
        ),
    )
    options_digest: str | None = Field(
        default=None,
        pattern=_DIGEST,
        exclude_if=_is_none,
        description=(
            "SHA-256 of canonical resolved engine options used for the attempt, "
            "so changing relevant settings invalidates a remembered refusal."
        ),
    )
    node_conditions: str | None = Field(
        default=None,
        max_length=256,
        exclude_if=_is_none,
        description=(
            "Canonical fingerprint of relevant node conditions (platform, lane, "
            "architecture, compute targets) for this observation."
        ),
    )


class NodeEnginePackage(CamelCaseModel):
    """One engine package lane on one node.

    A lane is one engine ID on one accelerator class, for example
    ``foxlight.tensorfold`` on ``rocm``. The node reports it when it holds a
    build for the lane, or when the package list it last verified offers one
    it could install. Nothing here is a path, and nothing here promises that
    a model will load: only a load answers that.
    """

    model_config = ConfigDict(frozen=True)

    engine_id: str = Field(
        min_length=1, max_length=64, description="The publisher.engine identity."
    )
    lane: str = Field(
        min_length=1,
        max_length=16,
        description="Accelerator class of the build: metal, cuda, rocm, vulkan or cpu.",
    )
    backend_tag: str = Field(
        min_length=1,
        max_length=96,
        description="The backend tag placements are stamped with, such as tensorfold-rocm.",
    )
    status: EnginePackageStatus = Field(
        description=(
            "active: the node holds a usable build and new launches use it. "
            "staged: the node holds intact build(s) on disk without an active "
            "selection yet. "
            "unusable: the node holds a build it cannot offer; see problem. "
            "offered: the node holds none and may install this build when a "
            "model placed there needs it."
        )
    )
    build: str | None = Field(
        default=None,
        pattern=_DIGEST,
        description=(
            "Manifest digest of the active or offered build, which is the "
            "build identity stamped on a placement. Absent when the node "
            "cannot tell which build is active or when builds are only staged."
        ),
    )
    engine_version: str | None = Field(
        default=None,
        max_length=64,
        description="Version of the engine inside the active or offered build.",
    )
    generation: int | None = Field(
        default=None,
        ge=1,
        description="Package generation of the active or offered build.",
    )
    publisher: str | None = Field(
        default=None,
        max_length=64,
        description="Trust ID of the publisher that signed the active build.",
    )
    channel: EnginePackageChannel | None = Field(
        default=None,
        description="How far an offered build is promoted. Absent for a held build.",
    )
    installed_builds: tuple[str, ...] = Field(
        default=(),
        max_length=MAX_REPORTED_ENGINE_BUILDS,
        description="Manifest digests of every build of the lane on the node's disk.",
    )
    rollback_build: str | None = Field(
        default=None,
        pattern=_DIGEST,
        description="The build a rollback would return to, when one is kept.",
    )
    pinned_build: str | None = Field(
        default=None,
        pattern=_DIGEST,
        description=(
            "Manifest digest pinned for this node, engine and lane, or null "
            "when unpinned."
        ),
    )
    pin_revision: int = Field(
        default=0,
        ge=0,
        description=(
            "Monotonic pin policy revision for this node, engine and lane "
            "(0 when never pinned; advances on every pin or unpin change)."
        ),
    )
    available_build: str | None = Field(
        default=None,
        pattern=_DIGEST,
        description=(
            "Recommended manifest digest for this host in the followed channel "
            "from the node's kept verified index, even when already installed."
        ),
    )
    available_engine_version: str | None = Field(
        default=None,
        max_length=64,
        description="Engine version of available_build from the kept verified index.",
    )
    available_generation: int | None = Field(
        default=None,
        ge=1,
        description="Package generation of available_build from the kept verified index.",
    )
    available_channel: EnginePackageChannel | None = Field(
        default=None,
        description="Promotion channel of available_build from the kept verified index.",
    )
    available_download_bytes: int | None = Field(
        default=None,
        ge=0,
        description="Download bytes declared by the index for available_build.",
    )
    update_available: bool = Field(
        default=False,
        description=(
            "True for a held lane when the node's kept verified index offers a "
            "compatible build in the followed channel with a newer generation "
            "or a distinct preferred digest for this host than the active build "
            "(reported independently of whether the lane is pinned)."
        ),
    )
    problem: str | None = Field(
        default=None,
        max_length=64,
        description="Why an unusable build is not offered: a short refusal code.",
    )
    download_bytes: int | None = Field(
        default=None,
        ge=0,
        description="Bytes an offered build downloads when it is installed.",
    )
    overhead_bytes: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Memory the active or offered build declares beyond a model's "
            "weight bytes, which admission counts for a launch."
        ),
    )
    load_results: tuple[NodeEngineLoadResult, ...] = Field(
        default=(),
        max_length=MAX_REPORTED_ENGINE_BUILDS,
        description=(
            "How the last model load on each build of the lane ended since "
            "the node started, newest first. Empty until a model is loaded."
        ),
    )
    unsupported_models: tuple[NodeEngineLoadResult, ...] = Field(
        default=(),
        max_length=MAX_REPORTED_UNSUPPORTED_MODELS,
        description=(
            "Models a build of the lane refused to load as unsupported since "
            "the node started, newest first. Placement reads this: a build "
            "that refused an exact model/artifact/operation/options/condition "
            "scope is not given that exact scope again, so the next engine "
            "serves it. An entry leaves when the node restarts, when the build "
            "leaves the node, or when the build later loads that scope."
        ),
    )
    descriptor: dict[str, JsonValue] | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "Verified Schema 2 package descriptor JSON strictly bound to ``build``. "
            "Present for active or offered Schema 2 builds so placement can "
            "evaluate broad compatibility and declarative options locally."
        ),
    )

    @field_validator("descriptor", mode="before")
    @classmethod
    def _coerce_descriptor(cls, value: object) -> object:
        """Validate and normalize a Schema 2 descriptor into canonical JSON form."""
        if value is None:
            return None
        from skulk.engines.descriptor import parse_engine_descriptor
        from skulk.provisioning.engine_packages import EnginePackageRefusedError

        raw_obj: object
        if isinstance(value, BaseModel):
            raw_obj = value.model_dump(mode="json")
        else:
            raw_obj = value
        if not isinstance(raw_obj, dict):
            return raw_obj
        try:
            encoded = json.dumps(
                raw_obj, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            parsed = parse_engine_descriptor(encoded)
        except (EnginePackageRefusedError, TypeError, ValueError) as error:
            raise ValueError(str(error)) from None
        return cast("dict[str, JsonValue]", parsed.model_dump(mode="json"))

    @field_validator(
        "installed_builds",
        "load_results",
        "unsupported_models",
        mode="before",
    )
    @classmethod
    def _coerce_tuple_fields(cls, value: object) -> object:
        # Strict mode rejects a list where a tuple is declared, but JSON wire
        # payloads decoded through NodeResources validators arrive as lists.
        if isinstance(value, list):
            return tuple(cast("Iterable[object]", value))
        return value


class EnginePackageOperation(CamelCaseModel):
    """Bounded progress and outcome record for one engine package operation."""

    model_config = ConfigDict(frozen=True)

    operation_id: str = Field(
        pattern=ENGINE_OPERATION_ID_PATTERN,
        description="Caller-supplied or generated idempotent operation identifier.",
    )
    node_id: str = Field(
        min_length=1,
        max_length=128,
        description="Node executing the operation.",
    )
    engine_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=ENGINE_ID_PATTERN,
        description="Target publisher.engine identity, or null for node discovery refresh.",
    )
    lane: EnginePackageLane | None = Field(
        default=None,
        description="Target accelerator class, or null for node discovery refresh.",
    )
    kind: EnginePackageOperationKind = Field(
        description="Operation kind: stage, update, activate, rollback, remove or refresh."
    )
    target_build: str | None = Field(
        default=None,
        pattern=_DIGEST,
        description="Resolved exact manifest digest targeted by the operation, when applicable.",
    )
    expected_active_build: str | None = Field(
        default=None,
        pattern=_DIGEST,
        description="Active build digest asserted by the caller before activation or rollback.",
    )
    require_expected_active_build: bool = Field(
        default=False,
        description="Whether expected_active_build (including null) was explicitly asserted.",
    )
    phase: EnginePackageOperationPhase = Field(
        description="Current execution or terminal phase."
    )
    bytes_downloaded: int = Field(
        default=0,
        ge=0,
        description="Package bytes downloaded so far during staging.",
    )
    bytes_total: int | None = Field(
        default=None,
        ge=0,
        description="Total package bytes expected to download, once manifest is verified.",
    )
    committed_active_build: str | None = Field(
        default=None,
        pattern=_DIGEST,
        description=(
            "Active build digest committed by an atomic pointer flip. Present "
            "once activation commits, even if a late cancellation arrived at or "
            "after the flip."
        ),
    )
    error_code: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z_]+$",
        description="Typed refusal or failure code when phase is cancelled or failed.",
    )
    message: str | None = Field(
        default=None,
        max_length=512,
        description="Path-free operator summary of the failure or outcome.",
    )
    started_at_unix_ms: int = Field(
        default=0,
        ge=0,
        description="When the operation entered the node's registry.",
    )
    updated_at_unix_ms: int = Field(
        default=0,
        ge=0,
        description="When the operation last changed phase or progress.",
    )

    @property
    def is_terminal(self) -> bool:
        """Whether the operation has reached a final terminal phase."""
        return self.phase in ("completed", "cancelled", "failed")
