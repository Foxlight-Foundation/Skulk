"""The cluster's engine packages report, read from what each node last advertised.

Nothing here reads a disk, starts a process or changes anything. Every fact
comes from node telemetry and replicated cluster state the API already holds,
so the report says what each node reported about itself and when a node stops
reporting it drops out.
"""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import Field

from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import (
    ENGINE_BUILD_PATTERN,
    ENGINE_OPERATION_ID_PATTERN,
    EnginePackageAction,
    EnginePackageLane,
    EnginePackageOperation,
    EnginePinAction,
    NodeEnginePackage,
)
from skulk.shared.types.engine_pins import (
    EnginePackagePin,
    EnginePackagePinMap,
    with_engine_pins,
)
from skulk.shared.types.profiling import NodeResources
from skulk.utils.pydantic_ext import CamelCaseModel

ApiEnginePinAction = Literal["keep", "pin_target", "clear", "clear_pin"]
"""HTTP API pin action accepting both ``clear`` and ``clear_pin``."""


def normalize_pin_action(action: ApiEnginePinAction) -> EnginePinAction:
    """Normalize HTTP ``clear_pin`` alias onto canonical ``EnginePinAction``."""
    if action == "clear_pin":
        return "clear"
    return action


class EngineApiError(Exception):
    """Typed HTTP error for engine package mutations and pin conflicts."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str | None = None,
        current_revision: int | None = None,
        current_pinned_build: str | None = None,
        include_current_pin: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code
        self.current_revision = current_revision
        self.current_pinned_build = current_pinned_build
        self.include_current_pin = include_current_pin


class EngineNodePackage(CamelCaseModel):
    """One engine package lane on one node."""

    node_id: str = Field(description="The node that reported this lane.")
    package: NodeEnginePackage = Field(
        description="What the node holds or may install for the lane."
    )


class EnginePackages(CamelCaseModel):
    """One engine ID and every node lane that reports it."""

    engine_id: str = Field(description="The publisher.engine identity.")
    name: str = Field(
        description=(
            "The engine's name in backend tags and engine orders, such as "
            "tensorfold."
        )
    )
    nodes: list[EngineNodePackage] = Field(
        description="One entry per node and lane, sorted by node then lane."
    )


class EnginesResponse(CamelCaseModel):
    """Every engine package the cluster's nodes hold or may install."""

    packages_enabled: bool = Field(
        description=(
            "Whether engine packages are turned on for the node that "
            "answered. A node on which they are turned off reports none."
        )
    )
    engines: list[EnginePackages] = Field(
        description="One entry per engine ID, sorted by engine ID."
    )
    operations: list[EnginePackageOperation] = Field(
        default_factory=list,
        description=(
            "Active and recent engine package operations reported across "
            "nodes, newest update first."
        ),
    )


class EngineTargetRequest(CamelCaseModel):
    """Which node and accelerator class an engine package request targets."""

    node_id: str = Field(
        min_length=1,
        max_length=128,
        description="The node whose package is targeted, as GET /v1/engines names it.",
    )
    lane: EnginePackageLane = Field(
        description="The accelerator class of the package: metal, cuda, rocm, vulkan or cpu."
    )


class EngineRollbackRequest(EngineTargetRequest):
    """Target node/lane plus optional active-build and pin guards."""

    expected_active_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description=(
            "Optional manifest digest asserted as the lane's active build "
            "before the pointer flip commits."
        ),
    )
    require_expected_active_build: bool = Field(
        default=False,
        description=(
            "When true, strictly enforce expectedActiveBuild even when null "
            "(for example activating from a staged-only lane)."
        ),
    )
    pin_action: ApiEnginePinAction = Field(
        default="keep",
        description=(
            "How to handle the lane's pin: keep (default), pin_target "
            "(advance the pin to the newly activated build), or clear_pin / "
            "clear (write an unpin tombstone)."
        ),
    )
    expected_pin_revision: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Expected current pinRevision for this lane; required when "
            "pinAction is pin_target or clear_pin."
        ),
    )


class EngineActivateRequest(EngineRollbackRequest):
    """The installed build to make the one new launches use."""

    build: str = Field(
        pattern=ENGINE_BUILD_PATTERN,
        description="Manifest digest of a build on the node's disk.",
    )


class EngineRemoveRequest(EngineTargetRequest):
    """One build to delete, or the whole package when no build is named."""

    build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description=(
            "Manifest digest of the build to delete. Leave it out to delete "
            "every build of the package on the node."
        ),
    )


class EngineRefreshRequest(CamelCaseModel):
    """Request to refresh signed engine package discovery without activating."""

    node_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "One node to refresh, or null to refresh every live node in the "
            "cluster."
        ),
    )
    offline: bool = Field(
        default=False,
        description=(
            "When true, re-verify retained trust and package index caches "
            "without making network requests."
        ),
    )
    operation_id: str | None = Field(
        default=None,
        pattern=ENGINE_OPERATION_ID_PATTERN,
        description=(
            "Optional caller-supplied idempotent operation identifier. Valid "
            "only when refreshing a single node."
        ),
    )
    wait: bool = Field(
        default=False,
        description=(
            "When true, wait briefly for refresh operations to finish before "
            "returning the updated inventory."
        ),
    )


class EngineRefreshResponse(CamelCaseModel):
    """Refresh operation handle(s) and the latest cached cluster inventory."""

    operations: list[EnginePackageOperation] = Field(
        description="One refresh operation per targeted node."
    )
    engines: EnginesResponse = Field(
        description="Cluster engine package inventory snapshot."
    )


class EngineInstallRequest(EngineTargetRequest):
    """Stage one verified engine package build on a node without activating it."""

    build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description=(
            "Exact manifest digest to stage. When omitted, resolves the "
            "followed channel's recommended build on this node to one exact "
            "digest before dispatching."
        ),
    )
    operation_id: str | None = Field(
        default=None,
        pattern=ENGINE_OPERATION_ID_PATTERN,
        description="Optional caller-supplied idempotent operation identifier.",
    )
    bundle_path: str | None = Field(
        default=None,
        min_length=1,
        max_length=1024,
        description=(
            "Optional local directory on the target node holding a signed "
            "package bundle for air-gapped import."
        ),
    )
    offline: bool = Field(
        default=False,
        description=(
            "When true, forbid network I/O and verify only already-staged "
            "generations, retained caches or bundlePath."
        ),
    )


class EngineUpdateRequest(EngineInstallRequest):
    """Stage one verified build and atomically activate it on a node."""

    expected_active_build: str | None = Field(
        default=None,
        pattern=ENGINE_BUILD_PATTERN,
        description=(
            "Manifest digest asserted as the currently active build before "
            "activation commits."
        ),
    )
    require_expected_active_build: bool = Field(
        default=False,
        description=(
            "When true, strictly enforce expectedActiveBuild even when null."
        ),
    )
    pin_action: ApiEnginePinAction = Field(
        default="keep",
        description=(
            "How to handle the lane's pin: keep (default), pin_target, or "
            "clear_pin / clear."
        ),
    )
    expected_pin_revision: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Expected current pinRevision for this lane; required when "
            "pinAction is pin_target or clear_pin."
        ),
    )


class EnginePinSetRequest(EngineTargetRequest):
    """Pin one node, engine and lane to an exact manifest digest."""

    build: str = Field(
        pattern=ENGINE_BUILD_PATTERN,
        description="Manifest digest to pin for this node, engine and lane.",
    )
    expected_revision: int = Field(
        ge=0,
        description=(
            "Expected current pinRevision (0 when never pinned). Stale "
            "revisions fail with 409 pin_revision_conflict."
        ),
    )


class EnginePinClearRequest(EngineTargetRequest):
    """Clear the pin for one node, engine and lane via an unpin tombstone."""

    expected_revision: int = Field(
        ge=0,
        description=(
            "Expected current pinRevision. Stale revisions fail with 409 "
            "pin_revision_conflict."
        ),
    )


class EngineChangeResponse(CamelCaseModel):
    """What a node holds for one package lane after a change was made."""

    node_id: str = Field(description="The node that made the change.")
    engine_id: str = Field(description="The publisher.engine identity.")
    lane: EnginePackageLane = Field(description="The accelerator class.")
    action: EnginePackageAction = Field(description="The change that was made.")
    package: NodeEnginePackage | None = Field(
        description=(
            "The lane as the node reported it straight after the change. "
            "Null when the node no longer holds or is offered the package."
        )
    )


_REFUSAL_SENTENCES: dict[str, str] = {
    "generation_missing": (
        "The node does not hold that build, or has no earlier build to return to."
    ),
    "generation_active": (
        "That build is the one new launches use. Activate another build first, "
        "or remove the whole package."
    ),
    "generation_in_use": (
        "A model on the node is running on a build this would delete. Stop it first."
    ),
    "installation_damaged": (
        "The build's files on the node are not intact, so nothing was changed."
    ),
    "skulk_version_unsupported": "The node's Skulk version cannot run that build.",
    "protocol_unsupported": "The node's Skulk version cannot run that build.",
    "adapter_python_unsupported": "The node's Skulk version cannot run that build.",
    "packages_disabled": "Engine packages are turned off on the node.",
    "node_unavailable": "The node is not a live member of the cluster.",
    "active_build_changed": (
        "The active engine build changed before this operation could commit. "
        "Read /v1/engines and try again."
    ),
    "pin_conflict": (
        "This engine lane is pinned to another build. Unpin it or choose a "
        "pinAction with expectedPinRevision."
    ),
    "pin_revision_conflict": (
        "The lane's pin revision changed. Read /v1/engines for the current "
        "pinRevision and try again."
    ),
    "pin_operation_in_progress": (
        "Another pin or guarded engine update is already in progress for this lane."
    ),
    "pin_limit_reached": (
        "The cluster has reached the maximum number of engine package pins."
    ),
    "operation_id_conflict": (
        "That operationId is already registered for a different engine package operation."
    ),
    "too_many_operations": (
        "Too many engine package operations are already running on the node."
    ),
    "artifact_revoked": (
        "That engine package build has been revoked and cannot be installed or activated."
    ),
    "publisher_revoked": "That engine package's publisher has been revoked.",
    "host_unsupported": "The node's operating system or hardware cannot run that build.",
    "build_mismatch": (
        "The package manifest does not match the requested engine, lane or build digest."
    ),
    "insufficient_disk_space": (
        "The node does not have enough free disk space to stage that build."
    ),
    "install_cancelled": "The engine package operation was cancelled.",
    "source_unavailable": (
        "The engine store or local package bundle could not be reached."
    ),
}


def engine_change_refusal(code: str | None) -> tuple[int, str]:
    """Turn a node's refusal code into an HTTP status and a sentence for a person.

    Args:
        code: The code the node answered with.

    Returns:
        404 for a build, package or node that is not there, 409 for a change
        the node's present state does not allow, 503 for an unreachable store,
        and 500 when the node could not say whether the change was made.
    """
    sentence = _REFUSAL_SENTENCES.get(code or "")
    if sentence is None:
        return 500, (
            "The node did not confirm the change. Read /v1/engines to see what "
            "it holds now; the node's log has the reason."
        )
    if code in ("generation_missing", "node_unavailable"):
        return 404, sentence
    if code == "source_unavailable":
        return 503, sentence
    return 409, sentence


def _prefer_operation(
    current: EnginePackageOperation, candidate: EnginePackageOperation
) -> EnginePackageOperation:
    """Choose the fresher snapshot between two observations of one operation."""
    if candidate.is_terminal and not current.is_terminal:
        return candidate
    if current.is_terminal and not candidate.is_terminal:
        return current
    if candidate.updated_at_unix_ms != current.updated_at_unix_ms:
        return (
            candidate
            if candidate.updated_at_unix_ms > current.updated_at_unix_ms
            else current
        )
    if current.phase == "queued" and candidate.phase != "queued":
        return candidate
    return current


def merge_engine_operations(
    node_resources: Mapping[NodeId, NodeResources],
    extra_operations: Sequence[EnginePackageOperation] | None = None,
) -> list[EnginePackageOperation]:
    """Merge active and recent engine package operations across nodes."""
    by_id: dict[str, EnginePackageOperation] = {}
    for resources in node_resources.values():
        for operation in resources.engine_package_operations:
            existing = by_id.get(operation.operation_id)
            by_id[operation.operation_id] = (
                operation
                if existing is None
                else _prefer_operation(existing, operation)
            )
    if extra_operations:
        for operation in extra_operations:
            existing = by_id.get(operation.operation_id)
            by_id[operation.operation_id] = (
                operation
                if existing is None
                else _prefer_operation(existing, operation)
            )
    return sorted(
        by_id.values(),
        key=lambda op: (
            op.is_terminal,
            -op.updated_at_unix_ms,
            -op.started_at_unix_ms,
            op.operation_id,
        ),
    )


def held_engine_package(
    resources: NodeResources | None, engine_id: str, lane: str
) -> NodeEnginePackage | None:
    """Find the package lane a node holds, ignoring one it is only offered."""
    if resources is None:
        return None
    return next(
        (
            package
            for package in resources.engine_packages
            if package.engine_id == engine_id
            and package.lane == lane
            and package.status != "offered"
        ),
        None,
    )


def reported_engine_package(
    resources: NodeResources | None,
    engine_id: str,
    lane: str,
    *,
    pins_for_node: Mapping[str, EnginePackagePin] | None = None,
) -> NodeEnginePackage | None:
    """Find what a node reports for one package lane, held or offered."""
    if resources is None:
        return None
    packages = (
        with_engine_pins(resources.engine_packages, pins_for_node)
        if pins_for_node
        else resources.engine_packages
    )
    return next(
        (
            package
            for package in packages
            if package.engine_id == engine_id and package.lane == lane
        ),
        None,
    )


def resolve_recommended_engine_build(
    resources: NodeResources | None, engine_id: str, lane: str
) -> str | None:
    """Resolve a node's advertised recommended digest for one engine lane."""
    package = reported_engine_package(resources, engine_id, lane)
    if package is None:
        return None
    if package.available_build is not None:
        return package.available_build
    if package.status == "offered" and package.build is not None:
        return package.build
    return None


def engines_view(
    node_resources: Mapping[NodeId, NodeResources],
    *,
    packages_enabled: bool,
    engine_package_pins: EnginePackagePinMap | None = None,
    operations: Sequence[EnginePackageOperation] | None = None,
) -> EnginesResponse:
    """Group what every node reported about engine packages by engine ID.

    Args:
        node_resources: The latest resources each node advertised.
        packages_enabled: Whether engine packages are on for this node.
        engine_package_pins: Optional replicated pin map to overlay onto rows.
        operations: Optional API-tracked operations to merge with telemetry.

    Returns:
        The report, with engines, nodes, lanes and operations in a stable order.
    """
    grouped: dict[str, list[EngineNodePackage]] = {}
    for node_id, resources in node_resources.items():
        pins_for_node = (
            None if engine_package_pins is None else engine_package_pins.get(node_id)
        )
        for package in with_engine_pins(resources.engine_packages, pins_for_node):
            grouped.setdefault(package.engine_id, []).append(
                EngineNodePackage(node_id=str(node_id), package=package)
            )
    return EnginesResponse(
        packages_enabled=packages_enabled,
        engines=[
            EnginePackages(
                engine_id=engine_id,
                name=engine_id.split(".", 1)[-1],
                nodes=sorted(
                    grouped[engine_id],
                    key=lambda entry: (entry.node_id, entry.package.lane),
                ),
            )
            for engine_id in sorted(grouped)
        ],
        operations=merge_engine_operations(node_resources, operations),
    )
