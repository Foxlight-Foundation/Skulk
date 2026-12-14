"""What a node remembers about the last model load on each engine package build.

A load is the only thing that says whether a build serves a model on this
node, so the node keeps the newest answer per build and reports it with its
engine packages. The record lives in this process: it starts empty when the
node starts and is never written to disk or replicated. As a build's last load
result it is evidence for a person reading the engines report, nothing more.

One negative answer is also kept per exact compatibility scope (``CM4``,
``BC6``): a build that refused a model as ``unsupported_model`` is remembered
under the exact tuple::

    (package_digest, artifact_identity, operation, options_digest, node_conditions)

so a refusal for one quantization, artifact revision, build, operation, option
set, or node condition can never poison another. Memory pressure, OOM,
cancellation, timeout, and transient feature/settings refusals are never cached
as permanent model incompatibilities.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, final

from skulk.shared.backends import engine_load_refusal_code
from skulk.shared.types.engine_packages import (
    MAX_NODE_ENGINE_PACKAGES,
    MAX_REPORTED_ENGINE_BUILDS,
    MAX_REPORTED_UNSUPPORTED_MODELS,
    UNSUPPORTED_MODEL_CODE,
    NodeEngineLoadResult,
    NodeEnginePackage,
)
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerLoaded,
    RunnerLoading,
    RunnerReady,
    RunnerStatus,
    RunnerWarmingUp,
)

_LOAD_PHASES: Final = (RunnerLoading, RunnerLoaded, RunnerWarmingUp)

CACHEABLE_INCOMPATIBILITY_CODES: Final[frozenset[str]] = frozenset(
    {UNSUPPORTED_MODEL_CODE}
)
"""Only true permanent model incompatibility may populate the negative cache."""

NON_CACHEABLE_REFUSAL_CODES: Final[frozenset[str]] = frozenset(
    {
        "insufficient_memory",
        "out_of_memory",
        "oom",
        "load_refused",
        "cancelled",
        "canceled",
        "timeout",
        "inspect_timeout",
        "load_timeout",
        "busy",
        "settings_invalid",
        "settings_changed",
        "feature_unsupported",
        "prepare_failed",
        "engine_failed",
        "invalid_request",
        "internal",
    }
)
"""Transient, resource, cancellation, timeout and feature refusals (BC6, CM4).

These codes must never be cached as permanent model incompatibilities.
"""

UnsupportedScopeKey = tuple[
    str, str, str | None, str | None, str | None, str | None
]
"""Exact negative-cache scope:
``(build, model_id, artifact_identity, operation, options_digest, node_conditions)``."""


def is_cacheable_incompatibility_code(code: str | None) -> bool:
    """Return whether ``code`` may be stored in the scoped negative cache."""
    if code is None or code in NON_CACHEABLE_REFUSAL_CODES:
        return False
    return code in CACHEABLE_INCOMPATIBILITY_CODES


def unsupported_scope_key(result: NodeEngineLoadResult) -> UnsupportedScopeKey:
    """Return the exact cache scope tuple for ``result``."""
    return (
        result.build,
        result.model_id,
        result.artifact_identity,
        result.operation,
        result.options_digest,
        result.node_conditions,
    )


def scoped_refusal_matches(
    refusal: NodeEngineLoadResult,
    *,
    model_id: str,
    build: str | None = None,
    artifact_identity: str | None = None,
    operation: str | None = None,
    options_digest: str | None = None,
    node_conditions: str | None = None,
) -> bool:
    """Return whether ``refusal`` applies to the requested exact scope.

    Scoped fields recorded on ``refusal`` must match the query when both are
    present. Legacy unscoped entries (where a scope field is ``None``) remain
    backward-compatible for callers that do not stamp that axis.
    """
    if refusal.outcome != "refused" or not is_cacheable_incompatibility_code(
        refusal.code
    ):
        return False
    if build is not None and refusal.build != build:
        return False
    if refusal.model_id != model_id[:256]:
        return False
    if (
        refusal.artifact_identity is not None
        and artifact_identity is not None
        and refusal.artifact_identity != artifact_identity
    ):
        return False
    if (
        refusal.operation is not None
        and operation is not None
        and refusal.operation != operation
    ):
        return False
    if (
        refusal.options_digest is not None
        and options_digest is not None
        and refusal.options_digest != options_digest
    ):
        return False
    return not (
        refusal.node_conditions is not None
        and node_conditions is not None
        and refusal.node_conditions != node_conditions
    )


@final
@dataclass(frozen=True)
class LoadObservation:
    """How one runner's model load ended.

    Attributes:
        outcome: ``loaded`` when the runner became ready, ``refused`` when an
            engine package answered the load with a typed refusal, ``failed``
            when the runner ended while loading for any other reason.
        code: The engine's typed refusal code for ``refused``, else ``None``.
        at_unix_ms: When the runner supervisor saw the load end.
    """

    outcome: Literal["loaded", "refused", "failed"]
    code: str | None
    at_unix_ms: int


def observe_load(
    previous: RunnerStatus, new: RunnerStatus, *, now_unix_ms: int
) -> LoadObservation | None:
    """Read the end of a model load out of one runner status change.

    A runner reports its statuses in order, so a load ended exactly when a
    loading status is followed by ready or by failed. A failure that comes
    from any other status (before the load began, or while serving) is not a
    load result and returns ``None``.

    Args:
        previous: The status the runner held before this change.
        new: The status it now reports.
        now_unix_ms: The wall-clock time to stamp the observation with.

    Returns:
        The observation, or ``None`` when this change does not end a load.
    """
    if not isinstance(previous, _LOAD_PHASES):
        return None
    if isinstance(new, RunnerReady):
        return LoadObservation("loaded", None, now_unix_ms)
    if isinstance(new, RunnerFailed):
        code = engine_load_refusal_code(new.error_message or "")
        return LoadObservation(
            "failed" if code is None else "refused", code, now_unix_ms
        )
    return None


@final
class EngineLoadResults:
    """The newest load result for each engine package build on this node.

    Safe to call from any thread. Bounded: at most ``MAX_NODE_ENGINE_PACKAGES``
    backend tags and ``MAX_REPORTED_ENGINE_BUILDS`` builds per tag, the oldest
    result leaving first; and at most ``MAX_REPORTED_UNSUPPORTED_MODELS``
    scoped unsupported entries per tag, the oldest leaving first.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._results: dict[str, dict[str, NodeEngineLoadResult]] = {}
        self._unsupported: dict[
            str, dict[UnsupportedScopeKey, NodeEngineLoadResult]
        ] = {}

    def record(self, backend_tag: str, result: NodeEngineLoadResult) -> bool:
        """Keep ``result`` unless a newer one for the same build is held.

        Recording the same observation again changes nothing, so a caller may
        report what it currently sees as often as it likes.

        Args:
            backend_tag: The backend tag the load was stamped with.
            result: The load result, which names its build and exact scope.

        Returns:
            Whether the record changed, so the caller knows there is
            something new to report.
        """
        with self._lock:
            builds = self._results.get(backend_tag)
            if builds is None:
                if len(self._results) >= MAX_NODE_ENGINE_PACKAGES:
                    return False
                builds = self._results[backend_tag] = {}
            unsupported_changed = self._note_unsupported(backend_tag, result)
            held = builds.get(result.build)
            if held == result or (
                held is not None and held.at_unix_ms > result.at_unix_ms
            ):
                return unsupported_changed
            builds[result.build] = result
            while len(builds) > MAX_REPORTED_ENGINE_BUILDS:
                oldest = min(builds.values(), key=lambda entry: entry.at_unix_ms)
                del builds[oldest.build]
            return True

    def record_inspect_refusal(
        self, backend_tag: str, result: NodeEngineLoadResult
    ) -> bool:
        """Record a scoped incompatibility from optional ``inspect`` without touching last load.

        Non-cacheable codes (including ``inspect_timeout``, memory pressure,
        cancellation, or transient errors) are ignored and return ``False``.
        """
        if result.outcome != "refused" or not is_cacheable_incompatibility_code(
            result.code
        ):
            return False
        with self._lock:
            if (
                backend_tag not in self._results
                and len(self._results) >= MAX_NODE_ENGINE_PACKAGES
            ):
                return False
            self._results.setdefault(backend_tag, {})
            return self._note_unsupported(backend_tag, result)

    def _note_unsupported(self, backend_tag: str, result: NodeEngineLoadResult) -> bool:
        """Keep or drop the scoped incompatibility answer ``result`` carries. Lock held.

        Only ``unsupported_model`` refusals are remembered, keyed by the exact
        scope tuple ``(build, model_id, artifact_identity, operation,
        options_digest, node_conditions)``. A later ``loaded`` result for the
        same scope (or for a legacy unscoped entry of the same build and model)
        clears it. Any other refusal (memory pressure, OOM, cancellation,
        timeout, feature/settings refusal) says nothing permanent about model
        compatibility and is never stored here.
        """
        models = self._unsupported.setdefault(backend_tag, {})
        key = unsupported_scope_key(result)
        if result.outcome == "loaded":
            removed = False
            exact = models.get(key)
            if exact is not None and exact.at_unix_ms <= result.at_unix_ms:
                del models[key]
                removed = True
            legacy_key: UnsupportedScopeKey = (
                result.build,
                result.model_id,
                None,
                None,
                None,
                None,
            )
            if legacy_key != key:
                legacy = models.get(legacy_key)
                if legacy is not None and legacy.at_unix_ms <= result.at_unix_ms:
                    del models[legacy_key]
                    removed = True
            return removed
        if result.outcome != "refused" or not is_cacheable_incompatibility_code(
            result.code
        ):
            return False
        held = models.get(key)
        if held is not None and held.at_unix_ms >= result.at_unix_ms:
            return False
        models[key] = result
        while len(models) > MAX_REPORTED_UNSUPPORTED_MODELS:
            oldest = min(models, key=lambda entry: models[entry].at_unix_ms)
            del models[oldest]
        return True

    def is_unsupported(
        self,
        backend_tag: str,
        *,
        build: str,
        model_id: str,
        artifact_identity: str | None = None,
        operation: str | None = None,
        options_digest: str | None = None,
        node_conditions: str | None = None,
    ) -> bool:
        """Return whether an exact scoped incompatibility is held for ``backend_tag``."""
        with self._lock:
            entries = tuple(self._unsupported.get(backend_tag, {}).values())
        return any(
            scoped_refusal_matches(
                entry,
                model_id=model_id,
                build=build,
                artifact_identity=artifact_identity,
                operation=operation,
                options_digest=options_digest,
                node_conditions=node_conditions,
            )
            for entry in entries
        )

    def for_tag(self, backend_tag: str) -> tuple[NodeEngineLoadResult, ...]:
        """Return the held results for one backend tag, newest first."""
        with self._lock:
            held = tuple(self._results.get(backend_tag, {}).values())
        return tuple(
            sorted(held, key=lambda entry: (-entry.at_unix_ms, entry.build))
        )

    def unsupported_for_tag(self, backend_tag: str) -> tuple[NodeEngineLoadResult, ...]:
        """Return the scoped incompatibilities builds of one backend tag refused, newest first."""
        with self._lock:
            held = tuple(self._unsupported.get(backend_tag, {}).values())
        return tuple(
            sorted(
                held,
                key=lambda entry: (
                    -entry.at_unix_ms,
                    entry.build,
                    entry.model_id,
                    entry.artifact_identity or "",
                    entry.operation or "",
                    entry.options_digest or "",
                    entry.node_conditions or "",
                ),
            )
        )


PROCESS_ENGINE_LOAD_RESULTS: Final = EngineLoadResults()
"""The record this node's worker writes to. Process-wide because a worker is
replaced at every election change while the node, and what it has learned
about its builds, carries on."""


def with_load_results(
    packages: Sequence[NodeEnginePackage], results: EngineLoadResults
) -> tuple[NodeEnginePackage, ...]:
    """Attach each lane's held load results to the node's package report.

    Only builds the lane still names (its active build or one on disk) are
    attached: a result for a build the node no longer holds describes nothing
    a person can act on. A lane with no result is returned as it came, so a
    node that has loaded nothing reports exactly what it did before.

    Args:
        packages: The node's package report, one entry per lane.
        results: The node's load record.

    Returns:
        The report in the same order, with ``load_results`` and
        ``unsupported_models`` filled in.
    """
    reported: list[NodeEnginePackage] = []
    for package in packages:
        named = {*package.installed_builds, package.build}
        update: dict[str, tuple[NodeEngineLoadResult, ...]] = {}
        held = tuple(
            result
            for result in results.for_tag(package.backend_tag)
            if result.build in named
        )
        if held:
            update["load_results"] = held
        unsupported = tuple(
            result
            for result in results.unsupported_for_tag(package.backend_tag)
            if result.build in named
        )
        if unsupported:
            update["unsupported_models"] = unsupported
        reported.append(package.model_copy(update=update) if update else package)
    return tuple(reported)
