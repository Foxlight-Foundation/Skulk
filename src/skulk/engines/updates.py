"""Separated staging, guarded activation, discovery refresh and operation tracking.

An engine package update has two distinct steps (UP2):
1. ``stage`` resolves one exact ``manifest_digest`` before starting, checks
   host fit and free disk space, verifies trust and the signed manifest, and
   installs the verified archive, adapter and external requirements into a
   side-by-side generation folder without changing ``active.json``.
2. ``activate`` (or the final step of ``update`` / ``rollback``) verifies the
   staged generation on disk, checks non-revoked trust, enforces any
   ``expected_active_build`` and ``pinned_build`` guards under the lane lock,
   and atomically flips ``active.json`` while retaining the previous verified
   build for rollback.

Every operation is tracked by ``operation_id`` in a bounded registry with
idempotent replay, per-``(engine_id, lane)`` serialization, byte-level download
progress, and race-free cancellation (UP3).
"""

import contextlib
import sys
import threading
import time
from collections.abc import Callable, Container
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, final

import httpx

from skulk.engines.actions import (
    EngineActionRefusalCode,
    EngineActionRefusedError,
    change_engine_package,
)
from skulk.engines.inventory import engine_build_fit_refusal
from skulk.engines.on_demand import (
    check_installed_build_not_revoked,
    engine_host_of,
    followed_channels,
    retained_engine_trust_or_none,
)
from skulk.extensions.capability_store import StoreTrustClient
from skulk.extensions.runtime_artifacts import RuntimeTrust
from skulk.provisioning.engine_index import (
    ENGINE_STORE_URL,
    EngineChannel,
    EngineIndexClient,
    EngineIndexEntry,
    EngineIndexRefusedError,
    VerifiedEngineIndex,
    installable_engine_packages,
)
from skulk.provisioning.engine_install import (
    ENGINE_PACKAGES_DIR,
    DirectoryPackageSource,
    HttpPackageSource,
    InstalledEngine,
    InstallProgressCallback,
    activate_engine_generation,
    active_engine_generation,
    install_engine_package,
    installed_engine_generation,
    rollback_engine,
    rollback_engine_generation,
    verify_installed_engine,
)
from skulk.provisioning.engine_packages import (
    MAX_ENGINE_MANIFEST_BYTES,
    EngineHost,
    EngineHostRequirements,
    EngineLane,
    EnginePackageClaims,
    EnginePackageRefusedError,
    check_engine_host,
    engine_host_refusal,
    verify_engine_manifest,
)
from skulk.provisioning.engine_trust import load_engine_trust
from skulk.shared.backends import (
    engine_packages_disabled,
    engine_packages_off_phrase,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import (
    MAX_ENGINE_OPERATIONS,
    MAX_REPORTED_ENGINE_OPERATIONS,
    EnginePackageOperation,
    EnginePackageOperationKind,
    EnginePinAction,
)
from skulk.shared.types.engine_pins import EnginePackagePin
from skulk.shared.types.node_facts import NodeFacts

_MANIFEST_NAME: Final = "manifest.json"
_FETCH_SECONDS: Final = 8.0
_MAX_LANE_LOCKS: Final = 256

OperationUpdateCallback = Callable[[EnginePackageOperation], None]
"""Invoked whenever an operation's phase or progress snapshot changes."""


def _now_unix_ms() -> int:
    return int(time.time() * 1000)


def _manifest_download_bytes(claims: EnginePackageClaims) -> int:
    return (
        claims.archive.size
        + claims.adapter.size
        + sum(req.size for req in claims.external_requirements)
    )


def _check_frozen_adapter(claims: EnginePackageClaims) -> None:
    if claims.adapter.kind == "python" and getattr(sys, "frozen", False):
        raise EnginePackageRefusedError(
            "adapter_python_unsupported",
            "a packaged Skulk build cannot execute a Python adapter",
        )


def _check_claims_fit_host(claims: EnginePackageClaims, host: EngineHost) -> None:
    _check_frozen_adapter(claims)
    refusal = engine_host_refusal(
        EngineHostRequirements(
            platform=claims.platform,
            lane=claims.lane,
            compute_targets=claims.compute_targets,
            skulk_versions=claims.skulk_versions,
            control_protocol=claims.control_protocol,
            python_requires=claims.adapter.python_requires,
        ),
        host,
    )
    if refusal is not None:
        raise refusal


def _fetch_manifest(
    address: str,
    transport: httpx.BaseTransport | None,
    stop: threading.Event,
) -> bytes:
    """Fetch one signed manifest document within ``MAX_ENGINE_MANIFEST_BYTES``."""
    if stop.is_set():
        raise EnginePackageRefusedError("install_cancelled", "installation cancelled")
    received = bytearray()
    try:
        with (
            httpx.Client(
                transport=transport,
                timeout=_FETCH_SECONDS,
                follow_redirects=False,
            ) as client,
            client.stream("GET", address) as response,
        ):
            if response.status_code != 200:
                raise EnginePackageRefusedError(
                    "source_unavailable",
                    f"the engine store answered HTTP {response.status_code} for the manifest",
                )
            for block in response.iter_bytes(65536):
                if stop.is_set():
                    raise EnginePackageRefusedError(
                        "install_cancelled", "installation cancelled"
                    )
                received.extend(block)
                if len(received) > MAX_ENGINE_MANIFEST_BYTES:
                    raise EnginePackageRefusedError(
                        "manifest_invalid", "the manifest document is too large"
                    )
    except (httpx.HTTPError, OSError) as error:
        raise EnginePackageRefusedError(
            "source_unavailable",
            f"the manifest could not be fetched ({type(error).__name__})",
        ) from None
    return bytes(received)


def refresh_engine_discovery(
    *,
    offline: bool = False,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    now: int | None = None,
) -> VerifiedEngineIndex:
    """Refresh engine trust and the signed package index without activating anything.

    Respects ``offline=True`` (verifying only retained caches with zero network
    I/O). Never modifies installed generations or active pointers.
    """
    if engine_packages_disabled():
        raise EnginePackageRefusedError(
            "packages_disabled",
            f"engine packages are turned off on this node ({engine_packages_off_phrase()})",
        )
    current = now if now is not None else int(time.time())
    trust = load_engine_trust(offline=offline, now=current, client=trust_client)
    reader = index_client if index_client is not None else EngineIndexClient()
    index = reader.load(trust, offline=offline, now=current)
    if not offline:
        from skulk.engines.offer_store import refresh_offer_documents

        refresh_offer_documents(reader, index, trust, now=now)
    return index


def resolve_channel_target_build(
    engine_id: str,
    lane: EngineLane,
    facts: NodeFacts,
    *,
    index: VerifiedEngineIndex,
    channels: frozenset[EngineChannel] | None = None,
    platform_name: str | None = None,
) -> EngineIndexEntry:
    """Resolve the followed channel's recommendation to one exact index entry."""
    host = engine_host_of(facts, platform_name=platform_name)
    if host is None:
        raise EngineActionRefusedError(
            "host_unsupported",
            "no engine package is built for this operating system",
        )
    packaged = bool(getattr(sys, "frozen", False))
    chosen = installable_engine_packages(
        index,
        host,
        channels=channels if channels is not None else followed_channels(),
    )
    tag = f"{engine_id.split('.', 1)[1]}-{lane}"
    entry = chosen.get(tag)
    if (
        entry is None
        or entry.engine_id != engine_id
        or entry.lane != lane
        or (packaged and entry.adapter_python_requires is not None)
    ):
        raise EnginePackageRefusedError(
            "generation_missing",
            f"no compatible published build for {engine_id} ({lane}) in the followed channel",
        )
    return entry


def stage_engine_package(
    engine_id: str,
    lane: EngineLane,
    facts: NodeFacts,
    *,
    target_build: str | None = None,
    bundle_path: Path | None = None,
    offline: bool = False,
    stop: threading.Event | None = None,
    progress: InstallProgressCallback | None = None,
    on_target_resolved: Callable[[str, int | None], None] | None = None,
    channels: frozenset[EngineChannel] | None = None,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    transport: httpx.BaseTransport | None = None,
    store_url: str = ENGINE_STORE_URL,
    root: Path = ENGINE_PACKAGES_DIR,
    platform_name: str | None = None,
    now: int | None = None,
) -> InstalledEngine:
    """Stage one verified engine package generation on disk without activating it.

    Supports:
    - Exact ``target_build`` digest or channel resolution to one exact digest
      before starting (UP2).
    - Local signed bundle directory ``bundle_path`` for air-gapped imports (UP4).
    - Idempotent zero-network return when ``target_build`` is already installed
      and passes full integrity, host-fit and non-revoked trust checks.
    - Direct exact-digest store manifest fetching within its validity window
      even after an index recommendation has been pruned/withdrawn, while
      refusing revoked publishers and artifacts (UP2).
    """
    if engine_packages_disabled():
        raise EnginePackageRefusedError(
            "packages_disabled",
            f"engine packages are turned off on this node ({engine_packages_off_phrase()})",
        )
    cancel = stop if stop is not None else threading.Event()
    if cancel.is_set():
        raise EnginePackageRefusedError("install_cancelled", "installation cancelled")
    host = engine_host_of(facts, platform_name=platform_name)
    if host is None:
        raise EngineActionRefusedError(
            "host_unsupported",
            "no engine package is built for this operating system",
        )
    current = now if now is not None else int(time.time())

    # Local signed bundle path (air-gapped or file-carried import, UP4).
    if bundle_path is not None:
        if bundle_path.is_symlink() or not bundle_path.is_dir():
            raise EnginePackageRefusedError(
                "source_unavailable", "the local package bundle folder is not available"
            )
        manifest_file = bundle_path / _MANIFEST_NAME
        if manifest_file.is_symlink() or not manifest_file.is_file():
            raise EnginePackageRefusedError(
                "source_unavailable", "manifest.json is missing from the package bundle"
            )
        try:
            stat_size = manifest_file.stat().st_size
            if stat_size > MAX_ENGINE_MANIFEST_BYTES:
                raise EnginePackageRefusedError(
                    "manifest_invalid", "the manifest document is too large"
                )
            document = manifest_file.read_bytes()
        except OSError:
            raise EnginePackageRefusedError(
                "source_unavailable", "manifest.json could not be read from the bundle"
            ) from None
        trust = load_engine_trust(offline=offline, now=current, client=trust_client)
        package = verify_engine_manifest(document, trust, now=current)
        if (
            package.claims.engine_id != engine_id
            or package.claims.lane != lane
            or (target_build is not None and package.digest != target_build)
        ):
            raise EngineActionRefusedError(
                "build_mismatch",
                "the bundle manifest does not match the requested engine, lane or build digest",
            )
        _check_frozen_adapter(package.claims)
        check_engine_host(package, host)
        total = _manifest_download_bytes(package.claims)
        if on_target_resolved is not None:
            on_target_resolved(package.digest, total)
        return install_engine_package(
            package,
            DirectoryPackageSource(bundle_path),
            root=root,
            stop=cancel,
            progress=progress,
        )

    # Idempotent fast path when an exact target digest is already intact on disk:
    # zero network fetches, while still enforcing host fit and retained revocations.
    if target_build is not None:
        existing_dir = root / engine_id / lane / target_build
        if existing_dir.is_dir() and not existing_dir.is_symlink():
            try:
                existing = verify_installed_engine(existing_dir, deep=True)
            except EnginePackageRefusedError:
                existing = None
            if existing is not None:
                if (
                    existing.claims.engine_id != engine_id
                    or existing.claims.lane != lane
                ):
                    raise EnginePackageRefusedError(
                        "installation_damaged",
                        "the generation on disk belongs to another engine or lane",
                    )
                check_installed_build_not_revoked(
                    existing, retained_engine_trust_or_none(trust_client)
                )
                _check_claims_fit_host(existing.claims, host)
                if on_target_resolved is not None:
                    on_target_resolved(existing.digest, 0)
                return existing

    trust: RuntimeTrust = load_engine_trust(
        offline=offline, now=current, client=trust_client
    )
    if target_build is not None and target_build in trust.revoked_artifacts:
        raise EnginePackageRefusedError(
            "artifact_revoked", "the package or one of its files has been revoked"
        )

    reader = index_client if index_client is not None else EngineIndexClient()
    entry: EngineIndexEntry | None = None
    if target_build is None:
        try:
            index = reader.load(trust, offline=offline, now=current)
        except EngineIndexRefusedError as refused:
            raise EnginePackageRefusedError(
                "source_unavailable", f"{refused.code}: {refused}"
            ) from None
        entry = resolve_channel_target_build(
            engine_id,
            lane,
            facts,
            index=index,
            channels=channels,
            platform_name=platform_name,
        )
        resolved_digest = entry.manifest_digest
        # Re-check disk now that channel recommendation resolved to one exact digest.
        existing_dir = root / engine_id / lane / resolved_digest
        if existing_dir.is_dir() and not existing_dir.is_symlink():
            with contextlib.suppress(EnginePackageRefusedError):
                existing = verify_installed_engine(existing_dir, deep=True)
                if (
                    existing.claims.engine_id == engine_id
                    and existing.claims.lane == lane
                ):
                    check_installed_build_not_revoked(existing, trust)
                    _check_claims_fit_host(existing.claims, host)
                    if on_target_resolved is not None:
                        on_target_resolved(existing.digest, 0)
                    return existing
    else:
        resolved_digest = target_build
        with contextlib.suppress(EngineIndexRefusedError):
            index = reader.load(trust, offline=offline, now=current)
            entry = next(
                (
                    candidate
                    for candidate in index.claims.entries
                    if candidate.manifest_digest == resolved_digest
                    and candidate.engine_id == engine_id
                    and candidate.lane == lane
                ),
                None,
            )

    if offline:
        raise EnginePackageRefusedError(
            "source_unavailable",
            "offline staging requires an already-staged generation or a local signed bundle",
        )

    relative_dir = (
        entry.directory
        if entry is not None
        else f"{engine_id}/{lane}/{resolved_digest}"
    )
    base_url = store_url.rstrip("/") + "/" + relative_dir + "/"
    document = _fetch_manifest(base_url + _MANIFEST_NAME, transport, cancel)
    package = verify_engine_manifest(document, trust, now=current)
    if (
        package.digest != resolved_digest
        or package.claims.engine_id != engine_id
        or package.claims.lane != lane
    ):
        raise EngineActionRefusedError(
            "build_mismatch",
            "the store served a manifest that is not the requested build",
        )
    if (
        entry is not None
        and package.claims.conservative_overhead_bytes
        != entry.conservative_overhead_bytes
    ):
        raise EnginePackageRefusedError(
            "manifest_invalid",
            "the package list and manifest state different memory needs for this build",
        )
    _check_frozen_adapter(package.claims)
    check_engine_host(package, host)
    total = _manifest_download_bytes(package.claims)
    if on_target_resolved is not None:
        on_target_resolved(package.digest, total)
    return install_engine_package(
        package,
        HttpPackageSource(base_url, transport=transport),
        root=root,
        stop=cancel,
        progress=progress,
    )


@final
@dataclass
class _TrackedOperation:
    """Mutable internal lifecycle state for one registered operation."""

    record: EnginePackageOperation
    signature: tuple[object, ...]
    stop: threading.Event
    done: threading.Event
    committing_flip: bool = False
    activation_committed: bool = False


@final
class EngineUpdateService:
    """Bounded, per-lane-serialized engine package operation manager.

    Safe to call from worker threads and async loops concurrently. Retains at
    most ``max_operations`` records, evicting the oldest terminal entries first.
    """

    def __init__(self, *, max_operations: int = MAX_ENGINE_OPERATIONS) -> None:
        self._max_operations: Final = max_operations
        self._lock = threading.Lock()
        self._entries: dict[str, _TrackedOperation] = {}
        self._lane_locks: dict[tuple[str, EngineLane], threading.Lock] = {}
        self._refresh_lock = threading.Lock()

    def _lane_lock(self, engine_id: str, lane: EngineLane) -> threading.Lock:
        with self._lock:
            key = (engine_id, lane)
            lock = self._lane_locks.get(key)
            if lock is None:
                if len(self._lane_locks) >= _MAX_LANE_LOCKS:
                    for old_key, old_lock in list(self._lane_locks.items()):
                        if not old_lock.locked():
                            del self._lane_locks[old_key]
                            break
                lock = self._lane_locks[key] = threading.Lock()
            return lock

    def get_operation(self, operation_id: str) -> EnginePackageOperation | None:
        """Return the current snapshot for ``operation_id``, or ``None``."""
        with self._lock:
            entry = self._entries.get(operation_id)
            return None if entry is None else entry.record

    def list_operations(
        self,
        *,
        node_id: str | None = None,
        limit: int = MAX_REPORTED_ENGINE_OPERATIONS,
    ) -> tuple[EnginePackageOperation, ...]:
        """Return active and recent operations, newest update first."""
        with self._lock:
            records = [
                entry.record
                for entry in self._entries.values()
                if node_id is None or entry.record.node_id == node_id
            ]
        records.sort(
            key=lambda op: (
                op.is_terminal,
                -op.updated_at_unix_ms,
                -op.started_at_unix_ms,
                op.operation_id,
            )
        )
        return tuple(records[:limit])

    def cancel_operation(self, operation_id: str) -> EnginePackageOperation | None:
        """Signal cancellation for ``operation_id`` without undoing committed flips.

        If cancellation arrives before the atomic activation pointer flip, sets
        the operation's ``stop`` event so staging cleans up partial files and
        leaves the active build untouched. If cancellation arrives at or after
        the atomic activation pointer flip, preserves the committed activation
        and reports ``committed_active_build`` (UP3).
        """
        with self._lock:
            entry = self._entries.get(operation_id)
            if entry is None:
                return None
            if entry.record.is_terminal:
                return entry.record
            if entry.committing_flip or entry.activation_committed:
                return entry.record
            entry.stop.set()
            if entry.record.phase == "queued":
                now_ms = _now_unix_ms()
                entry.record = entry.record.model_copy(
                    update={
                        "phase": "cancelled",
                        "error_code": "install_cancelled",
                        "message": "Operation cancelled before starting.",
                        "updated_at_unix_ms": now_ms,
                    }
                )
            return entry.record

    def _register(
        self,
        *,
        operation_id: str,
        node_id: str,
        kind: EnginePackageOperationKind,
        engine_id: str | None,
        lane: EngineLane | None,
        target_build: str | None,
        expected_active_build: str | None,
        require_expected_active_build: bool,
        policy: tuple[object, ...],
    ) -> tuple[_TrackedOperation, bool]:
        """Register a new operation or return an existing one idempotently."""
        signature = (
            node_id,
            kind,
            engine_id,
            lane,
            target_build,
            expected_active_build,
            require_expected_active_build,
            *policy,
        )
        with self._lock:
            existing = self._entries.get(operation_id)
            if existing is not None:
                if existing.signature != signature:
                    raise EngineActionRefusedError(
                        "operation_id_conflict",
                        "operation_id is already registered for a different engine operation",
                    )
                return existing, False
            while len(self._entries) >= self._max_operations:
                evict_id = next(
                    (
                        op_id
                        for op_id, candidate in self._entries.items()
                        if candidate.record.is_terminal
                    ),
                    None,
                )
                if evict_id is None:
                    raise EngineActionRefusedError(
                        "too_many_operations",
                        "too many engine package operations are already running on this node",
                    )
                del self._entries[evict_id]
            now_ms = _now_unix_ms()
            record = EnginePackageOperation(
                operation_id=operation_id,
                node_id=node_id,
                engine_id=engine_id,
                lane=lane,
                kind=kind,
                target_build=target_build,
                expected_active_build=expected_active_build,
                require_expected_active_build=require_expected_active_build,
                phase="queued",
                started_at_unix_ms=now_ms,
                updated_at_unix_ms=now_ms,
            )
            tracked = _TrackedOperation(
                record=record,
                signature=signature,
                stop=threading.Event(),
                done=threading.Event(),
            )
            self._entries[operation_id] = tracked
            return tracked, True

    def _transition(
        self,
        tracked: _TrackedOperation,
        on_update: OperationUpdateCallback | None,
        **changes: object,
    ) -> EnginePackageOperation:
        with self._lock:
            if tracked.record.is_terminal:
                return tracked.record
            changes["updated_at_unix_ms"] = _now_unix_ms()
            tracked.record = tracked.record.model_copy(update=changes)
            snapshot = tracked.record
        if on_update is not None:
            with contextlib.suppress(Exception):
                on_update(snapshot)
        return snapshot

    def run_operation(
        self,
        *,
        operation_id: str,
        node_id: str | NodeId,
        kind: EnginePackageOperationKind,
        facts: NodeFacts,
        engine_id: str | None = None,
        lane: EngineLane | None = None,
        target_build: str | None = None,
        bundle_path: Path | None = None,
        offline: bool = False,
        expected_active_build: str | None = None,
        require_expected_active_build: bool = False,
        pinned_build: str | None = None,
        pin_state: EnginePackagePin | None = None,
        pin_action: EnginePinAction = "keep",
        expected_pin_revision: int | None = None,
        builds_in_use: Container[str] = frozenset(),
        on_update: OperationUpdateCallback | None = None,
        channels: frozenset[EngineChannel] | None = None,
        trust_client: StoreTrustClient | None = None,
        index_client: EngineIndexClient | None = None,
        transport: httpx.BaseTransport | None = None,
        store_url: str = ENGINE_STORE_URL,
        root: Path = ENGINE_PACKAGES_DIR,
        platform_name: str | None = None,
        now: int | None = None,
        request_owner: str | None = None,
        authorize_commit: Callable[[InstalledEngine | None], None] | None = None,
        before_flip_hook: Callable[[], None] | None = None,
        after_flip_hook: Callable[[], None] | None = None,
    ) -> EnginePackageOperation:
        """Execute one engine package operation synchronously (idempotent on ``operation_id``).

        Repeating the same ``operation_id`` waits if the first call is still
        in flight and returns the single authoritative operation record without
        re-running side effects. The optional commit guard receives the build
        being activated, or ``None`` immediately before a removal.
        """
        tracked, is_new = self._register(
            operation_id=operation_id,
            node_id=str(node_id),
            kind=kind,
            engine_id=engine_id,
            lane=lane,
            target_build=target_build,
            expected_active_build=expected_active_build,
            require_expected_active_build=require_expected_active_build,
            policy=(
                request_owner,
                pin_action,
                expected_pin_revision,
                pinned_build,
                bundle_path,
                offline,
            ),
        )
        if not is_new:
            tracked.done.wait(timeout=600.0)
            return tracked.record

        if on_update is not None:
            with contextlib.suppress(Exception):
                on_update(tracked.record)

        try:
            if kind == "refresh":
                with self._refresh_lock:
                    if tracked.stop.is_set():
                        return self._finish_cancelled(tracked, on_update)
                    self._transition(tracked, on_update, phase="verifying_metadata")
                    try:
                        refresh_engine_discovery(
                            offline=offline,
                            trust_client=trust_client,
                            index_client=index_client,
                            now=now,
                        )
                    except EngineIndexRefusedError as refused:
                        return self._finish_failed(
                            tracked, on_update, refused.code, str(refused)
                        )
                    return self._transition(
                        tracked,
                        on_update,
                        phase="completed",
                        message="Engine package discovery refreshed.",
                    )

            if engine_id is None or lane is None:
                return self._finish_failed(
                    tracked,
                    on_update,
                    "manifest_invalid",
                    "engine_id and lane are required for this operation.",
                )

            effective_pin = self._resolve_effective_pin(
                pinned_build=pinned_build,
                pin_state=pin_state,
                pin_action=pin_action,
                expected_pin_revision=expected_pin_revision,
            )

            lane_lock = self._lane_lock(engine_id, lane)
            with lane_lock:
                if tracked.stop.is_set():
                    return self._finish_cancelled(tracked, on_update)

                check_expected = (
                    expected_active_build is not None or require_expected_active_build
                )
                if (
                    kind in ("activate", "rollback", "update", "remove")
                    and authorize_commit
                    and not check_expected
                ):
                    expected_active_build = active_engine_generation(
                        engine_id, lane, root=root
                    )
                    check_expected = True
                if kind in ("activate", "rollback", "update") and check_expected:
                    current_active = active_engine_generation(
                        engine_id, lane, root=root
                    )
                    if current_active != expected_active_build:
                        return self._finish_failed(
                            tracked,
                            on_update,
                            "active_build_changed",
                            "The active engine build changed before this operation started.",
                        )

                if (
                    kind in ("activate", "update")
                    and effective_pin is not None
                    and target_build is not None
                    and target_build != effective_pin
                ):
                    return self._finish_failed(
                        tracked,
                        on_update,
                        "pin_conflict",
                        "This engine lane is pinned to another build.",
                    )

                if kind == "remove":
                    self._transition(tracked, on_update, phase="verifying_metadata")

                    def authorize_removal(_installed: InstalledEngine | None) -> None:
                        # The worker guard can call back into the event loop.
                        # Keep the operation map unlocked until that call returns.
                        if authorize_commit and not tracked.stop.is_set():
                            authorize_commit(None)
                        with self._lock:
                            if tracked.stop.is_set():
                                raise EnginePackageRefusedError(
                                    "install_cancelled", "removal cancelled"
                                )
                            tracked.committing_flip = True

                    change_engine_package(
                        engine_id,
                        lane,
                        "remove",
                        target_build,
                        builds_in_use=builds_in_use,
                        root=root,
                        expected_active_build=expected_active_build,
                        require_expected_active_build=check_expected,
                        authorize_commit=authorize_removal,
                        trust_client=trust_client,
                    )
                    return self._transition(
                        tracked,
                        on_update,
                        phase="completed",
                        message="Engine package build removed.",
                    )

                if kind == "activate":
                    if target_build is None:
                        return self._finish_failed(
                            tracked,
                            on_update,
                            "generation_missing",
                            "activate requires a target build digest.",
                        )
                    return self._activate_installed(
                        tracked,
                        on_update,
                        engine_id=engine_id,
                        lane=lane,
                        target_build=target_build,
                        check_expected=check_expected,
                        expected_active_build=expected_active_build,
                        effective_pin=effective_pin,
                        trust_client=trust_client,
                        root=root,
                        authorize_commit=authorize_commit,
                        before_flip_hook=before_flip_hook,
                        after_flip_hook=after_flip_hook,
                    )

                if kind == "rollback":
                    return self._rollback_installed(
                        tracked,
                        on_update,
                        engine_id=engine_id,
                        lane=lane,
                        target_build=target_build,
                        check_expected=check_expected,
                        expected_active_build=expected_active_build,
                        effective_pin=effective_pin,
                        trust_client=trust_client,
                        root=root,
                        authorize_commit=authorize_commit,
                        before_flip_hook=before_flip_hook,
                        after_flip_hook=after_flip_hook,
                    )

                # kind in ("stage", "update")
                self._transition(tracked, on_update, phase="verifying_metadata")

                def _on_resolved(digest: str, total: int | None) -> None:
                    if (
                        kind == "update"
                        and effective_pin is not None
                        and digest != effective_pin
                    ):
                        raise EngineActionRefusedError(
                            "pin_conflict",
                            "this engine lane is pinned to another build",
                        )
                    self._transition(
                        tracked,
                        on_update,
                        target_build=digest,
                        bytes_total=total,
                    )

                def _on_progress(
                    stage_phase: Literal["downloading", "unpacking"],
                    downloaded: int,
                    total: int,
                ) -> None:
                    self._transition(
                        tracked,
                        on_update,
                        phase=stage_phase,
                        bytes_downloaded=downloaded,
                        bytes_total=total,
                    )

                staged = stage_engine_package(
                    engine_id,
                    lane,
                    facts,
                    target_build=target_build,
                    bundle_path=bundle_path,
                    offline=offline,
                    stop=tracked.stop,
                    progress=_on_progress,
                    on_target_resolved=_on_resolved,
                    channels=channels,
                    trust_client=trust_client,
                    index_client=index_client,
                    transport=transport,
                    store_url=store_url,
                    root=root,
                    platform_name=platform_name,
                    now=now,
                )
                if tracked.stop.is_set():
                    return self._finish_cancelled(tracked, on_update)

                if kind == "stage":
                    return self._transition(
                        tracked,
                        on_update,
                        target_build=staged.digest,
                        phase="completed",
                        message="Engine package build staged without changing active selection.",
                    )

                # kind == "update": stage succeeded, now perform guarded activation!
                return self._activate_installed(
                    tracked,
                    on_update,
                    engine_id=engine_id,
                    lane=lane,
                    target_build=staged.digest,
                    check_expected=check_expected,
                    expected_active_build=expected_active_build,
                    effective_pin=effective_pin,
                    trust_client=trust_client,
                    root=root,
                    authorize_commit=authorize_commit,
                    before_flip_hook=before_flip_hook,
                    after_flip_hook=after_flip_hook,
                )
        except EnginePackageRefusedError as refused:
            if refused.code == "install_cancelled":
                return self._finish_cancelled(tracked, on_update)
            return self._finish_failed(
                tracked, on_update, refused.code, refused.message
            )
        except EngineActionRefusedError as refused:
            return self._finish_failed(
                tracked, on_update, refused.code, refused.message
            )
        except Exception:  # noqa: BLE001 - convert unexpected runtime errors into bounded record
            return self._finish_failed(
                tracked,
                on_update,
                "change_failed",
                "The engine package operation failed unexpectedly; check the node log.",
            )
        finally:
            tracked.done.set()

    def _resolve_effective_pin(
        self,
        *,
        pinned_build: str | None,
        pin_state: EnginePackagePin | None,
        pin_action: EnginePinAction,
        expected_pin_revision: int | None,
    ) -> str | None:
        cur_rev = 0 if pin_state is None else pin_state.revision
        cur_pin = pinned_build if pin_state is None else pin_state.pinned_build
        if expected_pin_revision is not None and expected_pin_revision != cur_rev:
            raise EngineActionRefusedError(
                "pin_revision_conflict",
                "the lane's pin revision changed before this operation started",
            )
        if pin_action != "keep":
            if expected_pin_revision is None:
                raise EngineActionRefusedError(
                    "pin_revision_conflict",
                    "changing or clearing a pin requires expected_pin_revision",
                )
            return None
        return cur_pin

    def _activate_installed(
        self,
        tracked: _TrackedOperation,
        on_update: OperationUpdateCallback | None,
        *,
        engine_id: str,
        lane: EngineLane,
        target_build: str,
        check_expected: bool,
        expected_active_build: str | None,
        effective_pin: str | None,
        trust_client: StoreTrustClient | None,
        root: Path,
        authorize_commit: Callable[[InstalledEngine], None] | None,
        before_flip_hook: Callable[[], None] | None,
        after_flip_hook: Callable[[], None] | None,
    ) -> EnginePackageOperation:
        if engine_packages_disabled():
            raise EnginePackageRefusedError(
                "packages_disabled",
                f"engine packages are turned off on this node ({engine_packages_off_phrase()})",
            )
        self._transition(
            tracked,
            on_update,
            target_build=target_build,
            phase="activating",
        )
        installed = installed_engine_generation(
            engine_id, lane, target_build, root=root
        )
        if installed.claims.engine_id != engine_id or installed.claims.lane != lane:
            raise EnginePackageRefusedError(
                "installation_damaged",
                "that build belongs to another engine or accelerator class",
            )
        check_installed_build_not_revoked(
            installed, retained_engine_trust_or_none(trust_client)
        )
        unfit = engine_build_fit_refusal(installed.claims)
        if unfit is not None:
            raise EnginePackageRefusedError(
                unfit, "this Skulk version cannot run that build"
            )
        if before_flip_hook is not None:
            before_flip_hook()

        def _commit_guard(current_active: str | None, new_active: str) -> None:
            if check_expected and current_active != expected_active_build:
                raise EngineActionRefusedError(
                    "active_build_changed",
                    "the active engine build changed before activation committed",
                )
            if effective_pin is not None and new_active != effective_pin:
                raise EngineActionRefusedError(
                    "pin_conflict",
                    "this engine lane is pinned to another build",
                )
            with self._lock:
                if tracked.stop.is_set():
                    raise EnginePackageRefusedError(
                        "install_cancelled", "installation cancelled"
                    )
                if authorize_commit:
                    authorize_commit(installed)
                tracked.committing_flip = True

        activate_engine_generation(
            engine_id,
            lane,
            target_build,
            root=root,
            before_commit=_commit_guard,
        )
        with self._lock:
            tracked.activation_committed = True
            tracked.committing_flip = False
        if after_flip_hook is not None:
            after_flip_hook()
        return self._transition(
            tracked,
            on_update,
            target_build=target_build,
            committed_active_build=target_build,
            phase="completed",
            message="Engine package build activated.",
        )

    def _rollback_installed(
        self,
        tracked: _TrackedOperation,
        on_update: OperationUpdateCallback | None,
        *,
        engine_id: str,
        lane: EngineLane,
        target_build: str | None,
        check_expected: bool,
        expected_active_build: str | None,
        effective_pin: str | None,
        trust_client: StoreTrustClient | None,
        root: Path,
        authorize_commit: Callable[[InstalledEngine], None] | None,
        before_flip_hook: Callable[[], None] | None,
        after_flip_hook: Callable[[], None] | None,
    ) -> EnginePackageOperation:
        if engine_packages_disabled():
            raise EnginePackageRefusedError(
                "packages_disabled",
                f"engine packages are turned off on this node ({engine_packages_off_phrase()})",
            )
        self._transition(tracked, on_update, phase="activating")
        earlier = rollback_engine_generation(engine_id, lane, root=root)
        if earlier is None or (target_build is not None and target_build != earlier):
            raise EnginePackageRefusedError(
                "generation_missing", "there is no such earlier build to return to"
            )
        installed = installed_engine_generation(engine_id, lane, earlier, root=root)
        if installed.claims.engine_id != engine_id or installed.claims.lane != lane:
            raise EnginePackageRefusedError(
                "installation_damaged",
                "that build belongs to another engine or accelerator class",
            )
        check_installed_build_not_revoked(
            installed, retained_engine_trust_or_none(trust_client)
        )
        unfit = engine_build_fit_refusal(installed.claims)
        if unfit is not None:
            raise EnginePackageRefusedError(
                unfit, "this Skulk version cannot run that build"
            )
        if before_flip_hook is not None:
            before_flip_hook()

        def _commit_guard(current_active: str | None, new_active: str) -> None:
            if check_expected and current_active != expected_active_build:
                raise EngineActionRefusedError(
                    "active_build_changed",
                    "the active engine build changed before rollback committed",
                )
            if new_active != earlier or (
                target_build is not None and new_active != target_build
            ):
                raise EnginePackageRefusedError(
                    "generation_missing",
                    "there is no such earlier build to return to",
                )
            if effective_pin is not None and new_active != effective_pin:
                raise EngineActionRefusedError(
                    "pin_conflict",
                    "this engine lane is pinned to another build",
                )
            with self._lock:
                if tracked.stop.is_set():
                    raise EnginePackageRefusedError(
                        "install_cancelled", "installation cancelled"
                    )
                if authorize_commit:
                    authorize_commit(installed)
                tracked.committing_flip = True

        rolled = rollback_engine(
            engine_id,
            lane,
            root=root,
            before_commit=_commit_guard,
        )
        with self._lock:
            tracked.activation_committed = True
            tracked.committing_flip = False
        if after_flip_hook is not None:
            after_flip_hook()
        return self._transition(
            tracked,
            on_update,
            target_build=rolled.digest,
            committed_active_build=rolled.digest,
            phase="completed",
            message="Engine package rolled back to previous verified build.",
        )

    def _finish_cancelled(
        self,
        tracked: _TrackedOperation,
        on_update: OperationUpdateCallback | None,
    ) -> EnginePackageOperation:
        return self._transition(
            tracked,
            on_update,
            phase="cancelled",
            error_code="install_cancelled",
            message="Engine package operation cancelled; active selection unchanged.",
        )

    def _finish_failed(
        self,
        tracked: _TrackedOperation,
        on_update: OperationUpdateCallback | None,
        code: str | EngineActionRefusalCode,
        detail: str,
    ) -> EnginePackageOperation:
        safe_code = code if code else "change_failed"
        return self._transition(
            tracked,
            on_update,
            phase="failed",
            error_code=safe_code,
            message=detail[:512],
        )


PROCESS_ENGINE_UPDATES: Final = EngineUpdateService()
"""Process-wide engine package operation service for this node's worker."""
