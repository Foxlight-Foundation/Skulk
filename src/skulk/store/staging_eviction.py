"""Staging-cache eviction with recency and free-space safety.

The staging directory holds node-local copies of store-served models. Left
unmanaged it grows without bound — every model ever staged survives both
instance deletion and node crashes (58-70 GB piles observed; one node died
of a full disk during the 2026-06-06 launch smoke).

The policy here is deliberately a single mechanism:

* A staged model is an **eviction candidate** when no live runner uses it
  (including as a companion — an MTP sidecar or assistant of an active
  model is in use even though no instance names it directly).
* Candidates are kept, newest-first by last use, up to the
  ``staging_keep_recent_gb`` grace budget; everything beyond it is
  deleted. The grace budget exists because node deaths, restarts, and
  repeated place/delete cycles of the same model should not re-pay the
  staging copy every time.
* Before a new store-backed download, the same least-recently-used
  eviction mechanism may override that grace budget to make room for the
  incoming model while preserving operating-system headroom.

Lifecycle enforcement runs at instance deactivation and node startup
(which reconciles orphans left by a crashed session). Capacity enforcement
runs immediately before a store-backed download.
"""

import contextlib
import os
import shutil
import time
from pathlib import Path
from typing import Literal

from loguru import logger
from pydantic import Field

from skulk.shared.models.model_cards import (
    ModelId,
    unregister_installed_card_record,
)
from skulk.store.installed_cards import (
    LIBRARY_SOURCE_MARKER,
    VerifiedDetachedInstalledCardCache,
    native_source_id,
    read_installed_card_with_fallback,
    verify_installed_card,
)
from skulk.utils.pydantic_ext import CamelCaseModel

LAST_USED_MARKER_FILENAME = ".last_used"
"""Marker file touched whenever a staged model is resolved for loading.

Directory mtimes change on content writes, not reads, so without the
marker a model staged long ago but used constantly would look idle to the
LRU ordering."""

MINIMUM_STAGING_FREE_DISK_BYTES = 10 * 1024**3
"""Free space Skulk preserves after staging an incoming model.

The staging cache contains reproducible copies while the rest of the volume
contains the operating system, logs, package caches, and user data. Keeping
10 GiB uncommitted prevents an otherwise successful model copy from leaving
the host at the filesystem's hard-stop boundary.
"""

STORE_REGISTRY_INDEX = "registry.json"
"""The index file at the root of every model store (``ModelStore``'s
``{store_path}/registry.json``). Staging folders never hold one, so its presence
marks a folder whose contents are canonical store copies."""


def holds_model_store(directory: Path, *, include_contents: bool = True) -> bool:
    """Return whether *directory* is, lies inside, or contains a model store.

    Staging cleanup and eviction must never delete the canonical copies a model
    store holds. A node may point its staging folder at the store to load models
    straight from it, on the store host or through a shared volume on another
    machine, and a node that is not the store host has no local store root to
    compare against. The store's own index file identifies it on any node.
    Blocking file-system work: call it off the event loop.

    Args:
        directory: A folder about to be cleared or removed.
        include_contents: Also look below *directory*. A folder removed as a
            whole needs this, since a store may sit at any depth inside it. A
            root whose entries are each checked before removal does not.

    Returns:
        True when *directory* or one of its parents holds a store index, or,
        with *include_contents*, when any folder below it does.
    """
    resolved = directory.expanduser().resolve()
    if any(
        (candidate / STORE_REGISTRY_INDEX).is_file()
        for candidate in (resolved, *resolved.parents)
    ):
        return True
    if not include_contents:
        return False
    # os.walk does not follow symbolic links, matching shutil.rmtree, which
    # removes a link without touching what it points to.
    return any(STORE_REGISTRY_INDEX in files for _, _, files in os.walk(resolved))


STARTUP_RECENT_USE_GRACE_SECONDS = 30 * 60
"""How recently a staged model must have been used to survive startup.

At startup no runner exists and the node's id is new, so nothing can say
which staged models were serving. A worker refreshes the recency marker of
every in-use model each minute, so a model used within this window was
almost certainly serving when the previous process stopped, and a restart or
a master change is about to place it again. The window covers a slow
restart, such as an update that rebuilds native bindings; a model idle for
longer competes for the grace budget as usual.
"""


class StagingCapacityError(RuntimeError):
    """Raised before transfer when staging cannot preserve disk headroom."""


class StagedModelInfo(CamelCaseModel):
    """One staged model directory, as seen by eviction and the storage API."""

    model_id: str
    """Model ID in repo form (``org/name``), reconstructed from the
    directory name."""

    directory: str
    """Absolute path of the staged copy."""

    size_bytes: int
    """Total size of all files in the staged copy."""

    last_used_epoch_seconds: float
    """Best-known last-use time: the ``.last_used`` marker when present,
    else the directory mtime."""

    in_use: bool = False
    """True when a live runner currently uses this model (directly or as a
    companion). In-use models are never eviction candidates."""

    installed_identity: str | None = None
    """Durable installed generation identity, when a sidecar is present."""

    manifest_sha256: str | None = None
    """Canonical file-manifest digest used for replica deduplication."""

    verification_state: str | None = None
    """Evidence level binding this copy to its retained card."""

    manifest_complete: bool = False
    """Whether every sidecar manifest path and size is present."""

    artifact_role: str | None = None
    """Base or companion role represented by this cache directory."""

    owner_model_id: str | None = None
    """Owning base model for companion artifacts."""

    native_source_id: str | None = None
    """Content identity of a native music component, whatever name it is under."""

    owner_card_id: str | None = None
    """Immutable owning card identity for a companion artifact."""

    registry_card_id: str | None = None
    """Registry identity retained by the artifact's full effective card."""

    location_kind: Literal["store_local", "node_cache"] = "node_cache"
    """Whether this directory is canonical-store-local or a node cache."""

    from_library: bool = False
    """True when this copy was staged from a Sovereign Library, which keeps the
    durable one. Store reconciliation never imports it."""


def model_id_from_staging_directory_name(directory_name: str) -> str:
    """Best-effort inverse of the ``org--name`` directory sanitization.

    Display/reporting only — the inverse is ambiguous when a repo name
    itself contains ``--`` next to the separator, so MATCHING never uses
    it: in-use checks compare forward-sanitized directory names instead
    (see ``list_staged_models``).
    """
    return directory_name.replace("--", "/", 1)


def staging_directory_name(model_id: str) -> str:
    """Forward sanitization for staging directory names (``org--name``)."""
    return model_id.replace("/", "--")


def touch_last_used(staged_model_directory: Path) -> None:
    """Record that a staged model was just resolved for loading.

    Best-effort: a failed touch only weakens LRU ordering, it must never
    interfere with the load path.
    """
    with contextlib.suppress(OSError):
        (staged_model_directory / LAST_USED_MARKER_FILENAME).touch()


def _directory_size_bytes(directory: Path) -> int:
    total = 0
    for file_path in directory.rglob("*"):
        try:
            if file_path.is_file():
                total += file_path.stat().st_size
        except OSError:
            continue
    return total


def staged_model_size_bytes(staging_root: Path, model_id: str) -> int:
    """Return the bytes already present for one resumable staged model."""
    directory = staging_root / staging_directory_name(model_id)
    if not directory.is_dir():
        return 0
    return _directory_size_bytes(directory)


def _last_used_epoch_seconds(directory: Path) -> float:
    marker = directory / LAST_USED_MARKER_FILENAME
    try:
        if marker.exists():
            return marker.stat().st_mtime
        return directory.stat().st_mtime
    except OSError:
        return 0.0


def list_staged_models(
    staging_root: Path,
    in_use_model_ids: frozenset[str] = frozenset(),
    verified_detached_cache: VerifiedDetachedInstalledCardCache | None = None,
) -> list[StagedModelInfo]:
    """Inventory the staging directory, newest-used first.

    ``in_use_model_ids`` are repo-form IDs (``org/name``) of models a live
    runner currently depends on — including companion repos of active
    models. ``verified_detached_cache`` avoids rehashing stable read-only
    artifacts for periodic operator telemetry after their initial full check.
    """
    if not staging_root.is_dir():
        return []
    # In-use matching is by forward-sanitized DIRECTORY name: the inverse
    # mapping is ambiguous for ids with "--" near the separator, and a
    # mis-match here could evict a live model's files.
    in_use_directory_names = {
        staging_directory_name(model_id) for model_id in in_use_model_ids
    }
    staged: list[StagedModelInfo] = []
    for entry in staging_root.iterdir():
        if not entry.is_dir():
            continue
        inferred_model_id = model_id_from_staging_directory_name(entry.name)
        try:
            installed = read_installed_card_with_fallback(
                entry,
                verified_detached_cache=verified_detached_cache,
            )
        except (OSError, ValueError):
            installed = None
        manifest_complete = (
            verify_installed_card(entry, installed) if installed is not None else False
        )
        staged.append(
            StagedModelInfo(
                model_id=(
                    installed.artifact_model_id
                    if installed is not None
                    else inferred_model_id
                ),
                directory=str(entry),
                size_bytes=_directory_size_bytes(entry),
                last_used_epoch_seconds=_last_used_epoch_seconds(entry),
                in_use=entry.name in in_use_directory_names,
                installed_identity=(
                    installed.installed_identity if installed is not None else None
                ),
                manifest_sha256=(
                    installed.manifest_sha256 if installed is not None else None
                ),
                verification_state=(
                    installed.verification if installed is not None else "unresolved"
                ),
                manifest_complete=manifest_complete,
                from_library=(entry / LIBRARY_SOURCE_MARKER).is_file(),
                artifact_role=(
                    installed.artifact_role if installed is not None else None
                ),
                owner_model_id=(
                    installed.owner_model_id if installed is not None else None
                ),
                native_source_id=(
                    native_source_id(installed) if installed is not None else None
                ),
                owner_card_id=(
                    installed.owner_card_id if installed is not None else None
                ),
                registry_card_id=(
                    installed.model_card.registry_card_id
                    if installed is not None
                    else None
                ),
            )
        )
    staged.sort(key=lambda info: info.last_used_epoch_seconds, reverse=True)
    return staged


class StagingEvictionReport(CamelCaseModel):
    """Result of one budget enforcement pass."""

    evicted_model_ids: list[str] = Field(default_factory=list)
    evicted_bytes: int = 0
    retained_candidate_bytes: int = 0
    """Bytes of not-in-use staged data kept under the grace budget."""
    required_free_bytes: int = 0
    """Free bytes the caller required after eviction."""
    free_bytes_before: int | None = None
    """Filesystem free bytes before capacity-driven eviction, when requested."""
    free_bytes_after: int | None = None
    """Filesystem free bytes after capacity-driven eviction, when requested."""
    capacity_satisfied: bool = True
    """Whether the requested free-space target was reached."""


def _filesystem_free_bytes(path: Path) -> int:
    """Return free bytes for ``path`` or its nearest existing parent."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _remove_staged_model(
    info: StagedModelInfo,
    report: StagingEvictionReport,
    *,
    reason: str,
) -> bool:
    """Remove one idle staged model and record the successful reclamation."""
    try:
        shutil.rmtree(info.directory)
    except OSError as error:
        logger.warning(f"Staging eviction could not remove {info.directory}: {error}")
        return False
    report.evicted_model_ids.append(info.model_id)
    report.evicted_bytes += info.size_bytes
    if info.installed_identity is not None:
        # An unresolved directory has no durable association with this alias.
        # Clearing the process-wide record in that case could discard valid
        # installed truth loaded from a different configured model root.
        unregister_installed_card_record(ModelId(info.model_id))
    age_hours = (time.time() - info.last_used_epoch_seconds) / 3600
    logger.info(
        f"Evicted staged model {info.model_id} "
        f"({info.size_bytes / 2**30:.1f} GiB, last used "
        f"~{age_hours:.1f}h ago) — {reason}"
    )
    return True


def enforce_staging_budget(
    staging_root: Path,
    keep_recent_bytes: int,
    in_use_model_ids: frozenset[str] = frozenset(),
    *,
    required_free_bytes: int = 0,
    enforce_recent_budget: bool = True,
    protect_used_since: float | None = None,
) -> StagingEvictionReport:
    """Evict idle staged models to enforce recency and free-space constraints.

    In-use models are never touched, and neither is anything in a model
    store: a staging root that is (or lies inside) a store evicts nothing, and a
    staged folder with a store anywhere inside it is skipped. When
    ``enforce_recent_budget`` is true,
    candidates are retained newest-first until the grace budget is spent and
    the older tail is deleted. With a budget of 0 this is strict
    evict-on-deactivate. A model last used at or after ``protect_used_since``
    (epoch seconds) is treated as in use, whatever its size; the startup pass
    uses it to keep what was serving when the previous process stopped.

    When ``required_free_bytes`` is non-zero, least-recently-used retained
    candidates are also removed until the filesystem reaches that target.
    This pressure pass intentionally overrides the warm-cache grace budget,
    but never the in-use set. Deletion failures are logged and skipped.
    """
    if keep_recent_bytes < 0:
        raise ValueError("keep_recent_bytes must be non-negative")
    if required_free_bytes < 0:
        raise ValueError("required_free_bytes must be non-negative")

    report = StagingEvictionReport(required_free_bytes=required_free_bytes)
    initial_free_bytes: int | None = None
    if required_free_bytes:
        initial_free_bytes = _filesystem_free_bytes(staging_root)
        report.free_bytes_before = initial_free_bytes
        report.free_bytes_after = initial_free_bytes
        report.capacity_satisfied = initial_free_bytes >= required_free_bytes
        # Capacity-only admission is the hot path before every store transfer.
        # A healthy filesystem needs no LRU inventory or recursive size walks.
        if report.capacity_satisfied and not enforce_recent_budget:
            return report

    # A staging folder that is (or lies inside) a model store holds the
    # cluster's canonical copies: evict nothing. A capacity caller then sees
    # the unmet free-space target and fails before writing, as a store
    # download does rather than free space.
    if holds_model_store(staging_root, include_contents=False):
        logger.warning(
            f"Staging eviction skipped: {staging_root} holds model store files, "
            "which are never evicted. Set a separate staging path if this node "
            "should have a managed staging cache."
        )
        return report

    candidates = [
        info
        for info in list_staged_models(staging_root, in_use_model_ids)
        if not info.in_use
        and (
            protect_used_since is None
            or info.last_used_epoch_seconds < protect_used_since
        )
        and not holds_model_store(Path(info.directory))
    ]

    retained: list[StagedModelInfo] = []
    over_budget: list[StagedModelInfo] = []
    retained_bytes = 0
    for info in candidates:
        if (
            not enforce_recent_budget
            or retained_bytes + info.size_bytes <= keep_recent_bytes
        ):
            retained.append(info)
            retained_bytes += info.size_bytes
            continue
        over_budget.append(info)

    for info in reversed(over_budget):
        _remove_staged_model(
            info,
            report,
            reason=(
                "staging held to the "
                f"{keep_recent_bytes / 2**30:.0f} GiB recent-use budget"
            ),
        )

    if required_free_bytes:
        free_bytes = (
            initial_free_bytes
            if initial_free_bytes is not None
            else _filesystem_free_bytes(staging_root)
        )
        for info in reversed(retained):
            if free_bytes >= required_free_bytes:
                break
            if _remove_staged_model(
                info,
                report,
                reason=(
                    "free-space pressure required "
                    f"{required_free_bytes / 2**30:.1f} GiB before staging"
                ),
            ):
                retained_bytes -= info.size_bytes
                free_bytes = _filesystem_free_bytes(staging_root)
        report.free_bytes_after = _filesystem_free_bytes(staging_root)
        report.capacity_satisfied = report.free_bytes_after >= required_free_bytes

    report.retained_candidate_bytes = retained_bytes
    return report
