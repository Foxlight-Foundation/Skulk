# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""
ModelStoreClient — HTTP client for staging model shards from the store host.
ModelStoreDownloader — ShardDownloader wrapper that intercepts ensure_shard().

Overview
--------
This module contains two closely related classes:

``ModelStoreClient``
    Knows how to talk to a :class:`~skulk.store.model_store_server.ModelStoreServer`
    and copy model files to a node-local staging directory.  Used by both
    the :class:`ModelStoreDownloader` (download path) and the
    :class:`~skulk.worker.main.Worker` (eviction path).

``ModelStoreDownloader``
    A :class:`~skulk.download.shard_downloader.ShardDownloader` implementation
    that wraps Skulk's standard ``ResumableShardDownloader`` and intercepts
    ``ensure_shard()`` to stage from the store instead of HuggingFace.  If
    the model is not yet in the store and ``allow_hf_fallback`` is ``True``,
    it falls through to the inner downloader transparently.

How staging works
-----------------
1. At inference time, the worker's ``DownloadCoordinator`` calls
   ``ensure_shard(shard)`` on the downloader.
2. ``ModelStoreDownloader.ensure_shard()`` asks the store client whether the
   model is available (HTTP ``GET /models/{id}/files``).
3. **Model in store**: ``stage_shard()`` downloads all model files to the
   node-local staging directory (``~/.skulk/staging/<org>--<model>/`` by
   default).  Files are downloaded with HTTP ``Range`` resume support — if the
   process is interrupted, the next call picks up where it left off.
4. **Model not in store + HF fallback enabled**: delegates to the inner
   ``ResumableShardDownloader``, which downloads from HuggingFace as normal.
5. **Model not in store + HF fallback disabled**: raises
   :class:`ModelNotInStoreError` (use for air-gapped clusters).
6. MLX receives the local staging path and loads from the filesystem.  It
   has no knowledge of the store.

Store host optimisation
-----------------------
When this node IS the store host (``local_store_path`` is set in the
constructor), ``stage_shard()`` hardlinks immutable files on the same
filesystem and falls back to ``shutil.copy2()`` when linking is unavailable,
instead of making an HTTP round-trip over loopback. If ``node_cache_path`` in
``skulk.yaml`` is the same path as ``store_path``, a pinned model is loaded
directly from its revision-qualified canonical directory so pinned bytes never
occupy mutable-main's normalized path.

Eviction
--------
At instance deactivation and node startup, the worker holds idle staging to
its configured recent-use budget. Before each new store-backed download, it
also serializes exact artifact admission with transfer and evicts
least-recently-used idle copies when needed to fit the additional physical
bytes plus operating-system headroom. This capacity safety pass applies even
when lifecycle cleanup is disabled; live runners, active base-plus-companion
transactions, and incoming partial data remain protected. The canonical copy
in the store is **never touched**.

Resume protocol
---------------
Each file is downloaded to a ``<filename>.partial`` temporary file.  On
completion the partial is atomically renamed to the final filename.  On
retry the client checks for an existing partial and sends a
``Range: bytes=<size>-`` header to resume from that offset.  If the final
file already exists (from a previous complete run), the file is skipped.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import shutil
import time
from collections.abc import Awaitable
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator, Callable, TypeVar, cast, final
from urllib.parse import quote, urlencode

import aiohttp
from loguru import logger

from skulk.download.download_utils import (
    companion_download_specs,
    create_http_session,
    same_repo_served_draft_files,
    selected_gguf_group_complete,
)
from skulk.download.shard_downloader import ShardDownloader
from skulk.shared import constants
from skulk.shared.models.remote_code_approval import require_remote_code_approval
from skulk.shared.types.memory import Memory
from skulk.shared.types.worker.downloads import RepoDownloadProgress
from skulk.shared.types.worker.shards import ShardMetadata
from skulk.store.config import DEFAULT_MODEL_STORE_PORT, StagingNodeConfig
from skulk.store.installed_cards import (
    INSTALLED_CARD_RELATIVE_PATH,
    LIBRARY_SOURCE_MARKER,
    InstalledArtifactRole,
    InstalledCardRecord,
    VerifiedDetachedInstalledCardCache,
    build_installed_card_record,
    companion_artifact_role,
    installed_artifact_directory,
    installed_card_matches,
    installed_companion_matches,
    read_installed_card_with_fallback,
    require_registry_installed_artifact,
    unlink_relative_artifact_path_without_following,
    verify_installed_file,
    write_installed_card_with_fallback,
)
from skulk.store.library_source import (
    LibrarySource,
    LibraryTransferError,
    stage_library_artifact,
)
from skulk.store.staging_eviction import (
    MINIMUM_STAGING_FREE_DISK_BYTES,
    touch_last_used,
)
from skulk.utils.fs import make_folders_below, run_to_end

if TYPE_CHECKING:
    from skulk.shared.models.model_cards import ModelCard

_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB per read/write chunk
_CONNECT_TIMEOUT = 10.0  # seconds — abort if store host unreachable
_READ_TIMEOUT = 120.0  # seconds — abort if no data for 2 minutes
_STORE_HTTP_RETRY_ATTEMPTS = 12
# The availability probe is the reachability DECISION point: a
# store-unreachable node should reach its HF-fallback answer in seconds, not
# ride the full minute-long budget meant for transient route flaps mid
# transfer (#657). Three attempts still absorb a one-off connect blip.
_STORE_PROBE_RETRY_ATTEMPTS = 3
# Download-status polls tolerate route flaps (the transfer budget's
# rationale), but a store that stops ANSWERING for this many consecutive
# polls (~1 minute at the default 5s interval) is unreachable, not stalled;
# without this bound the stall clock would grind for its full multi-hour
# budget before failing with a misleading "no progress" error (#657 review).
_STORE_POLL_UNREACHABLE_THRESHOLD = 12
_STORE_HTTP_RETRY_BASE_SECONDS = 0.5
_STORE_HTTP_RETRY_MAX_DELAY_SECONDS = 8.0
# The failure classes that mean the store never answered OR stopped
# delivering: connect failures, timeouts, and mid-body transfer dropouts
# (aiohttp.ClientPayloadError, a route that died while the body streamed —
# the mid-transfer shape the fallback explicitly promises to cover).
# aiohttp.ClientError is broader still: it also covers response-level
# errors (ContentTypeError, status errors) where the store answered with a
# bad reply — a store bug, not unreachability — and those must never divert
# a node onto the direct-HF fallback, which exists solely for stores the
# node cannot reach (#657 review).
_STORE_CONNECTION_ERRORS = (
    aiohttp.ClientConnectionError,
    aiohttp.ClientPayloadError,
    TimeoutError,
    asyncio.TimeoutError,
)
_T = TypeVar("_T")
StagingCapacityPreflight = Callable[[int], Awaitable[None]]
"""Async check run with the exact physical bytes a staging transfer will add."""

_SOURCE_REVISION_MARKER = ".skulk-source-revision"
_SOURCE_REVISION_STAGING_MARKER = ".skulk-source-revision-staging"


def _staged_generation_matches(
    model_directory: Path,
    *,
    artifact_model_id: str,
    requested_card: ModelCard,
    owner_card: ModelCard | None,
    artifact_role: InstalledArtifactRole,
    verified_detached_cache: VerifiedDetachedInstalledCardCache | None = None,
) -> bool:
    """Return whether local bytes carry the requested durable generation.

    A valid installed-card sidecar is authoritative even when an older and a
    newer card share one immutable source revision. Revision-marker matching is
    retained only for legacy directories that genuinely predate sidecars.
    """

    try:
        installed = read_installed_card_with_fallback(
            model_directory,
            verified_detached_cache=verified_detached_cache,
        )
    except (OSError, ValueError):
        return False
    if installed is not None:
        if owner_card is not None:
            return installed_companion_matches(
                model_directory,
                artifact_model_id=artifact_model_id,
                owner_card=owner_card,
                artifact_role=artifact_role,
                verified_detached_cache=verified_detached_cache,
            )
        if requested_card.registry_card_id is not None:
            try:
                require_registry_installed_artifact(
                    model_directory,
                    requested_card,
                    verified_detached_cache=verified_detached_cache,
                )
            except PermissionError:
                return False
            return True
        return installed_card_matches(
            model_directory,
            requested_card,
            verified_detached_cache=verified_detached_cache,
        )
    return _staged_source_revision_matches(
        model_directory, requested_card.source_revision
    )


def _completed_staged_generation_differs(
    model_directory: Path,
    *,
    artifact_model_id: str,
    requested_card: ModelCard,
    owner_card: ModelCard | None,
    artifact_role: InstalledArtifactRole,
    verified_detached_cache: VerifiedDetachedInstalledCardCache | None = None,
) -> bool:
    """Return whether a completed local generation must be transactionally replaced."""

    try:
        installed = read_installed_card_with_fallback(
            model_directory,
            verified_detached_cache=verified_detached_cache,
        )
    except (OSError, ValueError):
        return True
    if installed is not None:
        return not _staged_generation_matches(
            model_directory,
            artifact_model_id=artifact_model_id,
            requested_card=requested_card,
            owner_card=owner_card,
            artifact_role=artifact_role,
            verified_detached_cache=verified_detached_cache,
        )
    # An in-progress directory has no final marker and remains resumable. A
    # completed legacy generation with a different revision must retain its
    # old bytes until the replacement transfer has finished.
    return (
        model_directory / _SOURCE_REVISION_MARKER
    ).is_file() and not _staged_source_revision_matches(
        model_directory, requested_card.source_revision
    )


def _staging_generation_key(
    *,
    artifact_model_id: str,
    requested_card: ModelCard,
    owner_card: ModelCard | None,
    artifact_role: InstalledArtifactRole,
) -> str:
    """Build a stable private-directory key for one requested generation."""

    owner_identity = (
        owner_card.model_dump_json(exclude_none=False)
        if owner_card is not None
        else ""
    )
    material = "\0".join(
        (
            artifact_model_id,
            artifact_role,
            requested_card.model_dump_json(exclude_none=False),
            owner_identity,
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def publish_staged_generation(replacement: Path, destination: Path) -> None:
    """Switch a complete replacement into place and restore the old tree on error."""

    if not replacement.is_dir():
        raise FileNotFoundError(f"replacement generation is missing: {replacement}")
    backup = destination.with_name(f".{destination.name}.previous")
    if backup.exists():
        if destination.exists():
            shutil.rmtree(backup)
        else:
            os.replace(backup, destination)
    moved_previous = False
    if destination.exists():
        os.replace(destination, backup)
        moved_previous = True
    try:
        os.replace(replacement, destination)
    except OSError:
        if moved_previous and backup.exists() and not destination.exists():
            os.replace(backup, destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)
    # Publication has committed once ``replacement`` is moved into the live
    # destination. Other interrupted generations may still share this private
    # parent, so cleanup cannot turn a successful atomic switch into failure.
    with contextlib.suppress(OSError):
        replacement.parent.rmdir()


class ModelNotInStoreError(Exception):
    """Raised when a model is not in the store and HF fallback is disabled.

    This is an expected, handleable error — callers should catch it and
    present a meaningful message to the user (e.g. "model not available
    in offline mode").
    """


class StoreUnreachableError(Exception):
    """Raised when the store host cannot be reached at the transport level.

    Deliberately distinct from :class:`ModelNotInStoreError`: "the store
    answered and does not have it" and "the store cannot be reached"
    (whether it never answered or dropped off mid-transfer) demand
    different responses. A store-unreachable node with HF fallback enabled
    downloads directly from Hugging Face instead of starving (#657) — the
    exact shape of a remote fabric member whose route to the home store
    does not exist while its public-internet path is fine.
    """


def _sanitize_model_id(model_id: str) -> str:
    """Convert a model ID to a safe directory name (matches Skulk convention).

    ``"mlx-community/Qwen3-30B-A3B-4bit"`` → ``"mlx-community--Qwen3-30B-A3B-4bit"``

    This mirrors the conventional HuggingFace cache-directory sanitization
    so that the staging layout is consistent with what users already expect.
    """
    return str(model_id).replace("/", "--")


def _with_source_revision(url: str, source_revision: str | None) -> str:
    """Attach an immutable source revision to a store read request."""

    if source_revision is None:
        return url
    return f"{url}?{urlencode({'source_revision': source_revision})}"


def _staged_source_revision_matches(
    staged_path: Path, source_revision: str | None
) -> bool:
    """Return whether a staged directory represents the requested revision."""

    marker = staged_path / _SOURCE_REVISION_MARKER
    staging_marker = staged_path / _SOURCE_REVISION_STAGING_MARKER
    if source_revision is None and staging_marker.exists():
        return False
    try:
        actual_revision = marker.read_text().strip() if marker.is_file() else None
    except (OSError, UnicodeError):
        return False
    return actual_revision == source_revision


def _write_staged_source_revision(
    staged_path: Path, source_revision: str | None
) -> None:
    """Persist or clear the source-revision marker after successful staging."""

    marker = staged_path / _SOURCE_REVISION_MARKER
    staging_marker = staged_path / _SOURCE_REVISION_STAGING_MARKER
    if source_revision is None:
        marker.unlink(missing_ok=True)
        staging_marker.unlink(missing_ok=True)
        return
    temporary_marker = marker.with_suffix(f"{marker.suffix}.partial")
    temporary_marker.write_text(f"{source_revision}\n")
    temporary_marker.replace(marker)
    staging_marker.unlink(missing_ok=True)


def _staged_source_revision_staging_matches(
    staged_path: Path, source_revision: str | None
) -> bool:
    """Return whether an interrupted staging attempt can resume safely."""

    if source_revision is None:
        return False
    marker = staged_path / _SOURCE_REVISION_STAGING_MARKER
    try:
        actual_revision = marker.read_text().strip() if marker.is_file() else None
    except (OSError, UnicodeError):
        return False
    return actual_revision == source_revision


def _write_staged_source_revision_staging(
    staged_path: Path, source_revision: str
) -> None:
    """Mark a directory as resumable only for one immutable revision."""

    marker = staged_path / _SOURCE_REVISION_STAGING_MARKER
    temporary_marker = marker.with_suffix(f"{marker.suffix}.partial")
    temporary_marker.write_text(f"{source_revision}\n")
    temporary_marker.replace(marker)


def _staged_bytes(
    dest_path: Path, file_list: list[str], *, partials: bool
) -> tuple[int, list[str]]:
    """Measure what an earlier staging attempt left behind.

    Args:
        dest_path: Staging directory of one model.
        file_list: The model's files, relative to it.
        partials: Whether unfinished files count towards the bytes.

    Returns:
        Bytes already there, and the files that still need a download. The
        installed record always does, as it can change while weights do not.
    """
    staged = 0
    needed: list[str] = []
    for file_path in file_list:
        target = dest_path / file_path
        if Path(file_path) != INSTALLED_CARD_RELATIVE_PATH and target.exists():
            staged += target.stat().st_size
            continue
        needed.append(file_path)
        partial = dest_path / f"{file_path}.partial"
        if partials and partial.exists():
            staged += partial.stat().st_size
    return staged, needed


def _staging_dir(node_cache_path: str, model_id: str) -> Path:
    """Resolve the staging directory for *model_id* on this node."""
    staging_root = Path(node_cache_path).expanduser()
    directory_name = _sanitize_model_id(model_id)
    if directory_name in {"", ".", ".."} or "\\" in directory_name:
        raise ValueError("model id does not resolve to a safe staging directory")
    destination = staging_root / directory_name
    if destination.resolve().parent != staging_root.resolve():
        raise ValueError("model staging directory escapes the configured root")
    return destination


async def _retry_store_http(
    operation: Callable[[], Awaitable[_T]],
    *,
    description: str,
    attempts: int = _STORE_HTTP_RETRY_ATTEMPTS,
) -> _T:
    """Retry transient store HTTP transport failures with capped backoff.

    The model store sits behind normal node networking, so route flaps can last
    longer than a single TCP connect timeout during cluster churn or macOS
    interface changes. Keep retrying for roughly a minute of no-route failures
    before surfacing a terminal download failure. When retries are exhausted,
    only connection-class failures (the store never answered) are wrapped in
    :class:`StoreUnreachableError`; response-level errors such as
    ``aiohttp.ContentTypeError`` mean the store answered badly and re-raise
    as-is, so a reachable-but-buggy store surfaces as a store failure instead
    of diverting the node onto the direct-HF fallback.

    Args:
        operation: Coroutine factory performing one store HTTP request.
        description: Human-readable operation name for retry logging.
        attempts: Retry budget. Callers whose next move depends on
            reachability itself (the availability probe) pass a smaller
            budget so a store-unreachable node reaches its fallback decision
            in seconds rather than minutes (#657).
    """
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as error:
            if isinstance(error, aiohttp.InvalidURL) and not isinstance(
                error, aiohttp.InvalidUrlRedirectClientError
            ):
                # A URL that cannot even be requested (an empty configured
                # store host interpolates into ``http://:12415/...``) is MORE
                # unreachable than a refused connection: no request was
                # attempted and none ever can be, so retrying only delays the
                # fallback decision (#888). Config validation refuses the
                # empty-host shape at startup; this covers a bad address that
                # reaches the client through another path. The redirect
                # subclass is excluded deliberately: a malformed redirect
                # means the store ANSWERED, which is a store defect under the
                # response-level-error policy above, not unreachability.
                raise StoreUnreachableError(
                    f"store host unreachable during {description}: {error}"
                ) from error
            if attempt == attempts:
                # Retry treats the whole ClientError family as transient (a
                # proxy 502 or truncated body can be a blip worth retrying),
                # but the terminal classification is stricter: only failures
                # where the store never answered may report unreachability.
                if isinstance(error, _STORE_CONNECTION_ERRORS):
                    raise StoreUnreachableError(
                        f"store host unreachable during {description}: {error}"
                    ) from error
                raise
            delay = min(
                _STORE_HTTP_RETRY_BASE_SECONDS * (2 ** (attempt - 1)),
                _STORE_HTTP_RETRY_MAX_DELAY_SECONDS,
            )
            logger.warning(
                f"ModelStoreClient: {description} failed on attempt "
                f"{attempt}/{attempts}: {error}; "
                f"retrying in {delay:.1f}s"
            )
            await asyncio.sleep(delay)
    raise AssertionError("store HTTP retry loop exhausted without returning")


def _make_store_url(host: str, port: int, path: str) -> str:
    return f"http://{host}:{port}{path}"


def _declared_companion_files(
    shard: ShardMetadata,
    owner_card: ModelCard | None,
    artifact_role: InstalledArtifactRole,
) -> tuple[tuple[str, int | None], ...]:
    """The exact files, with sizes when known, an owner names from an image or video artifact.

    Image and video files are selected by their owning card, so an ordinary
    model-layout probe cannot prove their completeness. Other artifacts return
    no additional manifest files.
    """
    image_card = owner_card or shard.model_card
    native_files = image_card.native_music_files_for_source(
        str(shard.model_card.artifact_repository), shard.model_card.source_revision
    )
    if native_files and artifact_role in ("base", "music_component"):
        return tuple((item.path, item.size_bytes) for item in native_files)
    if image_card.image is not None and artifact_role in ("base", "image_component"):
        return tuple((item.path, item.size_bytes) for item in image_card.image.files_for_source(str(shard.model_card.artifact_repository), shard.model_card.source_revision))
    if (
        artifact_role != "video_companion"
        or owner_card is None
        or owner_card.video is None
    ):
        return ()
    repository = str(shard.model_card.artifact_repository)
    return tuple(
        (item.path, item.size_bytes)
        for item in owner_card.video.companions
        if item.repo is not None
        and str(item.repo) == repository
        and item.revision == shard.model_card.source_revision
    )


def _staged_directory_looks_complete(
    directory: Path,
    model_card: ModelCard | None = None,
    expected_files: tuple[tuple[str, int | None], ...] = (),
) -> bool:
    """Heuristic completeness check for a staged directory.

    Accepts the three repo layouts the store serves: a full model repo
    (index-based completeness, same probe the downloader uses), a
    single-file companion model (config.json + model.safetensors), or an
    MTP sidecar (mtp.safetensors). ``expected_files`` names an exact file
    set instead (a video companion's), each a regular file of its declared
    size. A directory with leftover ``.partial`` files is never complete.
    """
    if any(directory.rglob("*.partial")):
        return False
    if expected_files:
        root = directory.resolve()
        for path, size in expected_files:
            candidate = (root / path).resolve()
            try:
                if (
                    not candidate.is_relative_to(root)
                    or not candidate.is_file()
                    or (size is not None and candidate.stat().st_size != size)
                ):
                    return False
            except OSError:
                return False
        return True
    if model_card is not None and model_card.artifact_bundle is not None:
        root = directory.resolve()
        for item in model_card.artifact_bundle.files:
            candidate = (root / item.path).resolve()
            try:
                if (
                    not candidate.is_relative_to(root)
                    or not candidate.is_file()
                    or candidate.stat().st_size != item.size_bytes
                ):
                    return False
            except OSError:
                return False
        return True

    from skulk.download.download_utils import is_model_directory_complete

    if is_model_directory_complete(directory):
        return True
    if (directory / "config.json").is_file() and (
        directory / "model.safetensors"
    ).is_file():
        return True
    return (directory / "mtp.safetensors").is_file()


def _staged_vision_projector_missing(
    shard: ShardMetadata,
    directory: Path,
    verified_detached_cache: VerifiedDetachedInstalledCardCache | None = None,
) -> bool:
    """True when a GGUF vision model's staged dir lacks its authenticated ``mmproj``.

    The generic completeness probe (``_staged_directory_looks_complete``)
    excludes ``mmproj`` files, so a GGUF vision model staged without its
    projector still "looks complete" yet crashes the runner at load. Treating
    such a dir as incomplete forces re-staging, which (with a projector-complete
    store entry) pulls the projector down too (#346).

    Scoped to GGUF vision models (``gguf_file`` set): an MLX / safetensors vision
    model bundles its vision weights and has no separate projector, so it is
    complete without one; flagging it here would wrongly disable the staged-cache
    fast path and force needless store/HF re-resolution. Non-vision and non-GGUF
    models are never affected.
    """
    card = shard.model_card
    if card.vision is None or not card.gguf_file:
        return False
    if card.vision.projector_file is not None:
        assert card.vision.projector_size is not None
        try:
            record = read_installed_card_with_fallback(
                directory,
                verified_detached_cache=verified_detached_cache,
            )
        except (OSError, ValueError):
            return True
        return record is None or not verify_installed_file(
            directory,
            record,
            card.vision.projector_file,
            expected_size=card.vision.projector_size,
        )
    from skulk.store.model_store import has_gguf_projector

    return not has_gguf_projector(
        path.name for path in directory.rglob("*") if path.is_file()
    )


def _remove_invalid_staged_projector(
    shard: ShardMetadata,
    directory: Path,
    verified_detached_cache: VerifiedDetachedInstalledCardCache | None = None,
) -> None:
    """Remove only a corrupt pinned projector so normal staging replaces it."""

    card = shard.model_card
    vision = card.vision
    if (
        vision is None
        or vision.projector_file is None
        or not _staged_vision_projector_missing(
            shard,
            directory,
            verified_detached_cache,
        )
    ):
        return
    if unlink_relative_artifact_path_without_following(
        directory,
        vision.projector_file,
    ):
        logger.warning(
            f"ModelStoreDownloader: removed invalid staged projector "
            f"{vision.projector_file!r} for {card.model_id} before recovery"
        )


async def _staged_vision_projector_missing_async(
    shard: ShardMetadata,
    directory: Path,
    verified_detached_cache: VerifiedDetachedInstalledCardCache | None = None,
) -> bool:
    """Authenticate a staged projector without hashing it on the event loop."""

    return await asyncio.to_thread(
        _staged_vision_projector_missing,
        shard,
        directory,
        verified_detached_cache,
    )


def _staged_pinned_gguf_missing(shard: ShardMetadata, directory: Path) -> bool:
    """Return whether a staged directory lacks the card-selected GGUF group.

    The generic completeness probe accepts any complete GGUF quant in the
    directory. A card can later select another quant from the same repository,
    so staged-cache reuse must verify that exact file and, for split weights,
    every sibling shard required by the backend entrypoint.

    Args:
        shard: Shard whose model card may pin a GGUF file.
        directory: Canonical store or node-local staging directory to inspect.

    Returns:
        ``True`` when a selected GGUF path is unsafe, absent, or incomplete.
    """
    return not selected_gguf_group_complete(directory, shard.model_card.gguf_file)


def _same_repo_draft_files(card: "ModelCard") -> list[str]:
    """Repo-relative GGUFs that ride the base repo's store entry but aren't the base.

    Currently the served-engine draft GGUF when ``served_spec_draft_repo`` names
    the base repo itself (a bundle shipping base + MTP draft, e.g. Gemma 4): the
    draft shares the base's store entry and staging directory, so it must be
    co-fetched with the base rather than resolved as a distinct companion repo. A
    separate-repo draft has its own ``model_id`` / staging dir and is handled by
    the normal companion path, so it is not returned here.
    """
    return same_repo_served_draft_files(card)


def _staged_same_repo_draft_missing(shard: ShardMetadata, directory: Path) -> bool:
    """True when a card's same-repo served draft GGUF is absent from a staged dir.

    The generic completeness probe (``_staged_directory_looks_complete``) only
    checks the base shard group, so a dir staged before the draft was co-fetched
    (or from a stale base-only store entry) still "looks complete" yet the served
    runner's ``--model-draft`` resolution fails. Treating such a dir as incomplete
    forces re-staging, which (with a draft-complete store entry) pulls the draft
    down too. Scoped to the same-repo case; a separate-repo draft has its own dir.
    """
    return any(
        not (directory / draft_file).is_file()
        for draft_file in _same_repo_draft_files(shard.model_card)
    )


@final
class StoreHealthInfo:
    """Parsed response from ``GET /health`` on the store server.

    Attributes:
        store_path: Path of the model store root on the store host.
        free_bytes: Available disk space in bytes.
        total_bytes: Total disk capacity in bytes.
        used_bytes: Used disk space in bytes.
    """

    def __init__(
        self, store_path: str, free_bytes: int, total_bytes: int, used_bytes: int
    ) -> None:
        self.store_path = store_path
        self.free_bytes = free_bytes
        self.total_bytes = total_bytes
        self.used_bytes = used_bytes


@final
class ModelStoreClient:
    """HTTP client for staging model files from the store host.

    Every non-store-host node holds one instance of this class.  The store
    host also holds one instance (with ``local_store_path`` set) so that the
    staging path is unified — the store host hardlinks store files into
    staging (falling back to ``shutil.copy2()``) instead of using HTTP.

    Args:
        store_host: Hostname or IP of the store host node.
        store_port: Port of the :class:`~skulk.store.model_store_server.ModelStoreServer`.
        local_store_path: Set to the store's root path when this node IS the
            store host.  Causes ``stage_shard()`` to use local file copies
            instead of HTTP.
    """

    def __init__(
        self,
        store_host: str,
        store_port: int = DEFAULT_MODEL_STORE_PORT,
        local_store_path: Path | None = None,
    ) -> None:
        self._store_host = store_host
        self._store_port = store_port
        self._local_store_path = local_store_path

    @property
    def local_store_path(self) -> Path | None:
        """The local store path, or ``None`` if this is not the store host."""
        return self._local_store_path

    async def request_peer_import(
        self,
        *,
        record: dict[str, object],
        source_base_url: str,
        capability_token: str,
        target_node_id: str,
    ) -> dict[str, object]:
        """Ask the local authoritative store server to pull a peer artifact."""

        if self._local_store_path is None:
            raise RuntimeError("peer imports may only be initiated on the store host")
        url = _make_store_url("127.0.0.1", self._store_port, "/imports")
        async with (
            create_http_session(timeout_profile="long") as session,
            session.post(
                url,
                json={
                    "record": record,
                    "source_base_url": source_base_url,
                    "capability_token": capability_token,
                    "target_node_id": target_node_id,
                },
            ) as response,
        ):
            if response.status != 200:
                detail = await response.text()
                raise RuntimeError(
                    f"store peer import failed ({response.status}): {detail}"
                )
            raw: object = await response.json()
            if not isinstance(raw, dict):
                raise RuntimeError("store peer import returned invalid metadata")
            return cast("dict[str, object]", raw)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def health_check(self) -> StoreHealthInfo | None:
        """Ping the store server and return its health info.

        Returns ``None`` if the server is unreachable or returns an error.
        Intended for startup checks and dashboard status polling.
        """
        url = _make_store_url(self._store_host, self._store_port, "/health")
        try:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                if resp.status != 200:
                    return None
                data: object = await resp.json()
                if not isinstance(data, dict):
                    return None
                return StoreHealthInfo(
                    store_path=str(data.get("store_path", "")),
                    free_bytes=int(data.get("free_bytes", 0)),
                    total_bytes=int(data.get("total_bytes", 0)),
                    used_bytes=int(data.get("used_bytes", 0)),
                )
        except Exception as exc:
            logger.debug(f"ModelStoreClient: health_check failed: {exc}")
            return None

    async def is_model_available(
        self, model_id: str, source_revision: str | None = None
    ) -> bool:
        """Return ``True`` if *model_id* is available in the store.

        Uses ``GET /models/{model_id}/files`` — a 200 response means the
        model is present; 404 means it is not. Transport-level failure raises
        :class:`StoreUnreachableError` after a deliberately small retry
        budget: "unreachable" and "not available" used to collapse into
        ``False`` here, which sent store-unreachable nodes down the
        store-host-download path to starve for minutes against a host they
        cannot reach (#657). Non-transport surprises still degrade to
        ``False`` (the store answered strangely; the store-host path can
        investigate).

        Args:
            model_id: HuggingFace-style model ID.
            source_revision: Full immutable Hugging Face commit required by the
                caller, or ``None`` for the store's mutable-main entry.

        Raises:
            StoreUnreachableError: The store host never answered at the
                transport level.
        """
        url = _with_source_revision(
            _make_store_url(
                self._store_host,
                self._store_port,
                f"/models/{quote(model_id, safe='')}/files",
            ),
            source_revision,
        )

        async def _request() -> bool:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                return resp.status == 200

        try:
            return await _retry_store_http(
                _request,
                description=f"availability probe for {model_id}",
                attempts=_STORE_PROBE_RETRY_ATTEMPTS,
            )
        except StoreUnreachableError:
            raise
        except Exception as exc:
            logger.debug(f"ModelStoreClient: availability probe failed: {exc}")
            return False

    async def stage_shard(
        self,
        model_id: str,
        staging_root: Path,
        on_progress: Callable[[int, int], Awaitable[None]] | None = None,
        source_revision: str | None = None,
        capacity_preflight: StagingCapacityPreflight | None = None,
        *,
        create_root: bool = True,
    ) -> Path:
        """Copy all model files for *model_id* into its staging directory.

        Dispatches to :meth:`_stage_local` (``shutil.copy2``) on the store
        host, or :meth:`_stage_http` (HTTP with resume support) on workers.
        The destination is derived from ``staging_root`` and ``model_id`` so
        revision replacement can never recursively delete an arbitrary path.

        Args:
            model_id: HuggingFace-style model ID.
            staging_root: Root of the node-local model staging cache.
            on_progress: Optional async callback ``(bytes_done, total_bytes)``
                called after each file is staged.
            source_revision: Full immutable Hugging Face commit to stage, or
                ``None`` for the mutable-main entry.
            capacity_preflight: Optional async safety check invoked after the
                exact artifact set and resumable bytes are known but before
                any new model bytes are written.
            create_root: Whether a missing ``staging_root`` may be created. A
                caller staging on a removable or network drive says no: the
                folder is missing only when that drive went away.

        Returns:
            The local directory containing the requested model revision. On a
            store host with a shared store/staging root, a pinned model returns
            its revision-qualified canonical store directory directly.

        Raises:
            :class:`ModelNotInStoreError`: If the model is not found in the
                store (should only happen if the store index is stale).
        """
        if (
            source_revision is not None
            and self._local_store_path is not None
            and staging_root.expanduser().resolve()
            == self._local_store_path.expanduser().resolve()
        ):
            canonical_path = await self.local_model_path(model_id, source_revision)
            if canonical_path is None or not canonical_path.is_dir():
                raise ModelNotInStoreError(
                    f"Model {model_id} is not registered at source revision "
                    f"{source_revision}"
                )
            return canonical_path

        def inspect() -> tuple[Path, bool]:
            """Find the folder, and whether it holds another revision."""
            path = _staging_dir(str(staging_root), model_id)
            return path, path.exists() and not (
                _staged_source_revision_matches(path, source_revision)
                or (
                    not (path / _SOURCE_REVISION_MARKER).exists()
                    and _staged_source_revision_staging_matches(path, source_revision)
                )
            )

        # The folder may be on a network or removable drive. File checks run on
        # threads throughout, so a drive that stalls delays only this copy.
        # They are waited for when cancelled, as the caller may then delete the folder.
        dest_path, outdated = await run_to_end(inspect)
        if outdated:
            await run_to_end(shutil.rmtree, dest_path)
            from skulk.shared.models.model_cards import (
                ModelId,
                unregister_installed_card_record,
            )

            unregister_installed_card_record(ModelId(model_id))
        if create_root:
            await run_to_end(dest_path.parent.mkdir, parents=True, exist_ok=True)
        await run_to_end(dest_path.mkdir, exist_ok=True)
        if source_revision is not None:
            await run_to_end(
                _write_staged_source_revision_staging,
                dest_path,
                source_revision,
            )

        if self._local_store_path is not None:
            staged_path = await self._stage_local(
                model_id,
                dest_path,
                on_progress,
                source_revision,
                capacity_preflight,
            )
        else:
            staged_path = await self._stage_http(
                model_id,
                dest_path,
                on_progress,
                source_revision,
                capacity_preflight,
            )
        await run_to_end(
            _write_staged_source_revision, staged_path, source_revision
        )
        return staged_path

    async def evict_shard(self, model_id: str, cache_path: Path) -> None:
        """Remove staged files for *model_id* from *cache_path*.

        The canonical copy in the store is **never touched**.  If no staged
        files exist for this model, the method returns silently.

        Args:
            model_id: Model whose staged files to remove.
            cache_path: Root of the node-local staging directory (the value
                of ``staging.node_cache_path`` for this node).
        """
        staged_dir = cache_path / _sanitize_model_id(model_id)
        if not staged_dir.exists():
            logger.debug(
                f"ModelStoreClient: evict_shard — no staged files for {model_id}"
            )
            return
        try:
            shutil.rmtree(staged_dir)
            from skulk.shared.models.model_cards import (
                ModelId,
                unregister_installed_card_record,
            )

            unregister_installed_card_record(ModelId(model_id))
            logger.info(
                f"ModelStoreClient: evicted staged shard for {model_id} from {staged_dir}"
            )
        except Exception as exc:
            logger.warning(
                f"ModelStoreClient: evict_shard failed for {model_id}: {exc}"
            )

    async def list_models(self) -> list[str]:
        """Return the list of model IDs available in the store.

        Returns an empty list on any error (including network failures).
        """
        url = _make_store_url(self._store_host, self._store_port, "/models")
        try:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                if resp.status != 200:
                    return []
                data: object = await resp.json()
                if not isinstance(data, list):
                    return []
                return [str(item) for item in data if isinstance(item, str)]
        except Exception as exc:
            logger.debug(f"ModelStoreClient: list_models failed: {exc}")
            return []

    async def fetch_registry(
        self,
        *,
        recover_installed_cards: bool = False,
        include_unavailable: bool = False,
        raise_on_error: bool = False,
    ) -> list[dict[str, object]]:
        """Fetch the full store registry from the store server.

        Args:
            recover_installed_cards: Ask a local authoritative store to adopt
                complete adjacent sidecars before returning its index. Used by
                reconciliation after it inventories pre-upgrade canonical data.
            include_unavailable: Also return registered aliases whose files are
                missing, for example on a disconnected drive. Those entries
                carry only ``model_id``.
            raise_on_error: Propagate transport, HTTP, and shape failures so a
                latency-sensitive caller can retain last-known state. The
                default preserves the historical empty-list fallback.

        Returns a list of registry entry dicts, or an empty list on error.
        """
        url = _make_store_url(self._store_host, self._store_port, "/registry")
        if recover_installed_cards:
            url = f"{url}?recover_installed_cards=true"
        elif include_unavailable:
            url = f"{url}?include_unavailable=true"
        try:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                if resp.status != 200:
                    if raise_on_error:
                        raise RuntimeError(
                            f"store registry returned HTTP {resp.status}"
                        )
                    return []
                data: object = await resp.json()
                if not isinstance(data, list):
                    if raise_on_error:
                        raise ValueError("store registry response is not a list")
                    return []
                return [entry for entry in data if isinstance(entry, dict)]
        except Exception as exc:
            if raise_on_error:
                raise
            logger.debug(f"ModelStoreClient: fetch_registry failed: {exc}")
            return []

    async def local_model_path(
        self, model_id: str, source_revision: str | None
    ) -> Path | None:
        """Resolve a local canonical store path for one source revision."""

        if self._local_store_path is None:
            return None
        from skulk.store.model_store import ModelStore

        # The authoritative ModelStoreServer owns sidecar recovery and index
        # writes. This transient view exists only to resolve an already indexed
        # path and must not race publication or synchronously scan model bytes.
        local_store = ModelStore(
            self._local_store_path,
            recover_installed_cards=False,
        )
        entry = await asyncio.to_thread(local_store.get_entry, model_id)
        if entry is None or entry.source_revision != source_revision:
            return None
        candidate = (self._local_store_path / entry.store_path).resolve()
        if not candidate.is_relative_to(self._local_store_path.resolve()):
            raise RuntimeError(f"Store registry path escaped its root for {model_id}")
        return candidate

    async def _fetch_model_total_bytes(
        self, model_id: str, source_revision: str | None = None
    ) -> int:
        """Return the canonical registered byte total for one stored model."""

        url = _make_store_url(self._store_host, self._store_port, "/registry")

        async def _request() -> int:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                if resp.status != 200:
                    raise RuntimeError(
                        f"ModelStoreClient: /registry returned {resp.status}"
                    )
                data: object = await resp.json()
                if not isinstance(data, list):
                    raise RuntimeError(
                        "ModelStoreClient: unexpected registry response type"
                    )
                for entry in data:
                    if not isinstance(entry, dict) or entry.get("model_id") != model_id:
                        continue
                    if entry.get("source_revision") != source_revision:
                        raise ModelNotInStoreError(
                            f"Model {model_id} is not registered at source revision "
                            f"{source_revision or 'main'}"
                        )
                    total_bytes = entry.get("total_bytes")
                    if (
                        not isinstance(total_bytes, int)
                        or isinstance(total_bytes, bool)
                        or total_bytes <= 0
                    ):
                        raise RuntimeError(
                            "ModelStoreClient: invalid registered byte total for "
                            f"{model_id}"
                        )
                    return total_bytes
                raise ModelNotInStoreError(
                    f"Model {model_id} not found in store registry"
                )

        return await _retry_store_http(
            _request,
            description=f"registry lookup for {model_id}",
        )

    async def list_active_downloads(self) -> list[dict[str, object]]:
        """Fetch the list of active store-side downloads."""
        url = _make_store_url(self._store_host, self._store_port, "/downloads")
        try:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                if resp.status != 200:
                    return []
                data: object = await resp.json()
                if not isinstance(data, list):
                    return []
                return [d for d in data if isinstance(d, dict)]
        except Exception as exc:
            logger.debug(f"ModelStoreClient: list_active_downloads failed: {exc}")
            return []

    async def request_store_download(
        self,
        model_id: str,
        gguf_file: str | None = None,
        extra_gguf_files: list[str] | None = None,
        source_revision: str | None = None,
        source_repository: str | None = None,
        registry_card_id: str | None = None,
        artifact_bundle_id: str | None = None,
        owner_model_id: str | None = None,
        owner_registry_card_id: str | None = None,
        artifact_role: InstalledArtifactRole = "base",
    ) -> dict[str, object]:
        """Request a store download with complete base or companion identity."""
        url = _make_store_url(
            self._store_host,
            self._store_port,
            f"/models/{quote(model_id, safe='')}/download",
        )
        try:
            async with create_http_session(timeout_profile="short") as session:
                body: dict[str, object] = {}
                if gguf_file is not None:
                    body["gguf_file"] = gguf_file
                if extra_gguf_files:
                    body["extra_gguf_files"] = extra_gguf_files
                if source_revision is not None:
                    body["source_revision"] = source_revision
                if source_repository is not None and source_repository != model_id:
                    body["source_repository"] = source_repository
                if registry_card_id is not None:
                    body["registry_card_id"] = registry_card_id
                if artifact_bundle_id is not None:
                    body["artifact_bundle_id"] = artifact_bundle_id
                if owner_model_id is not None:
                    body["owner_model_id"] = owner_model_id
                if owner_registry_card_id is not None:
                    body["owner_registry_card_id"] = owner_registry_card_id
                if artifact_role != "base":
                    body["artifact_role"] = artifact_role
                request = session.post(url, json=body) if body else session.post(url)
                async with request as resp:
                    if resp.status not in (200, 201):
                        # Keep the store's own explanation: a bare "HTTP 409"
                        # gives the operator nothing to act on, while the
                        # response body names the conflict or capacity limit.
                        detail = (await resp.text()).strip()
                        return {
                            "status": "error",
                            "error": (
                                f"HTTP {resp.status}: {detail[:300]}"
                                if detail
                                else f"HTTP {resp.status}"
                            ),
                        }
                    data: object = await resp.json()
                    return data if isinstance(data, dict) else {"status": "unknown"}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    async def get_store_download_status(self, model_id: str) -> dict[str, object]:
        """Poll store-side download status for a model."""
        url = _make_store_url(
            self._store_host,
            self._store_port,
            f"/models/{quote(model_id, safe='')}/download/status",
        )
        try:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                if resp.status != 200:
                    return {"status": "not_found"}
                data: object = await resp.json()
                return data if isinstance(data, dict) else {"status": "unknown"}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    async def cancel_store_download(self, model_id: str) -> bool:
        """Cancel one pending or active store-side model download.

        Args:
            model_id: HuggingFace-style model identifier.

        Returns:
            ``True`` for a newly or previously cancelled transfer. ``False``
            means the store reported no cancellable transfer or was
            unreachable.
        """

        url = _make_store_url(
            self._store_host,
            self._store_port,
            f"/models/{quote(model_id, safe='')}/download",
        )
        try:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.delete(url) as resp,
            ):
                return resp.status == 200
        except Exception as exc:
            logger.warning(
                f"ModelStoreClient: cancel_store_download failed for {model_id}: {exc}"
            )
            return False

    async def delete_store_model(self, model_id: str) -> bool:
        """Delete a model from the store registry and disk.

        Returns ``True`` if deleted, ``False`` if not found.
        """
        url = _make_store_url(
            self._store_host,
            self._store_port,
            f"/models/{quote(model_id, safe='')}",
        )
        try:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.delete(url) as resp,
            ):
                return resp.status == 200
        except Exception as exc:
            logger.warning(f"ModelStoreClient: delete_store_model failed: {exc}")
            return False

    async def request_and_wait_for_download(
        self,
        model_id: str,
        on_progress: Callable[[float], Awaitable[None]] | None = None,
        timeout: float = 7200,
        poll_interval: float = 5.0,
        pinned_gguf: str | None = None,
        extra_pinned_gguf: list[str] | None = None,
        source_revision: str | None = None,
        source_repository: str | None = None,
        registry_card_id: str | None = None,
        owner_model_id: str | None = None,
        owner_registry_card_id: str | None = None,
        artifact_role: InstalledArtifactRole = "base",
    ) -> bool:
        """Request the store host download a model from HuggingFace, then wait.

        Posts to ``/models/{id}/download`` to start the download, then polls
        ``/models/{id}/download/status`` until complete, failed, or cancelled.

        Args:
            model_id: HuggingFace model ID.
            on_progress: Called with progress (0.0-1.0) on each poll.
            timeout: Maximum time to wait WITHOUT download progress, in seconds
                (a stall timeout, not a total cap). A download that keeps
                advancing never times out, however large; only a genuine stall
                after the store reports ``downloading`` does. Time reported as
                ``pending`` is queue wait behind another serialized canonical
                transfer and does not consume this budget. The store host's
                file-body transfer is itself uncapped, so a very large model can
                legitimately take hours.
            poll_interval: Seconds between status polls.
            pinned_gguf: The card's pinned GGUF file (``ModelCard.gguf_file``),
                sent in the POST body so the store fetches that quant's shard
                group rather than its default (#344). ``None`` for non-GGUF
                models or when no pin applies.
            extra_pinned_gguf: Same-repo companion GGUFs (a served-engine draft
                bundled with the base) to co-fetch with the base quant, sent in
                the POST body. ``None`` when the card declares no same-repo
                companion. An older store host ignores the unknown field.
            source_revision: Immutable Hugging Face commit required by the card,
                or ``None`` to follow mutable ``main``.
            source_repository: Upstream Hugging Face repository containing the
                bytes. ``None`` means it is identical to the store identity.
            registry_card_id: Immutable signed-card identity whose synchronized
                cluster approval policy the store host independently enforces.
            owner_model_id: Owning base-model alias for a companion artifact.
            owner_registry_card_id: Immutable owning card for a companion.
            artifact_role: Base or declared companion role retained locally.

        Returns:
            ``True`` if download completed successfully.

        Raises:
            RuntimeError: If the download failed or was cancelled on the store
                host.
            TimeoutError: If the download made no progress for *timeout* seconds.
            StoreUnreachableError: If the store host stopped answering at the
                transport level (exhausted request retries, or
                ``_STORE_POLL_UNREACHABLE_THRESHOLD`` consecutive failed
                status polls).
            aiohttp.ClientError: If a reachable store answered with a
                response-level protocol error (for example
                ``aiohttp.ContentTypeError`` on a malformed body) for the
                whole retry budget; a store failure, deliberately not
                unreachability.
        """
        import asyncio as _asyncio

        encoded_id = quote(model_id, safe="")

        # Request download. Send the pinned quant + same-repo companions in the
        # body when present; an older store host ignores unknown body fields and
        # uses its default (#344).
        url = _make_store_url(
            self._store_host, self._store_port, f"/models/{encoded_id}/download"
        )
        download_body: dict[str, object] = {}
        if pinned_gguf:
            download_body["gguf_file"] = pinned_gguf
        if extra_pinned_gguf:
            download_body["extra_gguf_files"] = extra_pinned_gguf
        if source_revision:
            download_body["source_revision"] = source_revision
        if source_repository and source_repository != model_id:
            download_body["source_repository"] = source_repository
        if registry_card_id:
            download_body["registry_card_id"] = registry_card_id
        if owner_model_id:
            download_body["owner_model_id"] = owner_model_id
        if owner_registry_card_id:
            download_body["owner_registry_card_id"] = owner_registry_card_id
        if artifact_role != "base":
            download_body["artifact_role"] = artifact_role
        post_kwargs: dict[str, object] = (
            {"json": download_body} if download_body else {}
        )

        async def _post_download_request() -> bool:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.post(url, **post_kwargs) as resp,  # pyright: ignore[reportArgumentType]
            ):
                if resp.status not in (200, 201):
                    # Keep the store's own explanation. This message is what
                    # the node logs and what the master records for a failed
                    # staging; a bare "HTTP 409" does not say that the store
                    # holds a newer card than the placement named.
                    detail = (await resp.text()).strip()
                    raise RuntimeError(
                        f"Store download request failed: HTTP {resp.status}: "
                        f"{detail[:300]}"
                        if detail
                        else f"Store download request failed: HTTP {resp.status}"
                    )
                data: object = await resp.json()
                if not isinstance(data, dict) or data.get("status") != "complete":
                    return False
                completed_revision = data.get("sourceRevision")
                if completed_revision != source_revision:
                    raise RuntimeError(
                        f"Store reported {model_id} complete at source revision "
                        f"{completed_revision or 'main'}, but revision "
                        f"{source_revision or 'main'} was requested"
                    )
                return True

        if await _retry_store_http(
            _post_download_request,
            description=f"download request for {model_id}",
        ):
            return True

        # Poll for completion
        status_url = _make_store_url(
            self._store_host, self._store_port, f"/models/{encoded_id}/download/status"
        )
        # The wait is progress-aware, not a fixed total. The store host's
        # file-body download is uncapped (see create_http_session "long"), so a
        # very large model can legitimately take hours; a fixed total wait here
        # would give up on a live, still-progressing download and make the master
        # tear the placement down. Reset the stall clock whenever progress
        # advances; only a genuine stall (no progress for ``timeout`` seconds)
        # fails. A poll that could not observe progress (network blip, or no
        # advance) counts toward the stall.
        last_progress = -1.0
        stalled_for = 0.0
        consecutive_transport_failures = 0
        while stalled_for < timeout:
            await _asyncio.sleep(poll_interval)
            advanced = False
            try:
                async with (
                    create_http_session(timeout_profile="short") as session,
                    session.get(status_url) as resp,
                ):
                    consecutive_transport_failures = 0
                    if resp.status == 200:
                        data = await resp.json()
                        if isinstance(data, dict):
                            status = data.get("status", "")
                            progress = float(data.get("progress", 0.0))
                            if on_progress is not None:
                                await on_progress(progress)
                            if status == "complete":
                                completed_revision = data.get("sourceRevision")
                                if completed_revision != source_revision:
                                    raise RuntimeError(
                                        f"Store reported {model_id} complete at "
                                        f"source revision "
                                        f"{completed_revision or 'main'}, but "
                                        f"revision {source_revision or 'main'} "
                                        "was requested"
                                    )
                                return True
                            if status == "failed":
                                raise RuntimeError(
                                    f"Store download of {model_id} failed: {data.get('error', 'unknown')}"
                                )
                            if status == "cancelled":
                                raise RuntimeError(
                                    f"Store download of {model_id} was cancelled"
                                )
                            if status == "pending":
                                # Canonical transfers serialize capacity
                                # admission with all bytes. A healthy request
                                # can therefore remain queued behind another
                                # multi-hour model; queue time is not a stalled
                                # transfer and must not consume the stall budget.
                                advanced = True
                            elif progress > last_progress:
                                last_progress = progress
                                advanced = True
            except RuntimeError:
                raise
            except _STORE_CONNECTION_ERRORS as exc:
                logger.debug(f"ModelStoreClient: download status poll failed: {exc}")
                # A store that stops ANSWERING is a different failure from a
                # download that stops ADVANCING: the stall clock exists for
                # the latter (a live store legitimately grinding through a
                # huge file), while sustained transport failure would ride
                # that clock for up to the full multi-hour stall budget
                # before failing with a misleading "no progress" error.
                # Bound it separately and surface unreachability so callers
                # can engage the direct-HF fallback (#657 review). Only
                # CONNECTION-level failures count: aiohttp.ClientError also
                # covers response-level errors like ContentTypeError, where
                # the store ANSWERED with a malformed body — a store bug,
                # not unreachability — so those stay on the stall clock
                # with the generic handler below (third review round).
                consecutive_transport_failures += 1
                if consecutive_transport_failures >= _STORE_POLL_UNREACHABLE_THRESHOLD:
                    raise StoreUnreachableError(
                        f"store host stopped answering download status polls "
                        f"for {model_id} ({consecutive_transport_failures} "
                        f"consecutive failures): {exc}"
                    ) from exc
            except Exception as exc:
                logger.debug(f"ModelStoreClient: download status poll failed: {exc}")
            stalled_for = 0.0 if advanced else stalled_for + poll_interval

        raise TimeoutError(
            f"Store download of {model_id} made no progress for {timeout}s "
            f"(last progress {last_progress:.1%})"
        )

    # ------------------------------------------------------------------
    # Local copy path (store host → same filesystem)
    # ------------------------------------------------------------------

    @staticmethod
    def _replace_with_hardlink(src_file: Path, dst_file: Path) -> bool:
        """Try to replace ``dst_file`` with a hardlink to ``src_file``.

        Store files are immutable once registered and staged files are never
        mutated in place (staging eviction deletes whole directories, and the
        only post-staging write is the separate ``.last_used`` marker), so a
        hardlink is safe. It avoids doubling disk usage when store and staging
        share a filesystem: without it a 26GB GGUF needs 52GB to stage, which
        is exactly what killed staging on a 50GB-disk store-host node. A stale
        destination is removed first because ``os.link`` refuses to overwrite.
        Filesystems that cannot link (EXDEV cross-device, EPERM on some network
        mounts) return ``False`` so the async caller can run capacity admission
        before falling back to a full copy.
        """
        if dst_file.exists():
            dst_file.unlink()
        try:
            os.link(src_file, dst_file)
        except OSError:
            return False
        return True

    async def _stage_local(
        self,
        model_id: str,
        dest_path: Path,
        on_progress: Callable[[int, int], Awaitable[None]] | None,
        source_revision: str | None = None,
        capacity_preflight: StagingCapacityPreflight | None = None,
    ) -> Path:
        """Stage by local file copy (store host only)."""
        assert self._local_store_path is not None
        source_dir = await self.local_model_path(model_id, source_revision)
        if source_dir is None and source_revision is None:
            # Legacy unpinned stores always used the normalized directory and
            # may be staged before the local HTTP registry is reachable.
            source_dir = self._local_store_path / _sanitize_model_id(model_id)
        if source_dir is None:
            raise ModelNotInStoreError(
                f"Model {model_id} is not registered at source revision "
                f"{source_revision or 'main'}"
            )
        if not source_dir.exists():
            raise ModelNotInStoreError(
                f"Model {model_id} not found in local store at {source_dir}"
            )

        files = [p for p in source_dir.rglob("*") if p.is_file()]
        file_sizes = {src_file: src_file.stat().st_size for src_file in files}
        total_bytes = sum(file_sizes.values())
        same_filesystem = source_dir.stat().st_dev == dest_path.stat().st_dev
        if capacity_preflight is not None:
            additional_bytes = 0
            if not same_filesystem:
                for src_file, source_size in file_sizes.items():
                    dst_file = dest_path / src_file.relative_to(source_dir)
                    existing_size = dst_file.stat().st_size if dst_file.exists() else 0
                    if existing_size != source_size:
                        additional_bytes += max(0, source_size - existing_size)
            # Same-filesystem hardlinks add no file data blocks. If an
            # individual link unexpectedly fails, the fallback copy performs
            # its own admission below before writing bytes.
            await capacity_preflight(additional_bytes)
        staged_bytes = 0

        for src_file in files:
            rel = src_file.relative_to(source_dir)
            dst_file = dest_path / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            source_size = file_sizes[src_file]
            if rel == INSTALLED_CARD_RELATIVE_PATH:
                # The full card can change while immutable model bytes retain
                # the same sizes and revision. Always replace this tiny source
                # of installed truth through a temporary file so the old or
                # new generation is visible, never a torn JSON document.
                await asyncio.to_thread(
                    self._replace_metadata_file_atomically,
                    src_file,
                    dst_file,
                )
                staged_bytes += source_size
                if on_progress is not None:
                    await on_progress(staged_bytes, total_bytes)
                continue
            # Skip copy if destination already matches source size.
            # Run on a thread to avoid blocking the async event loop
            # during multi-GB safetensor copies.
            if not dst_file.exists() or dst_file.stat().st_size != source_size:
                linked = await asyncio.to_thread(
                    self._replace_with_hardlink,
                    src_file,
                    dst_file,
                )
                if not linked:
                    # The failed hardlink already removed any stale destination,
                    # so reserve the full copy before writing replacement bytes.
                    if same_filesystem and capacity_preflight is not None:
                        await capacity_preflight(source_size)
                    await asyncio.to_thread(shutil.copy2, src_file, dst_file)
            staged_bytes += source_size
            if on_progress is not None:
                await on_progress(staged_bytes, total_bytes)

        logger.info(
            f"ModelStoreClient: staged {model_id} locally to {dest_path} "
            f"({total_bytes:,} bytes)"
        )
        return dest_path

    @staticmethod
    def _replace_metadata_file_atomically(src_file: Path, dst_file: Path) -> None:
        """Copy one metadata file and atomically replace its staged version."""

        temporary = dst_file.with_name(f".{dst_file.name}.staging")
        shutil.copy2(src_file, temporary)
        temporary.replace(dst_file)

    # ------------------------------------------------------------------
    # HTTP staging path (worker → store host)
    # ------------------------------------------------------------------

    async def _fetch_file_list(
        self, model_id: str, source_revision: str | None = None
    ) -> list[str]:
        """Fetch the list of files for *model_id* from the store server."""
        url = _with_source_revision(
            _make_store_url(
                self._store_host,
                self._store_port,
                f"/models/{quote(model_id, safe='')}/files",
            ),
            source_revision,
        )

        async def _request() -> list[str]:
            async with (
                create_http_session(timeout_profile="short") as session,
                session.get(url) as resp,
            ):
                if resp.status == 404:
                    raise ModelNotInStoreError(f"Model {model_id} not found in store")
                if resp.status != 200:
                    raise RuntimeError(
                        f"ModelStoreClient: /models/{model_id}/files returned {resp.status}"
                    )
                data: object = await resp.json()
                if not isinstance(data, list):
                    raise RuntimeError(
                        "ModelStoreClient: unexpected file list response type"
                    )
                return [str(item) for item in data if isinstance(item, str)]

        return await _retry_store_http(
            _request,
            description=f"file list fetch for {model_id}",
        )

    async def _download_store_file(
        self,
        model_id: str,
        file_path: str,
        dest_path: Path,
        on_progress: Callable[[int, int], Awaitable[None]] | None,
        total_bytes_offset: int,
        grand_total: int,
        source_revision: str | None = None,
        *,
        replace_existing: bool = False,
    ) -> int:
        """Download a single file from the store to ``dest_path / file_path``.

        Uses a ``<filename>.partial`` temporary file and HTTP ``Range`` headers
        to support resuming interrupted downloads.  The partial file is
        atomically renamed on completion.

        Returns:
            Number of bytes written (for progress accumulation).
        """

        if replace_existing:
            stale_partial = dest_path / f"{file_path}.partial"
            await run_to_end(stale_partial.unlink, True)

        target = dest_path / file_path
        partial = dest_path / f"{file_path}.partial"

        def inspect() -> tuple[int | None, int]:
            """Return a finished file's size, or how much of it was fetched."""
            make_folders_below(dest_path, file_path)
            if target.exists() and not replace_existing:
                return target.stat().st_size, 0
            return None, partial.stat().st_size if partial.exists() else 0

        async def _request() -> int:
            # Recompute the partial length on every retry so a mid-stream
            # transport failure resumes from the bytes already written.
            finished, resume_from = await run_to_end(inspect)
            # Already fully downloaded — skip
            if finished is not None:
                return finished

            headers: dict[str, str] = {}
            if resume_from > 0:
                headers["Range"] = f"bytes={resume_from}-"
                logger.debug(
                    f"ModelStoreClient: resuming {file_path} from byte {resume_from:,}"
                )

            url = _with_source_revision(
                _make_store_url(
                    self._store_host,
                    self._store_port,
                    f"/models/{quote(model_id, safe='')}/{file_path}",
                ),
                source_revision,
            )
            timeout = aiohttp.ClientTimeout(
                total=3600,
                connect=_CONNECT_TIMEOUT,
                sock_read=_READ_TIMEOUT,
            )
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(url, headers=headers) as resp,
            ):
                if resp.status == 404:
                    raise ModelNotInStoreError(
                        f"File not found in store: {model_id}/{file_path}"
                    )
                # 416 Range Not Satisfiable means the partial file already
                # contains all bytes (process died after writing but before
                # the atomic rename).  Just promote it to final.
                if resp.status == 416 and resume_from > 0:
                    await run_to_end(partial.replace, target)
                    return resume_from
                if resp.status not in (200, 206):
                    raise RuntimeError(
                        f"ModelStoreClient: GET {url} returned {resp.status}"
                    )
                if resume_from > 0 and resp.status == 200:
                    logger.warning(
                        "ModelStoreClient: store ignored Range for "
                        f"{model_id}/{file_path}; restarting partial download"
                    )
                    resume_from = 0

                n_read = resume_from
                output = await run_to_end(
                    partial.open, "ab" if resume_from > 0 else "wb"
                )
                try:
                    async for chunk in resp.content.iter_chunked(_CHUNK_SIZE):
                        await run_to_end(output.write, chunk)
                        n_read += len(chunk)
                        if on_progress is not None:
                            await on_progress(total_bytes_offset + n_read, grand_total)
                finally:
                    await run_to_end(output.close)

            # Atomic rename: partial → final
            await run_to_end(partial.replace, target)
            return n_read

        return await _retry_store_http(
            _request,
            description=f"file download for {model_id}/{file_path}",
        )

    async def _stage_http(
        self,
        model_id: str,
        dest_path: Path,
        on_progress: Callable[[int, int], Awaitable[None]] | None,
        source_revision: str | None = None,
        capacity_preflight: StagingCapacityPreflight | None = None,
    ) -> Path:
        """Stage all files for *model_id* over HTTP."""
        file_list, grand_total = await asyncio.gather(
            self._fetch_file_list(model_id, source_revision),
            self._fetch_model_total_bytes(model_id, source_revision),
        )
        if capacity_preflight is not None:
            already_staged_bytes, _ = await run_to_end(
                _staged_bytes, dest_path, file_list, partials=True
            )
            await capacity_preflight(max(0, grand_total - already_staged_bytes))

        # Compute progress baseline from already-staged files
        bytes_done, needed = await run_to_end(
            _staged_bytes, dest_path, file_list, partials=False
        )
        for file_path in needed:
            replace_existing = Path(file_path) == INSTALLED_CARD_RELATIVE_PATH
            file_bytes = await self._download_store_file(
                model_id,
                file_path,
                dest_path,
                on_progress,
                total_bytes_offset=bytes_done,
                grand_total=grand_total,
                source_revision=source_revision,
                replace_existing=replace_existing,
            )
            bytes_done += file_bytes

        logger.info(
            f"ModelStoreClient: staged {model_id} to {dest_path} ({bytes_done:,} bytes)"
        )
        return dest_path


# ---------------------------------------------------------------------------
# ModelStoreDownloader — ShardDownloader wrapper
# ---------------------------------------------------------------------------

StagingCapacityCallback = Callable[
    [ShardMetadata, frozenset[str], int],
    Awaitable[None],
]
"""Worker callback for one exact, serialized staging transfer."""


@final
class ModelStoreDownloader(ShardDownloader):
    """ShardDownloader that intercepts ``ensure_shard()`` to stage from the store.

    This class wraps Skulk's standard inner downloader (normally a
    ``SingletonShardDownloader`` wrapping a ``ResumableShardDownloader``) and
    overrides the download path:

    * **Model in store** → stage from store, return local staging path.
    * **Model not in store, approved in a Sovereign Library** → stage from
      that Library, wherever in the cluster it is. Model Store gains no copy.
    * **Model not in store + HF fallback enabled** → delegate to inner
      downloader (standard HuggingFace download).
    * **Model not in store + HF fallback disabled** → raise
      :class:`ModelNotInStoreError`.

    The inner downloader is never bypassed for ``get_shard_download_status*``
    queries — those are forwarded directly so the download coordinator's
    progress tracking continues to work.

    Progress callbacks registered via ``on_progress()`` are forwarded to the
    inner downloader so that HuggingFace downloads still report progress.
    Store-staged downloads emit a synthetic ``in_progress`` → ``complete``
    progress pair.

    Wrapping pattern (mirrors how Skulk wraps its own downloaders)::

        base = skulk_shard_downloader()
        downloader = ModelStoreDownloader(
            inner=base,
            store_client=store_client,
            staging_config=staging_cfg,
            allow_hf_fallback=ms.download.allow_hf_fallback,
        )
        # Pass downloader to DownloadCoordinator as normal
    """

    def __init__(
        self,
        inner: ShardDownloader,
        store_client: ModelStoreClient,
        staging_config: StagingNodeConfig,
        allow_hf_fallback: bool = True,
        installed_card_callback: Callable[[InstalledCardRecord], None] | None = None,
    ) -> None:
        """
        Args:
            inner: The wrapped downloader used for HF fallback and status queries.
            store_client: Client for the store server.
            staging_config: Node-local staging configuration (path, cleanup policy).
            allow_hf_fallback: When ``True``, models not in the store are
                downloaded from HuggingFace via *inner*.  When ``False``,
                :class:`ModelNotInStoreError` is raised instead.
            installed_card_callback: Optional process-local convergence hook
                invoked after a complete base artifact owns its durable card.
        """
        self._inner = inner
        self._store_client = store_client
        self._staging_config = staging_config
        self._allow_hf_fallback = allow_hf_fallback
        self._installed_card_callback = installed_card_callback
        self._verified_detached_installed_card_cache = (
            VerifiedDetachedInstalledCardCache()
        )
        self._staging_transfer_lock = asyncio.Lock()
        self._staging_capacity_callback: StagingCapacityCallback | None = None
        self._library_source: LibrarySource | None = None
        self._active_staging_model_ids: dict[str, int] = {}
        self._on_progress_callbacks: list[
            Callable[[ShardMetadata, RepoDownloadProgress], Awaitable[None]]
        ] = []

    @property
    def staging_enabled(self) -> bool:
        """Return whether this downloader must stage Store bytes before loading."""
        return self._staging_config.enabled

    @property
    def staging_cache_path(self) -> Path:
        """Return the configured node cache root, even when staging is disabled."""
        return Path(self._staging_config.node_cache_path).expanduser()

    def is_store_owned_path(self, directory: Path) -> bool:
        """Return whether a path belongs to this node's authoritative Store.

        Args:
            directory: Directory being classified for local cache deletion.

        Returns:
            True for the Store root or a resolved descendant, independently of
            whether the artifact is complete. False on non-Store nodes.

        This custody check does not grant artifact or loader readiness.
        """
        root = self._store_client.local_store_path
        return root is not None and directory.expanduser().resolve().is_relative_to(
            root.expanduser().resolve()
        )

    def contains_store_root(self, directory: Path) -> bool:
        """Return whether deleting a directory would delete this node's Store.

        Args:
            directory: Directory about to be removed as a whole.

        Returns:
            True when the authoritative Store root is the directory itself or
            lies anywhere below it. False on non-Store nodes.
        """
        root = self._store_client.local_store_path
        return root is not None and root.expanduser().resolve().is_relative_to(
            directory.expanduser().resolve()
        )

    def set_staging_capacity_callback(
        self,
        callback: StagingCapacityCallback,
    ) -> None:
        """Attach the worker's live-runner-aware staging capacity check."""
        self._staging_capacity_callback = callback

    def set_library_source(self, source: LibrarySource | None) -> None:
        """Let models load from an approved Sovereign Library in this cluster."""
        self._library_source = source

    async def _stage_from_library(
        self,
        shard: ShardMetadata,
        model_id: str,
        *,
        owner_card: ModelCard | None,
        artifact_role: InstalledArtifactRole,
        companion_files: tuple[tuple[str, int | None], ...],
    ) -> Path | None:
        """Stage an approved Library copy, or return ``None`` when there is none.

        A copy that is offered but cannot be loaded raises. Downloading the
        model again instead would ignore the owner's choice of this copy.
        """
        if self._library_source is None:
            return None
        card = owner_card or shard.model_card
        staging_root = self.staging_cache_path
        managed_cache = not self.is_store_owned_path(staging_root)
        if not managed_cache:
            # This store host loads straight from Model Store. A copy placed
            # there would become a Model Store entry, so use the folder for
            # models downloaded onto this machine, which loaders also search.
            # Like those downloads, it stays until the model is deleted.
            staging_root = constants.SKULK_MODELS_DIR
        outside_store = not self.is_store_owned_path(staging_root)
        destination = _staging_dir(str(staging_root), model_id)
        if (
            outside_store
            and (destination / LIBRARY_SOURCE_MARKER).is_file()
            and _staged_directory_looks_complete(
                destination, shard.model_card, companion_files
            )
            and not _staged_pinned_gguf_missing(shard, destination)
            and _staged_generation_matches(
                destination,
                artifact_model_id=model_id,
                requested_card=shard.model_card,
                owner_card=owner_card,
                artifact_role=artifact_role,
                verified_detached_cache=self._verified_detached_installed_card_cache,
            )
        ):
            touch_last_used(destination)
            return destination
        try:
            transfer = await self._library_source(model_id, card)
        except LibraryTransferError as error:
            raise ModelNotInStoreError(
                f"The Sovereign Library copy of {model_id} could not be loaded: {error}"
            ) from error
        if transfer is None:
            return None
        if not outside_store:
            raise ModelNotInStoreError(
                f"{model_id} is in a Sovereign Library, but this machine has "
                "no model folder outside Model Store to load it from"
            )
        if transfer.offer.artifact_role != artifact_role:
            raise ModelNotInStoreError(
                f"The Sovereign Library offered another part of {model_id}"
            )

        async def _capacity_preflight(additional_bytes: int) -> None:
            if additional_bytes <= 0:
                return
            callback = self._staging_capacity_callback
            if callback is not None and managed_cache:
                await callback(
                    shard, frozenset(self._active_staging_model_ids), additional_bytes
                )
            # The callback makes room only in an evictable cache, so check the
            # disk that is really written to whichever folder that is.
            staging_root.mkdir(parents=True, exist_ok=True)
            usage = await asyncio.to_thread(shutil.disk_usage, staging_root)
            if usage.free < additional_bytes + MINIMUM_STAGING_FREE_DISK_BYTES:
                raise LibraryTransferError("this machine has too little free disk space")

        last_emit = 0.0

        async def _progress(downloaded: int, total: int) -> None:
            nonlocal last_emit
            now = time.monotonic()
            if downloaded < total and now - last_emit < 0.5:
                return
            last_emit = now
            await self._emit_progress(
                shard,
                status="in_progress",
                downloaded_bytes=downloaded,
                total_bytes=total,
            )

        logger.info(
            f"ModelStoreDownloader: staging {model_id} from the Sovereign Library "
            f"→ {destination}"
        )
        try:
            async with self._staging_transfer_lock:
                path = await stage_library_artifact(
                    transfer,
                    card,
                    staging_root=staging_root,
                    destination=destination,
                    capacity_preflight=_capacity_preflight,
                    on_progress=_progress,
                )
        except LibraryTransferError as error:
            raise ModelNotInStoreError(
                f"Could not load {model_id} from the Sovereign Library: {error}"
            ) from error
        if not _staged_directory_looks_complete(
            path, shard.model_card, companion_files
        ) or _staged_pinned_gguf_missing(shard, path):
            raise ModelNotInStoreError(
                f"The Sovereign Library copy of {model_id} is missing model files"
            )
        touch_last_used(path)
        return path

    async def _stage_from_store(
        self,
        shard: ShardMetadata,
        model_id: str,
        *,
        replace_existing_generation: bool = False,
        owner_card: ModelCard | None = None,
        artifact_role: InstalledArtifactRole = "base",
    ) -> Path:
        """Serialize capacity admission and byte transfer for one repository.

        A single downloader can service multiple concurrent model requests.
        Holding this lock through both preflight and transfer prevents two
        requests from independently spending the same free bytes.
        """

        async def _capacity_preflight(additional_bytes: int) -> None:
            callback = self._staging_capacity_callback
            if callback is not None:
                await callback(
                    shard,
                    frozenset(self._active_staging_model_ids),
                    additional_bytes,
                )

        staging_root = Path(self._staging_config.node_cache_path)
        destination = _staging_dir(str(staging_root), model_id)
        transfer_root = staging_root
        if replace_existing_generation:
            generation_key = _staging_generation_key(
                artifact_model_id=model_id,
                requested_card=shard.model_card,
                owner_card=owner_card,
                artifact_role=artifact_role,
            )
            transfer_root = (
                staging_root
                / ".skulk"
                / "replacement-generations"
                / f"{_sanitize_model_id(model_id)}-{generation_key}"
            )

        async with self._staging_transfer_lock:
            if not replace_existing_generation and destination.exists():
                await asyncio.to_thread(
                    _remove_invalid_staged_projector,
                    shard,
                    destination,
                    self._verified_detached_installed_card_cache,
                )
            staged_path = await self._store_client.stage_shard(
                model_id,
                transfer_root,
                on_progress=lambda downloaded, total: self._emit_progress(
                    shard,
                    status="in_progress",
                    downloaded_bytes=downloaded,
                    total_bytes=total,
                ),
                source_revision=shard.model_card.source_revision,
                capacity_preflight=_capacity_preflight,
            )
            if not replace_existing_generation:
                return staged_path
            await asyncio.to_thread(
                publish_staged_generation,
                staged_path,
                destination,
            )
            return destination

    def on_progress(
        self,
        callback: Callable[[ShardMetadata, RepoDownloadProgress], Awaitable[None]],
    ) -> None:
        """Register a progress callback (forwarded to the inner downloader)."""
        self._on_progress_callbacks.append(callback)
        self._inner.on_progress(callback)

    async def ensure_shard(
        self,
        shard: ShardMetadata,
        config_only: bool = False,
        *,
        installed_owner_card: ModelCard | None = None,
        installed_artifact_role: InstalledArtifactRole = "base",
    ) -> Path:
        """Ensure the shard AND its companion repos are available locally.

        Resolves the base model via :meth:`_ensure_base_shard` (store-first
        with optional HF fallback), then ensures every companion repo the
        card declares (vision weights, MTP sidecar, assistant model) through
        the same store-first path. Before this wrapper existed, three of the
        four base-resolution paths returned without fetching companions — a
        staged base model would load and run with speculative decoding
        silently unavailable (launch smoke, 2026-06-06).

        Companion criticality differs: split vision weights are
        load-bearing, so their fetch failures fail the base load (a vision
        model without them is broken). MTP sidecars and assistants are
        best-effort — the runner degrades to run-without-speculation, so
        their failures log loudly without failing a loadable base model.
        """
        # A companion shard intentionally carries a bare transport card to stop
        # recursive companion discovery. Its owning full card is the trust
        # decision; evaluating the synthetic bare card would discard signed
        # provenance and spuriously demand a second operator approval.
        require_remote_code_approval(installed_owner_card or shard.model_card)
        protected_model_ids = {
            str(shard.model_card.model_id),
            *(
                str(companion.model_card.model_id)
                for companion, _allow_patterns, _required in companion_download_specs(
                    shard.model_card
                )
            ),
        }
        # Registration and transfer use the same lock. A request cannot appear
        # after another transfer snapshots its protected set but before that
        # transfer's eviction pass finishes.
        async with self._staging_transfer_lock:
            for model_id in protected_model_ids:
                self._active_staging_model_ids[model_id] = (
                    self._active_staging_model_ids.get(model_id, 0) + 1
                )
        try:
            path = await self._ensure_base_shard(
                shard,
                config_only,
                installed_owner_card=installed_owner_card,
                installed_artifact_role=installed_artifact_role,
            )
            if not config_only:
                await self._ensure_companion_shards(shard)
                if (
                    installed_owner_card is None
                    and self._installed_card_callback is not None
                ):
                    model_directory = installed_artifact_directory(
                        shard.model_card.model_id, path
                    )
                    record = await asyncio.to_thread(
                        read_installed_card_with_fallback,
                        model_directory,
                    )
                    if record is None or not installed_card_matches(
                        model_directory, shard.model_card
                    ):
                        record = await asyncio.to_thread(
                            build_installed_card_record,
                            model_directory,
                            shard.model_card,
                            artifact_repository=str(
                                shard.model_card.artifact_repository
                            ),
                            artifact_revision=shard.model_card.source_revision,
                            artifact_file=shard.model_card.gguf_file,
                        )
                        await asyncio.to_thread(
                            write_installed_card_with_fallback,
                            model_directory,
                            record,
                        )
                    self._installed_card_callback(record)
            # Terminal progress is emitted HERE, after companions: the
            # "complete" status becomes cluster-visible DownloadCompleted state
            # the moment it fires, and the planner dispatches LoadModel off
            # that state — emitting it from the base-resolution paths let a
            # runner load while a companion was still staging and run without
            # speculation (codex review on #213).
            await self._emit_progress(shard, status="complete")
            return path
        finally:
            # Cleanup deliberately has no await: DownloadCoordinator cancels
            # this coroutine through an AnyIO cancel scope, and awaiting the
            # transfer lock here can be cancelled again before refcounts are
            # removed. Deregistration need not hold the lock after this
            # request has stopped writing. A transfer that already snapshotted
            # the set keeps its immutable copy; a later preflight should no
            # longer protect this inactive request.
            for model_id in protected_model_ids:
                remaining = self._active_staging_model_ids[model_id] - 1
                if remaining == 0:
                    del self._active_staging_model_ids[model_id]
                else:
                    self._active_staging_model_ids[model_id] = remaining

    async def _ensure_companion_shards(self, shard: ShardMetadata) -> None:
        """Ensure every companion repo declared by the shard's model card.

        Recurses through :meth:`ensure_shard` so companions get the same
        store-first resolution as base models (already staged → skip; in
        store → stage; missing → store-host HF fetch / inner fallback).
        Companion cards are bare, so the recursion terminates after one
        level.
        """
        for companion_shard, _allow_patterns, required in companion_download_specs(
            shard.model_card
        ):
            companion_id = companion_shard.model_card.model_id
            try:
                role = companion_artifact_role(
                    shard.model_card,
                    str(companion_shard.model_card.artifact_repository),
                )
                if shard.require_sovereign_copy:
                    companion_shard = companion_shard.model_copy(
                        update={"require_sovereign_copy": True}
                    )
                companion_path = await self.ensure_shard(
                    companion_shard,
                    installed_owner_card=shard.model_card,
                    installed_artifact_role=role,
                )
                companion_directory = installed_artifact_directory(
                    companion_id, companion_path
                )
                if not installed_companion_matches(
                    companion_directory,
                    artifact_model_id=str(companion_id),
                    owner_card=shard.model_card,
                    artifact_role=role,
                ):
                    record = await asyncio.to_thread(
                        build_installed_card_record,
                        companion_directory,
                        shard.model_card,
                        artifact_role=role,
                        artifact_model_id=str(companion_id),
                        owner_model_id=str(shard.model_card.model_id),
                        owner_card_id=shard.model_card.registry_card_id,
                        artifact_repository=str(
                            companion_shard.model_card.artifact_repository
                        ),
                        artifact_revision=companion_shard.model_card.source_revision,
                    )
                    await asyncio.to_thread(
                        write_installed_card_with_fallback,
                        companion_directory,
                        record,
                    )
            except Exception as error:
                if required:
                    # Split vision weights are load-bearing: a vision model
                    # without them is broken, not degraded.
                    raise
                logger.warning(
                    f"ModelStoreDownloader: companion repo {companion_id} for "
                    f"{shard.model_card.model_id} could not be fetched "
                    f"({error}); speculative decoding that depends on it "
                    "will be unavailable on this node."
                )

    async def _ensure_base_shard(
        self,
        shard: ShardMetadata,
        config_only: bool = False,
        *,
        installed_owner_card: ModelCard | None = None,
        installed_artifact_role: InstalledArtifactRole = "base",
    ) -> Path:
        """Ensure the base model is available locally, staging from the store if needed.

        Resolution order:

        1. If staging is disabled, delegate to inner downloader unconditionally.
        2. Check if model is available in the store.
        3. If yes: stage to ``node_cache_path`` and return the staging path.
        4. If no and an approved Sovereign Library copy exists: stage from it.
        5. If no and ``allow_hf_fallback``: delegate to inner downloader.
        6. If no and not ``allow_hf_fallback``: raise :class:`ModelNotInStoreError`.

        Args:
            shard: Metadata for the shard to ensure is available.
            config_only: If ``True``, only fetch config files (forwarded to
                inner downloader for HF path; store staging always fetches all
                files).

        Returns:
            Absolute path to the local directory containing the model files.
        """
        model_id = str(shard.model_card.model_id)
        retained_card = installed_owner_card or shard.model_card
        owner_model_id = (
            str(retained_card.model_id) if installed_owner_card is not None else None
        )
        owner_card_id = (
            retained_card.registry_card_id if installed_owner_card is not None else None
        )
        companion_files = _declared_companion_files(
            shard, installed_owner_card, installed_artifact_role
        )

        # The drive can disappear between owner approval and the first
        # transfer offer. For this placement, no offer is a terminal error.
        if shard.require_sovereign_copy:
            library_path = await self._stage_from_library(
                shard,
                model_id,
                owner_card=installed_owner_card,
                artifact_role=installed_artifact_role,
                companion_files=companion_files,
            )
            if library_path is None:
                raise ModelNotInStoreError(
                    f"The Sovereign Library copy of {model_id} is unavailable. "
                    "Reconnect your Library and try again."
                )
            return library_path

        if not self._staging_config.enabled:
            # When staging is disabled but the store client has a local store
            # path (i.e. this is the store host), serve directly from the
            # canonical store directory instead of re-downloading from HF.
            if self._store_client.local_store_path is not None:
                direct_path = await self._store_client.local_model_path(
                    model_id, shard.model_card.source_revision
                )
                if (
                    direct_path is not None
                    and _staged_directory_looks_complete(
                        direct_path, shard.model_card, companion_files
                    )
                    and not _staged_pinned_gguf_missing(shard, direct_path)
                    and not _staged_same_repo_draft_missing(shard, direct_path)
                ):
                    projector_requires_recovery = (
                        await _staged_vision_projector_missing_async(
                            shard,
                            direct_path,
                            self._verified_detached_installed_card_cache,
                        )
                    )
                    generation_requires_recovery = not _staged_generation_matches(
                        direct_path,
                        artifact_model_id=model_id,
                        requested_card=shard.model_card,
                        owner_card=installed_owner_card,
                        artifact_role=installed_artifact_role,
                        verified_detached_cache=(
                            self._verified_detached_installed_card_cache
                        ),
                    )
                    if projector_requires_recovery or generation_requires_recovery:
                        await self._store_client.request_and_wait_for_download(
                            model_id,
                            pinned_gguf=shard.model_card.gguf_file,
                            extra_pinned_gguf=_same_repo_draft_files(
                                shard.model_card
                            ),
                            source_revision=shard.model_card.source_revision,
                            source_repository=str(
                                shard.model_card.artifact_repository
                            ),
                            registry_card_id=(
                                shard.model_card.registry_card_id
                                if installed_owner_card is None
                                else None
                            ),
                            owner_model_id=owner_model_id,
                            owner_registry_card_id=owner_card_id,
                            artifact_role=installed_artifact_role,
                        )
                        replacement_path = await self._store_client.local_model_path(
                            model_id,
                            shard.model_card.source_revision,
                        )
                        if (
                            replacement_path is None
                            or not _staged_directory_looks_complete(
                                replacement_path, shard.model_card, companion_files
                            )
                            or _staged_pinned_gguf_missing(shard, replacement_path)
                            or await _staged_vision_projector_missing_async(
                                shard,
                                replacement_path,
                                self._verified_detached_installed_card_cache,
                            )
                            or _staged_same_repo_draft_missing(
                                shard,
                                replacement_path,
                            )
                            or not _staged_generation_matches(
                                replacement_path,
                                artifact_model_id=model_id,
                                requested_card=shard.model_card,
                                owner_card=installed_owner_card,
                                artifact_role=installed_artifact_role,
                                verified_detached_cache=(
                                    self._verified_detached_installed_card_cache
                                ),
                            )
                        ):
                            raise ModelNotInStoreError(
                                f"Model {model_id} replacement is not complete in "
                                "the canonical store"
                            )
                        direct_path = replacement_path
                    logger.info(
                        f"ModelStoreDownloader: staging disabled — loading {model_id} directly from store at {direct_path}"
                    )
                    return direct_path
            library_path = await self._stage_from_library(
                shard,
                model_id,
                owner_card=installed_owner_card,
                artifact_role=installed_artifact_role,
                companion_files=companion_files,
            )
            if library_path is not None:
                return library_path
            return await self._inner.ensure_shard(shard, config_only)

        # Fast path: if the model is already staged locally AND the staged
        # directory looks complete, skip the HTTP availability probe. This
        # keeps inference working when the store server is temporarily
        # unreachable and avoids an unnecessary round-trip. An interrupted
        # staging leaves a partial directory (e.g. just config.json or a
        # .partial file) — trusting any non-empty dir here would hand MLX a
        # broken model, so incomplete dirs fall through to re-staging
        # (which resumes partial files via HTTP Range).
        dest_path = _staging_dir(self._staging_config.node_cache_path, model_id)
        replace_staged_generation = (
            dest_path.exists()
            and _completed_staged_generation_differs(
                dest_path,
                artifact_model_id=model_id,
                requested_card=shard.model_card,
                owner_card=installed_owner_card,
                artifact_role=installed_artifact_role,
                verified_detached_cache=self._verified_detached_installed_card_cache,
            )
        )
        if (
            dest_path.exists()
            and _staged_directory_looks_complete(
                dest_path, shard.model_card, companion_files
            )
            and not _staged_pinned_gguf_missing(shard, dest_path)
            and not await _staged_vision_projector_missing_async(
                shard,
                dest_path,
                self._verified_detached_installed_card_cache,
            )
            and not _staged_same_repo_draft_missing(shard, dest_path)
            and _staged_generation_matches(
                dest_path,
                artifact_model_id=model_id,
                requested_card=shard.model_card,
                owner_card=installed_owner_card,
                artifact_role=installed_artifact_role,
                verified_detached_cache=self._verified_detached_installed_card_cache,
            )
        ):
            logger.info(
                f"ModelStoreDownloader: {model_id} already staged at {dest_path} — skipping availability probe"
            )
            touch_last_used(dest_path)
            return dest_path

        async def _without_the_store(cause: StoreUnreachableError) -> Path:
            """Prefer an approved Library copy to downloading the model again."""
            library_path = await self._stage_from_library(
                shard,
                model_id,
                owner_card=installed_owner_card,
                artifact_role=installed_artifact_role,
                companion_files=companion_files,
            )
            if library_path is not None:
                return library_path
            return await self._fallback_for_unreachable_store(
                shard, config_only, cause=cause
            )

        try:
            available = await self._store_client.is_model_available(
                model_id, shard.model_card.source_revision
            )
        except StoreUnreachableError as exc:
            return await _without_the_store(exc)
        same_repo_drafts = _same_repo_draft_files(shard.model_card)

        if available:
            try:
                if (
                    shard.model_card.gguf_file
                    or same_repo_drafts
                    or shard.model_card.source_revision
                ):
                    # A canonical entry may hold a different GGUF quant or predate a
                    # same-repo draft declaration. Ensure the store has every file
                    # selected by this card before staging; the request is idempotent
                    # when the entry is already complete. Workers never fetch these
                    # files directly from Hugging Face.
                    if installed_owner_card is None:
                        await self._store_client.request_and_wait_for_download(
                            model_id,
                            pinned_gguf=shard.model_card.gguf_file,
                            extra_pinned_gguf=same_repo_drafts,
                            source_revision=shard.model_card.source_revision,
                            source_repository=str(shard.model_card.artifact_repository),
                            registry_card_id=shard.model_card.registry_card_id,
                        )
                    else:
                        await self._store_client.request_and_wait_for_download(
                            model_id,
                            pinned_gguf=shard.model_card.gguf_file,
                            extra_pinned_gguf=same_repo_drafts,
                            source_revision=shard.model_card.source_revision,
                            source_repository=str(shard.model_card.artifact_repository),
                            owner_model_id=owner_model_id,
                            owner_registry_card_id=owner_card_id,
                            artifact_role=installed_artifact_role,
                        )
                logger.info(
                    f"ModelStoreDownloader: staging {model_id} from store → {dest_path}"
                )
                path = await self._stage_from_store(
                    shard,
                    model_id,
                    replace_existing_generation=replace_staged_generation,
                    owner_card=installed_owner_card,
                    artifact_role=installed_artifact_role,
                )
                touch_last_used(path)
                return path
            except StoreUnreachableError as exc:
                # The store dropped off between the probe and the transfer: the
                # node can still serve itself from a Library or Hugging Face.
                return await _without_the_store(exc)
            except ModelNotInStoreError:
                # Store index was stale — the file was reported present but
                # could not be staged.  Fall through to the HF path.
                logger.warning(
                    f"ModelStoreDownloader: store reported {model_id} available "
                    "but staging failed — falling back to HuggingFace"
                )

        library_path = await self._stage_from_library(
            shard,
            model_id,
            owner_card=installed_owner_card,
            artifact_role=installed_artifact_role,
            companion_files=companion_files,
        )
        if library_path is not None:
            return library_path

        if self._allow_hf_fallback:
            # Ask the store host to download from HuggingFace on our behalf.
            # Workers never download from HF directly — the store is the
            # single source of truth for model files.
            logger.info(
                f"ModelStoreDownloader: {model_id} not in store — "
                "requesting store host to download from HuggingFace"
            )
            await self._emit_progress(shard, status="in_progress")
            try:
                if installed_owner_card is None:
                    await self._store_client.request_and_wait_for_download(
                        model_id,
                        on_progress=lambda _p: self._emit_progress(
                            shard, status="in_progress"
                        ),
                        # Forward the card's pinned quant so the store fetches it
                        # rather than its default preference (#344), plus any
                        # same-repo draft GGUF bundled with the base.
                        pinned_gguf=shard.model_card.gguf_file,
                        extra_pinned_gguf=same_repo_drafts,
                        source_revision=shard.model_card.source_revision,
                        source_repository=str(shard.model_card.artifact_repository),
                        registry_card_id=shard.model_card.registry_card_id,
                    )
                else:
                    await self._store_client.request_and_wait_for_download(
                        model_id,
                        on_progress=lambda _p: self._emit_progress(
                            shard, status="in_progress"
                        ),
                        pinned_gguf=shard.model_card.gguf_file,
                        extra_pinned_gguf=same_repo_drafts,
                        source_revision=shard.model_card.source_revision,
                        source_repository=str(shard.model_card.artifact_repository),
                        owner_model_id=owner_model_id,
                        owner_registry_card_id=owner_card_id,
                        artifact_role=installed_artifact_role,
                    )
            except StoreUnreachableError as exc:
                # The store became unreachable between the probe and the
                # download request (or a same-fleet route flapped out): the
                # node can still serve itself from Hugging Face.
                return await self._fallback_for_unreachable_store(
                    shard, config_only, cause=exc
                )
            except (RuntimeError, TimeoutError) as exc:
                raise ModelNotInStoreError(
                    f"Store host failed to download {model_id}: {exc}"
                ) from exc
            # Model now in store — stage it
            try:
                path = await self._stage_from_store(
                    shard,
                    model_id,
                    replace_existing_generation=replace_staged_generation,
                    owner_card=installed_owner_card,
                    artifact_role=installed_artifact_role,
                )
            except StoreUnreachableError as exc:
                return await self._fallback_for_unreachable_store(
                    shard, config_only, cause=exc
                )
            touch_last_used(path)
            return path

        raise ModelNotInStoreError(
            f"Model {model_id} is not in the store and HuggingFace fallback is disabled"
        )

    async def _fallback_for_unreachable_store(
        self, shard: ShardMetadata, config_only: bool, *, cause: Exception
    ) -> Path:
        """Stage directly from Hugging Face because the store is unreachable.

        Store-first remains the discipline when the store is part of this
        node's reachable world; a node that cannot reach the store at all (a
        remote fabric member whose route home does not exist, #657) must not
        starve with a working public-internet path to the artifact origin.
        The inner downloader is the pre-store Hugging Face path, so the
        card's ``source_revision`` pin and pinned-GGUF selection behave
        exactly as they did before the store existed. Loud by design: every
        engagement logs the cause so an operator sees the topology problem,
        and fallback-disabled deployments get an error naming
        unreachability rather than a false "not in store".
        """
        model_id = str(shard.model_card.model_id)
        if not self._allow_hf_fallback:
            raise ModelNotInStoreError(
                f"Store host is unreachable for {model_id} and HuggingFace "
                f"fallback is disabled: {cause}"
            ) from cause
        logger.warning(
            f"ModelStoreDownloader: store host unreachable for {model_id} — "
            f"downloading directly from Hugging Face instead ({cause}). If "
            "this node should reach the store, check its route to the store "
            "host; if it is a remote member, direct-origin staging is "
            "expected."
        )
        # Store staging and direct fallback commonly write to separate
        # directories on the same home filesystem. Share the outer staging
        # lock across both paths so a route flap cannot let their independent
        # preflights spend the same free bytes concurrently. The inner direct
        # downloader retains its own lock for callers that use it without a
        # model-store wrapper.
        async with self._staging_transfer_lock:
            return await self._inner.ensure_shard(shard, config_only)

    async def get_shard_download_status(
        self,
    ) -> AsyncIterator[tuple[Path, RepoDownloadProgress]]:
        """Forward to the inner downloader's status stream."""
        async for item in self._inner.get_shard_download_status():
            yield item

    async def get_shard_download_status_for_shard(
        self, shard: ShardMetadata
    ) -> RepoDownloadProgress:
        """Start with the card estimate until ensure_shard resolves the source."""
        # The direct downloader lists Hub files even in status-only mode.
        # A progress query must not disclose the repository or block local
        # staging. ensure_shard checks cached generations and companions
        # before it considers any permitted fallback.
        return self._store_progress(shard, "in_progress", 0, None)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _emit_progress(
        self,
        shard: ShardMetadata,
        status: str,
        downloaded_bytes: int = 0,
        total_bytes: int | None = None,
    ) -> None:
        """Emit a synthetic download progress event to all registered callbacks.

        This keeps the download coordinator's progress tracking coherent for
        store-staged models (which don't go through the normal HF download
        pipeline that would emit these events naturally).
        """
        progress = self._store_progress(shard, status, downloaded_bytes, total_bytes)
        for cb in self._on_progress_callbacks:
            await cb(shard, progress)

    @staticmethod
    def _store_progress(
        shard: ShardMetadata,
        status: str,
        downloaded_bytes: int,
        total_bytes: int | None,
    ) -> RepoDownloadProgress:
        total_memory = (
            Memory.from_bytes(total_bytes)
            if total_bytes is not None
            else shard.model_card.storage_size
        )
        downloaded_memory = Memory.from_bytes(downloaded_bytes)
        return RepoDownloadProgress(
            repo_id=str(shard.model_card.model_id),
            repo_revision=shard.model_card.source_revision or "store-main",
            shard=shard,
            completed_files=1 if status == "complete" else 0,
            total_files=1,
            downloaded=downloaded_memory if status == "in_progress" else total_memory,
            downloaded_this_session=(
                downloaded_memory if status == "in_progress" else total_memory
            ),
            total=total_memory,
            overall_speed=0.0,
            overall_eta=timedelta(seconds=0),
            status="in_progress" if status == "in_progress" else "complete",
        )
