# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
"""
ModelStore — centralized model registry and path resolution for the store host.

Role in the system
------------------
``ModelStore`` runs only on the **store host** node (the node whose hostname
or node_id matches ``model_store.store_host`` in ``skulk.yaml``).  Worker nodes
never instantiate this class — they interact with the store exclusively via
:class:`~skulk.store.model_store_client.ModelStoreClient` over HTTP.

Responsibilities
----------------
* Maintain a persistent JSON registry (``{store_path}/registry.json``) that
  maps HuggingFace model IDs to store metadata (path, file list, size,
  timestamp).
* Provide path resolution so :class:`~skulk.store.model_store_server.ModelStoreServer`
  can serve files without scanning the filesystem on every request.
* Expose ``register_model()`` so external tools (and, in a future phase, the
  automatic HF-download hook) can add new models to the store.

Registry format
---------------
``registry.json`` is a versioned, rebuildable index::

    {
      "schema_version": 1,
      "entries": {
        "mlx-community/Qwen3-30B-A3B-4bit": {
          "model_id": "mlx-community/Qwen3-30B-A3B-4bit",
          "store_path": "mlx-community--Qwen3-30B-A3B-4bit",
          "files": ["config.json", "model-00001-of-00008.safetensors", ...],
          "downloaded_at": "2026-03-20T14:32:00+00:00",
          "total_bytes": 21474836480
        }
      }
    }

Legacy plain mappings are migrated on the next write. Complete artifact
sidecars rebuild the index after corruption or loss.

Directory layout on the store host::

    <store_path>/
      registry.json
      mlx-community--Qwen3-30B-A3B-4bit/
        config.json
        tokenizer.json
        model-00001-of-00008.safetensors
        ...
      mlx-community--Llama-3.1-8B-Instruct-4bit/
        ...

The ``/`` → ``--`` sanitization in directory names matches the convention
used for HuggingFace cache directories.

Thread safety
-------------
All registry I/O is synchronous.  In async contexts where blocking I/O
would be a concern, callers should wrap in ``anyio.to_thread.run_sync``.
In practice, registry reads happen once per request and writes happen only
when a new model is registered, so this is not a hot path.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import json
import os
import shutil
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal, final

import aiofiles.os as aios
import aiohttp
from loguru import logger
from pydantic import BaseModel, ConfigDict, field_validator

from skulk.shared.types.worker.downloads import FileListEntry
from skulk.store.installed_cards import (
    INSTALLED_CARD_RELATIVE_PATH,
    InstalledArtifactRole,
    InstalledCardRecord,
    automatic_import_refused,
    build_file_manifest,
    build_installed_card_record,
    companion_owner_matches,
    installed_artifact_deleted,
    manifest_sha256,
    read_installed_card,
    shared_source_deletion_key,
    shared_source_id,
    shared_source_ids,
    unlink_relative_artifact_path_without_following,
    verify_installed_card,
    verify_installed_file,
    write_installed_card,
)
from skulk.store.staging_eviction import MINIMUM_STAGING_FREE_DISK_BYTES

if TYPE_CHECKING:
    from skulk.shared.models.model_cards import ArtifactBundleConfig, ModelCard

_SOURCE_REVISION_MARKER = ".skulk-source-revision"
_SOURCE_REVISION_STAGING_MARKER = ".skulk-source-revision-staging"
_RECONCILIATION_TOMBSTONES_RELATIVE_PATH = (
    Path(".skulk") / "reconciliation-tombstones.json"
)


def _remaining_store_download_bytes(
    target_directory: Path,
    file_list: list[FileListEntry],
    expected_files: dict[str, tuple[int, str | None]] | None = None,
) -> int:
    """Budget replacement bytes, verifying selected immutable pins off-loop.

    The caller holds the transfer fence until this read has settled. A corrupt
    same-size file is a replacement, not a complete download. Its other links
    retain their blocks when the canonical name is removed.
    """

    remaining_bytes = 0
    for file_entry in file_list:
        if file_entry.size is None:
            raise ModelStoreCapacityError(
                "Cannot verify canonical model-store disk capacity because "
                "the selected manifest contains a file with unknown size. "
                "Retry after repository metadata is available."
            )
        expected_size = file_entry.size
        target = target_directory / file_entry.path
        partial = target_directory / f"{file_entry.path}.partial"
        target_stat = target.stat() if target.is_file() else None
        target_bytes = target_stat.st_size if target_stat is not None else 0
        # Missing zero-byte members still need the downloader to create them.
        # Equal byte counts alone must not trigger a hash read of no file.
        if target_stat is not None and target_bytes == expected_size:
            selected = expected_files.get(file_entry.path) if expected_files else None
            object_id = selected[1] if selected is not None else None
            if object_id is None:
                continue
            if object_id.startswith("sha256:"):
                observed = "sha256:" + _sha256_path(target)
            elif object_id.startswith("git-sha1:"):
                observed = _git_object_id(target, expected_size)
            else:
                raise ValueError("Cannot budget an unknown immutable object identity")
            if observed == object_id:
                continue
        resumable_bytes = partial.stat().st_size if partial.is_file() else 0
        # A mismatched single-link target is removed before download, returning
        # its current blocks to this filesystem. When staging hardlinked the
        # canonical file, unlinking only its store name leaves those blocks
        # owned by the staged link, so none of its bytes can be credited.
        reclaimable_target_bytes = (
            target_bytes if target_stat is not None and target_stat.st_nlink == 1 else 0
        )
        # A partial is grown in place, so its existing bytes remain reusable.
        remaining_bytes += max(
            0,
            expected_size - reclaimable_target_bytes - resumable_bytes,
        )
    return remaining_bytes


async def _settled_store_io[Value](call: Callable[[], Value]) -> Value:
    """Join owned filesystem work before cancellation releases its store fence."""
    task = asyncio.create_task(asyncio.to_thread(call))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            failure = task.exception()
            if failure is not None:
                logger.debug(
                    "Store I/O finished after cancellation: {}", type(failure).__name__
                )
        raise


def _git_object_id(path: Path, size_bytes: int) -> str:
    """Read one Git-pinned bundle member without importing repository code."""
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size_bytes}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return "git-sha1:" + digest.hexdigest()


def _sha256_path(path: Path) -> str:
    """Hash one artifact path without loading multi-gigabyte files into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def select_store_gguf_download_files(
    file_list: list[FileListEntry],
    pinned_gguf: str | None = None,
    extra_pinned_gguf: list[str] | None = None,
    pinned_projector: str | None = None,
) -> list[FileListEntry]:
    """Filter a repo's file list to what the store host should download (#339).

    A multi-quant GGUF repo ships every quantization (and sometimes the original
    full-precision weights under ``original/`` plus ``metal/`` artifacts). The
    store host should fetch exactly what the direct-HuggingFace path fetches:
    the preferred quant's shard group plus ``config.json``, and nothing else.
    This mirrors ``download_utils.resolve_allow_patterns`` for a GGUF card
    (``[*gguf_allow_patterns(gguf_file), "config.json"]``), so a store-routed
    download is no larger than a direct one. A non-GGUF repo (no ``.gguf`` LM
    weights, excluding ``mmproj`` projectors) is returned unchanged.

    Args:
        file_list: The full recursive repo file list.
        pinned_gguf: The card's pinned GGUF file (``ModelCard.gguf_file``), when
            the requester carries one. The store fetches *that* quant's shard
            group, honoring a custom/non-default pin (#344). When ``None`` (or
            the pin is absent from the repo) the store falls back to the default
            quant preference, matching the prior behavior.
        extra_pinned_gguf: Additional repo-relative GGUF files in the SAME repo
            that must be co-fetched with the base quant, e.g. a served-engine
            draft GGUF bundled alongside the base (``served_spec_draft_repo`` ==
            the base repo). Each is kept as its own shard group on top of the
            base selection so a single store download lands both. Names absent
            from the repo are skipped with a warning.

    Returns:
        The subset to download. Identical to the input for non-GGUF repos.
    """
    from fnmatch import fnmatch

    from skulk.shared.models.model_cards import (
        gguf_allow_patterns,
        select_preferred_gguf,
    )

    gguf_weights = [
        entry
        for entry in file_list
        if entry.path.endswith(".gguf") and "mmproj" not in entry.path.lower()
    ]
    if not gguf_weights:
        return file_list  # not a GGUF repo (or vision-only projector): unchanged

    # Honor a card's pinned quant when it names a file actually in the repo;
    # otherwise fall back to the default preference (#344). The pin is matched by
    # exact repo-relative path so a stale/typo'd pin can't silently select the
    # wrong file -- it just degrades to the default.
    pinned_paths = {entry.path for entry in gguf_weights}
    if pinned_gguf and pinned_gguf in pinned_paths:
        selected = pinned_gguf
    else:
        if pinned_gguf:
            logger.warning(
                f"ModelStore: pinned GGUF {pinned_gguf!r} not found in repo; "
                "falling back to the default quant preference"
            )
        selected = select_preferred_gguf(
            [(entry.path, entry.size or 0) for entry in gguf_weights]
        )
    # Match the direct-HF GGUF allow-list exactly: the selected shard group
    # (``gguf_allow_patterns`` returns either the single file or the
    # ``<base>-*-of-*.gguf`` glob) plus ``config.json``. Patterns and paths are
    # both repo-relative, the same basis HuggingFace's ``allow_patterns`` matches
    # on, so a GGUF in a subdirectory aligns with the direct path. Every other
    # file (other quants, original/* full-precision weights, metal/*, tokenizer,
    # README) is dropped, just as the direct path drops them.
    keep_patterns = [
        *gguf_allow_patterns(selected, pinned_projector),
        "config.json",
    ]
    # Co-fetch any same-repo companion GGUF the requester pinned (e.g. a
    # served-engine draft bundled with the base): keep each one's own shard
    # group so a single store download lands the base AND the companion. A pin
    # that doesn't name a file in this repo is dropped with a warning, matching
    # how a stale base pin degrades above (the served runner surfaces a genuinely
    # absent draft loudly at launch via _draft_model_args).
    for extra in extra_pinned_gguf or []:
        if extra in pinned_paths:
            # Same-repo draft expansion must preserve an exact projector pin;
            # otherwise the legacy projector glob retains every variant.
            keep_patterns.extend(gguf_allow_patterns(extra, pinned_projector))
        elif extra:
            logger.warning(
                f"ModelStore: extra pinned GGUF {extra!r} not found in repo; "
                "skipping (it will not be co-fetched)"
            )

    def _keep(entry: FileListEntry) -> bool:
        # Keep the selected quant's shard group + config.json, plus the
        # multimodal projector matched case-insensitively: ``has_gguf_projector``
        # (used to detect a vision repo and to verify completeness) is
        # case-insensitive, so the selection MUST be too, or an uppercase
        # ``MMPROJ-*.gguf`` would be detected-but-never-selected and the
        # registration guard would fail every retry.
        if pinned_projector is None and has_gguf_projector([entry.path]):
            return True
        return any(fnmatch(entry.path, pattern) for pattern in keep_patterns)

    return [entry for entry in file_list if _keep(entry)]


def transfer_bundle(
    model_card: ModelCard | None, artifact_role: InstalledArtifactRole,
    repository: str | None = None, revision: str | None = None,
) -> ArtifactBundleConfig | None:
    """Select the exact files of this immutable repository transaction.

    Native groups include every role held by the requested source. Other
    companions must not inherit the owner's base bundle, whose files do not
    belong to their repository. Loader roots stay on the owning card.
    """
    if model_card is None:
        return None
    for source in model_card.native_music_artifact_sources():
        if (source.repository, source.revision) == (repository, revision):
            return source.download_bundle()
    return model_card.artifact_bundle if artifact_role == "base" else None


def video_companion_selection(
    owner_card: ModelCard | None, repository: str, revision: str | None
) -> frozenset[tuple[str, int | None]]:
    """The files, with declared sizes, an owning card names from one companion repository."""
    if owner_card is None or owner_card.video is None:
        return frozenset()
    return frozenset(
        (item.path, item.size_bytes)
        for item in owner_card.video.companions
        if item.repo is not None
        and str(item.repo) == repository
        and item.revision == revision
    )


def select_store_image_files(
    file_list: list[FileListEntry],
    model_card: ModelCard,
    repository: str,
    revision: str,
) -> list[FileListEntry]:
    """Select every declared image file at its exact size from one source group.

    Missing files or metadata conflicts fail before transfer; unrelated quants
    and projectors remain outside the image transaction.
    """
    if model_card.image is None:
        raise ValueError("image file selection requires a complete image profile")
    expected = model_card.image.files_for_source(repository, revision)
    if not expected:
        raise ValueError("image profile declares no files from the requested source")
    listed = {item.path: item for item in file_list}
    selected: list[FileListEntry] = []
    for item in expected:
        observed = listed.get(item.path)
        if observed is None:
            raise FileNotFoundError(f"Image component file is absent: {item.path}")
        if observed.size != item.size_bytes:
            raise ValueError(f"Image component size mismatch: {item.path}")
        selected.append(observed)
    if (
        repository == str(model_card.artifact_repository)
        and revision == model_card.source_revision
        and model_card.artifact_bundle is not None
    ):
        existing = {item.path: item for item in selected}
        for item in select_store_artifact_bundle_files(file_list, model_card):
            existing.setdefault(item.path, item)
        selected = list(existing.values())
    return selected


def select_store_native_music_files(
    file_list: list[FileListEntry], model_card: ModelCard, repository: str, revision: str
) -> list[FileListEntry]:
    """Select the complete native source group, refusing absent or stale objects."""
    expected = model_card.native_music_files_for_source(repository, revision)
    if not expected:
        raise ValueError("native music source is not declared by its owning card")
    listed = {item.path: item for item in file_list}
    selected: list[FileListEntry] = []
    for item in expected:
        observed = listed.get(item.path)
        if observed is None:
            raise FileNotFoundError(f"Native music component file is absent: {item.path}")
        if observed.size != item.size_bytes:
            raise ValueError(f"Native music component size mismatch: {item.path}")
        selected.append(observed)
    return selected


def select_store_video_companion_files(
    file_list: list[FileListEntry],
    owner_card: ModelCard,
    repository: str,
    revision: str,
) -> list[FileListEntry]:
    """The exact files an owning video card names from one companion repository.

    Each must be listed at the pinned revision, at its declared size when the
    card states one.
    """
    expected = [
        item
        for item in (
            owner_card.video.companions if owner_card.video is not None else ()
        )
        if item.repo is not None
        and str(item.repo) == repository
        and item.revision == revision
    ]
    if not expected:
        raise ValueError(
            f"{owner_card.model_id} names no companion files from {repository}@{revision}"
        )
    listed_by_path = {entry.path: entry for entry in file_list}
    selected: list[FileListEntry] = []
    for item in expected:
        observed = listed_by_path.get(item.path)
        if observed is None:
            raise FileNotFoundError(f"Video companion file is absent: {item.path}")
        if item.size_bytes is not None and observed.size != item.size_bytes:
            raise ValueError(
                f"Video companion size mismatch for {item.path}: expected "
                f"{item.size_bytes}, listing reports {observed.size}"
            )
        selected.append(observed)
    return selected


def select_store_artifact_bundle_files(
    file_list: list[FileListEntry], model_card: ModelCard
) -> list[FileListEntry]:
    """Resolve a signed v2 bundle to one exact, size-verified store transfer."""

    bundle = model_card.artifact_bundle
    if bundle is None:
        raise ValueError("artifact-bundle selection requires a v2 model card")
    listed_by_path = {entry.path: entry for entry in file_list}
    selected: list[FileListEntry] = []
    for expected in bundle.files:
        observed = listed_by_path.get(expected.path)
        if observed is None:
            raise FileNotFoundError(
                f"Signed artifact bundle file is absent: {expected.path}"
            )
        if observed.size != expected.size_bytes:
            raise ValueError(
                f"Signed artifact bundle size mismatch for {expected.path}: "
                f"expected {expected.size_bytes}, listing reports {observed.size}"
            )
        selected.append(observed)
    return selected


def has_gguf_projector(paths: Iterable[str]) -> bool:
    """Whether any path is a multimodal projector GGUF (``*mmproj*.gguf``).

    A vision GGUF ships its projector as a separate ``mmproj`` file alongside the
    LM weights; the store uses this both to detect that a repo is a vision GGUF
    (from its full file list) and to verify the projector actually landed before
    registering the model (#346).

    Matches the same convention as the model picker
    and the runner (``find_mmproj_file``): a case-sensitive ``.gguf`` extension
    (HF GGUF files are always lowercase-extension) with a case-insensitive
    ``mmproj`` in the **basename**. The runner identifies the projector by
    basename, so matching on the basename here (not anywhere in the path) keeps
    all three aligned and avoids misclassifying a non-projector GGUF that merely
    sits under a directory whose name contains ``mmproj``.
    """
    for path in paths:
        name = path.rsplit("/", 1)[-1]
        if name.endswith(".gguf") and "mmproj" in name.lower():
            return True
    return False


def _resolve_store_child_path(store_root: Path, registered_path: str) -> Path | None:
    """Resolve a registry path only when it remains below the store root."""

    base_norm = os.path.normpath(os.fspath(store_root))
    candidate_norm = os.path.normpath(os.path.join(base_norm, registered_path))
    if candidate_norm == base_norm or not candidate_norm.startswith(base_norm + os.sep):
        return None
    resolved_root = Path(base_norm).resolve()
    candidate = Path(candidate_norm).resolve()
    if candidate == resolved_root or not candidate.is_relative_to(resolved_root):
        return None
    return candidate


@final
class StoreModelEntry(BaseModel):
    """Metadata for a single model in the store registry.

    This is the value type stored in ``registry.json``.  It is intentionally
    minimal — the registry is an index, not a full catalogue.  Richer
    metadata (quantization, parameter count, etc.) lives in the model card
    accessible via the HuggingFace model ID.

    Attributes:
        model_id: HuggingFace-style model identifier,
            e.g. ``"mlx-community/Qwen3-30B-A3B-4bit"``.
        store_path: Path of the model directory **relative to** the store
            root, e.g. ``"mlx-community--Qwen3-30B-A3B-4bit"``.
        files: List of file paths relative to the model directory.
        downloaded_at: ISO 8601 UTC timestamp of when the model was
            registered in the store.
        total_bytes: Sum of all file sizes at registration time.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    model_id: str
    store_path: str
    files: list[str]
    downloaded_at: str
    total_bytes: int
    source_revision: str | None = None
    """Immutable Hugging Face commit that produced this entry, when pinned."""
    source_repository: str | None = None
    """Upstream repository that supplied the bytes; ``None`` means ``model_id``
    for entries written before repository-aware artifact identity."""
    # Whether the upstream repo ships a multimodal projector, recorded at
    # registration so the availability hot path can decide a vision GGUF's
    # completeness without an HF repo-list probe (#346). ``None`` on entries
    # written before this field existed (legacy): those fall back to a one-time
    # HF probe until they are re-registered.
    repo_has_projector: bool | None = None
    installed_card: InstalledCardRecord | None = None
    """Complete local card and manifest identity for air-gapped operation."""

    @field_validator("store_path")
    @classmethod
    def portable_path(cls, value: str) -> str:
        """Use ``/`` everywhere, as other computers read this index too."""
        return value.replace(os.sep, "/")

    @field_validator("files")
    @classmethod
    def portable_files(cls, value: list[str]) -> list[str]:
        """Use ``/`` in file names, as callers compare them with card paths."""
        return [name.replace(os.sep, "/") for name in value]


@final
class StoreRegistryIndex(BaseModel):
    """Schema-versioned rebuildable index for canonical store artifacts."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    schema_version: Literal[1] = 1
    entries: dict[str, StoreModelEntry]


@final
class StoreReconciliationTombstones(BaseModel):
    """Durable aliases that automatic cache reconciliation must not restore."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    schema_version: Literal[1] = 1
    deleted_aliases: dict[str, str]
    """Model aliases mapped to the UTC time their operator deletion committed."""


def read_reconciliation_tombstones(store_path: Path) -> frozenset[str]:
    """Return aliases suppressed from automatic peer-cache reconciliation.

    A malformed tombstone file raises instead of silently treating every alias
    as eligible for import. Losing deletion intent is less safe than pausing
    reconciliation until the operator repairs the small metadata file.

    Args:
        store_path: Canonical model-store root.

    Returns:
        The aliases retained as operator-deletion tombstones.

    Raises:
        ValueError: If the durable tombstone file is malformed.
        OSError: If the file exists but cannot be read.
    """

    path = store_path / _RECONCILIATION_TOMBSTONES_RELATIVE_PATH
    if not path.exists():
        return frozenset()
    index = StoreReconciliationTombstones.model_validate_json(
        path.read_bytes(), strict=False
    )
    return frozenset(index.deleted_aliases)


@dataclass
class StoreDownloadStatus:
    """Tracks the progress of a store-side HuggingFace download."""

    model_id: str
    source_revision: str | None = None
    source_repository: str | None = None
    pinned_gguf: str | None = None
    extra_pinned_gguf: tuple[str, ...] = ()
    model_card: ModelCard | None = None
    artifact_role: InstalledArtifactRole = "base"
    owner_model_id: str | None = None
    owner_card_id: str | None = None
    status: Literal["pending", "downloading", "complete", "failed", "cancelled"] = (
        "pending"
    )
    progress: float = 0.0
    error: str | None = None


class ModelStoreCapacityError(RuntimeError):
    """Raised before a canonical store transfer that would consume headroom."""


def _declared_companion_aliases(card: ModelCard) -> frozenset[str]:
    """Store aliases of every separately stored companion ``card`` declares."""
    from skulk.download.download_utils import companion_download_specs

    aliases = {
        str(shard.model_card.model_id)
        for shard, _, _ in companion_download_specs(card)
    }
    # Native music components were once stored under their repository name, and
    # the store still accepts those entries for a matching artifact.
    aliases.update(
        source.repository
        for source in card.native_music_artifact_sources()
        if source.repository != str(card.artifact_repository)
    )
    return frozenset(aliases)


def _unused_companion_aliases(
    deleted: StoreModelEntry,
    remaining: Mapping[str, StoreModelEntry],
    downloads: Iterable[StoreDownloadStatus] = (),
) -> frozenset[str]:
    """Companion aliases that deleting ``deleted`` leaves unused.

    A companion qualifies only when the deleted base declares it and no other
    stored or downloading model declares it too, whether or not the store holds
    it. A model whose companions cannot be resolved makes the answer empty:
    keeping a companion costs disk, removing one a model still needs breaks
    speculative decoding or vision until it is fetched again.

    Args:
        deleted: Registry entry of the base model being deleted.
        remaining: Registry entries left after removing ``deleted``.
        downloads: Known store downloads; unfinished ones count as users.

    Returns:
        Declared aliases that no remaining model needs.
    """
    from skulk.shared.models.model_cards import ModelId, get_card

    installed = deleted.installed_card
    if installed is None or installed.artifact_role != "base":
        return frozenset()
    try:
        candidates = _declared_companion_aliases(installed.model_card)
        if not candidates:
            return frozenset()
        still_declared: set[str] = set()
        unresolved: set[str] = set()
        arriving: set[str] = set()
        for alias, other in remaining.items():
            other_record = other.installed_card
            if other_record is None:
                # Stored before card records existed: the catalog may know it.
                card = get_card(ModelId(alias))
                if card is None:
                    unresolved.add(alias)
                    continue
            elif other_record.artifact_role != "base":
                continue
            else:
                card = other_record.model_card
            still_declared |= _declared_companion_aliases(card)
        for download in downloads:
            if download.status not in ("pending", "downloading"):
                continue
            # The model may not be registered yet, and a companion download
            # carries its owner's card, so either way this names the user.
            arriving.add(download.model_id)
            if download.model_card is None:
                unresolved.add(download.model_id)
            else:
                still_declared |= _declared_companion_aliases(download.model_card)
        # An unknown entry some known model declares is itself a companion and
        # uses none. Any other unknown entry might need one of the candidates.
        unknown_users = unresolved - candidates - still_declared
        if unknown_users:
            logger.info(
                f"ModelStore: kept companions of {deleted.model_id}; "
                f"{len(unknown_users)} stored or downloading models have no "
                "card to check"
            )
            return frozenset()
    except Exception:  # noqa: BLE001 - deletion must not fail on companion lookup
        logger.opt(exception=True).warning(
            f"ModelStore: kept companions of {deleted.model_id}; their users "
            "could not be resolved"
        )
        return frozenset()
    return candidates - still_declared - arriving


def _orphaned_companion_aliases(
    unused: Iterable[str], remaining: Mapping[str, StoreModelEntry]
) -> tuple[str, ...]:
    """The unused aliases the store holds as companions, sorted.

    An alias stored as a base model, or with no record of its role, is kept.
    """
    orphaned: list[str] = []
    for alias in sorted(unused):
        companion = remaining.get(alias)
        if companion is None:
            continue
        record = companion.installed_card
        if record is None or record.artifact_role == "base":
            continue
        orphaned.append(alias)
    return tuple(orphaned)


@final
class ModelStore:
    """Manages the model registry on the store host node.

    Instantiated once per process on the store host.  Worker nodes do not
    use this class directly.

    The registry is a JSON file at ``{store_path}/registry.json``.
    It maps ``model_id → StoreModelEntry``.

    Example usage (store-host management script)::

        from pathlib import Path
        from skulk.store.model_store import ModelStore

        store = ModelStore(Path("/Volumes/ModelStore/models"))
        model_path = Path("/Volumes/ModelStore/models/mlx-community--Qwen3-30B-A3B-4bit")
        files = [str(p.relative_to(model_path)) for p in model_path.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file())
        store.register_model("mlx-community/Qwen3-30B-A3B-4bit", model_path, files, total)
    """

    def __init__(
        self,
        store_path: Path,
        *,
        recover_installed_cards: bool = True,
    ) -> None:
        """
        Args:
            store_path: Absolute path to the model store root directory on the
                store host.  This directory must be readable by the Skulk process
                and writable for registry updates.
            recover_installed_cards: Rebuild the registry index from complete
                adjacent sidecars. Authoritative store construction enables this;
                transient read-only clients must disable it so ordinary path
                resolution cannot scan or rewrite the store.
        """
        self._store_path = store_path
        self._registry_path = store_path / "registry.json"
        self._reconciliation_tombstones_path = (
            store_path / _RECONCILIATION_TOMBSTONES_RELATIVE_PATH
        )
        self._legacy_registry_backup_path = (
            store_path / "registry.pre-installed-cards.json"
        )
        self._active_downloads: dict[str, StoreDownloadStatus] = {}
        self._download_lock = asyncio.Lock()
        self._download_transfer_lock = asyncio.Lock()
        self._download_tasks: set[asyncio.Task[None]] = set()
        self._download_tasks_by_model: dict[str, asyncio.Task[None]] = {}
        if recover_installed_cards:
            self._rebuild_registry_from_sidecars()

    @property
    def store_path(self) -> Path:
        """Absolute path to the model store root directory."""
        return self._store_path

    def is_in_store(self, model_id: str) -> bool:
        """Return ``True`` if *model_id* is in the registry **and** its
        directory exists on disk.

        Both conditions must be true: a registry entry whose directory has
        been deleted returns ``False``.

        Args:
            model_id: HuggingFace-style model ID.
        """
        return self.get_store_path(model_id) is not None

    @asynccontextmanager
    async def preservation_lease(
        self, *, cancelled: Callable[[], bool] | None = None
    ) -> AsyncIterator[None]:
        """Fence exact installed preservation against this owner's byte mutations.

        The caller retains the lease until its exclusively owned byte process
        has stopped. This is the existing download/import/eviction fence, not a
        second ModelStore writer or a lease on a different store instance.
        """
        if cancelled is None:
            await self._download_transfer_lock.acquire()
        else:
            while True:
                if cancelled():
                    raise ValueError("preservation lease cancelled before byte work")
                try:
                    await asyncio.wait_for(self._download_transfer_lock.acquire(), 0.1)
                except TimeoutError:
                    continue
                break
        try:
            yield
        finally:
            self._download_transfer_lock.release()

    @asynccontextmanager
    async def _download_admission(
        self, model_id: str, verify_native_cache: Callable[[], bool] | None
    ) -> AsyncIterator[bool]:
        """Verify reusable native bytes without blocking transfer cancellation.

        Pending requests and new aliases need only the short admission lock.
        Cache readers wait for the publication fence without that lock, then
        recheck the exact status before admitting a result. Keep the fence while
        using the verified bytes. An off-thread sidecar refresh must also drain
        before cancellation releases this fence.
        """
        if verify_native_cache is None:
            async with self._download_lock:
                yield True
            return
        while True:
            async with self._download_lock:
                observed = self._active_downloads.get(model_id)
                observed_status = observed.status if observed is not None else None
                if observed_status in {"pending", "downloading"} or (
                    observed_status != "complete" and not self.is_in_store(model_id)
                ):
                    yield False
                    return
            async with self._download_transfer_lock:
                verified = await _settled_store_io(verify_native_cache)
                async with self._download_lock:
                    current = self._active_downloads.get(model_id)
                    if current is not observed or (
                        current is not None and current.status != observed_status
                    ):
                        continue
                    yield verified
                    return

    def get_store_path(self, model_id: str) -> Path | None:
        """Return the absolute path to *model_id*'s directory, or ``None``.

        Returns ``None`` if the model is not in the registry, or if the
        registered directory no longer exists on disk.

        Args:
            model_id: HuggingFace-style model ID.
        """
        registry = self._read_registry()
        entry = registry.get(model_id)
        if entry is None:
            return None
        model_path = _resolve_store_child_path(self._store_path, entry.store_path)
        if model_path is None:
            logger.warning(
                f"ModelStore: ignoring unsafe registry path for {model_id}: "
                f"{entry.store_path!r}"
            )
            return None
        if not model_path.exists():
            return None
        return model_path

    def is_registered(self, model_id: str) -> bool:
        """Whether an alias is taken, even while its files are out of reach."""
        return model_id in self._read_registry()

    def get_entry(self, model_id: str) -> StoreModelEntry | None:
        """Return one registered model entry, or ``None`` when unavailable."""

        entry = self._read_registry().get(model_id)
        if entry is None:
            return None
        model_path = _resolve_store_child_path(self._store_path, entry.store_path)
        if model_path is None or not model_path.exists():
            return None
        return entry

    def entry_matches_revision(
        self, model_id: str, source_revision: str | None
    ) -> bool:
        """Return whether the canonical entry matches the requested revision."""

        entry = self.get_entry(model_id)
        return entry is not None and entry.source_revision == source_revision

    def _entry_holds_companion_files(
        self,
        entry: StoreModelEntry,
        owner_card: ModelCard,
        repository: str,
        revision: str | None,
    ) -> bool:
        """Whether a stored video companion holds every file ``owner_card`` names.

        Several cards can pin one companion repository at one revision while
        naming different files from it; an entry fetched for one of them serves
        another only when it already holds that card's files at their sizes.
        """
        expected = [
            item
            for item in (
                owner_card.video.companions if owner_card.video is not None else ()
            )
            if item.repo is not None
            and str(item.repo) == repository
            and item.revision == revision
        ]
        model_path = _resolve_store_child_path(self._store_path, entry.store_path)
        if not expected or model_path is None:
            return False
        for item in expected:
            candidate = model_path / item.path
            try:
                if not candidate.is_file() or (
                    item.size_bytes is not None
                    and candidate.stat().st_size != item.size_bytes
                ):
                    return False
            except OSError:
                return False
        return True

    def entry_matches_artifact(
        self,
        model_id: str,
        source_revision: str | None,
        source_repository: str | None,
        model_card: ModelCard | None = None,
        artifact_role: InstalledArtifactRole = "base",
        *, verify_hashes: bool = False,
    ) -> bool:
        """Return whether the canonical entry matches the complete byte source.

        A companion is matched by repository and revision: ``model_card`` is its
        owner then, whose bundle describes the owner's bytes, not the companion's.
        ``verify_hashes`` additionally checks retained digests and original
        native object pins. Cache admission calls that mode in a background
        thread while holding the canonical publication fence; inventory probes
        retain the metadata-only default.
        """
        entry = self.get_entry(model_id)
        if entry is None or entry.source_revision != source_revision:
            return False
        registered_repository = entry.source_repository or entry.model_id
        requested_repository = source_repository or model_id
        if registered_repository != requested_repository:
            return False
        if model_card is not None and model_card.native_music_artifact_sources():
            expected = model_card.native_music_files_for_source(requested_repository, source_revision)
            installed = entry.installed_card
            model_path = _resolve_store_child_path(self._store_path, entry.store_path)
            if not expected or installed is None or model_path is None or installed.artifact_role != artifact_role:
                return False
            if (
                expected != installed.model_card.native_music_files_for_source(requested_repository, source_revision)
                or not verify_installed_card(model_path, installed, verify_hashes=verify_hashes)
            ):
                return False
            if artifact_role == "base":
                deleted = read_reconciliation_tombstones(self._store_path)
                return all(str(source.model_id()) not in deleted and any(self.entry_matches_artifact(
                    alias, source.revision, source.repository, model_card, "music_component", verify_hashes=verify_hashes
                ) for alias in (str(source.model_id()), source.repository)) for source in model_card.native_music_artifact_sources()
                    if source.repository != str(model_card.artifact_repository))
            return artifact_role == "music_component"
        if artifact_role == "video_companion" and model_card is not None:
            return self._entry_holds_companion_files(
                entry, model_card, requested_repository, source_revision
            )
        bundle = transfer_bundle(model_card, artifact_role)
        if bundle is None:
            return True
        installed = entry.installed_card
        if installed is None or installed.artifact_bundle_id != bundle.bundle_id:
            return False
        model_path = _resolve_store_child_path(self._store_path, entry.store_path)
        if model_path is None or not verify_installed_card(model_path, installed, verify_hashes=verify_hashes):
            return False
        installed_sizes = {item.path: item.size_bytes for item in installed.files}
        requested_sizes = {item.path: item.size_bytes for item in bundle.files}
        return installed_sizes == requested_sizes

    def list_models(self) -> list[StoreModelEntry]:
        """Return all :class:`StoreModelEntry` objects currently in the registry
        whose directories still exist on disk.

        Entries whose model directory has been removed are silently excluded.
        """
        registry = self._read_registry()
        return [
            entry
            for entry in registry.values()
            if (
                (
                    model_path := _resolve_store_child_path(
                        self._store_path, entry.store_path
                    )
                )
                is not None
                and model_path.exists()
            )
        ]

    def unavailable_aliases(self) -> tuple[str, ...]:
        """Registered aliases whose files are missing, such as an unplugged drive.

        They still own their names, so another model must not take one over.
        """
        present = {entry.model_id for entry in self.list_models()}
        return tuple(sorted(set(self._read_registry()) - present))

    def delete_model(self, model_id: str) -> bool:
        """Remove *model_id* from the registry and delete its files from disk.

        Returns ``True`` if the model was found and deleted, ``False`` if not
        in the registry.
        """
        import shutil

        registry = self._read_registry()
        entry = registry.pop(model_id, None)
        if entry is None:
            return False
        # A base model's companions (MTP sidecars, assistant drafts, split
        # vision weights, image components) are separate registry entries.
        # Deleting only the base left them behind, so deleting a model never
        # returned all of its disk. Remove the companions no remaining model
        # still declares; one shared by another model stays.
        unused_companions = _unused_companion_aliases(
            entry, registry, self._active_downloads.values()
        )
        orphaned_companions = _orphaned_companion_aliases(unused_companions, registry)
        removed = [(model_id, entry)]
        for companion_alias in orphaned_companions:
            companion_entry = registry.pop(companion_alias)
            removed.append((companion_alias, companion_entry))
        # Persist deletion intent before removing either the canonical bytes or
        # the index entry. A node that missed the best-effort staged eviction may
        # otherwise advertise its retained copy and cause reconciliation to
        # resurrect the model immediately after this method reports success.
        for removed_alias, _ in removed:
            self._record_reconciliation_tombstone(removed_alias)
        # Its owner's deletion does not suppress a shared source, and a node may
        # cache one under another name, so mark the exact unused source too.
        if entry.installed_card is not None:
            for source_id, aliases in shared_source_ids(
                entry.installed_card.model_card
            ).items():
                if aliases <= unused_companions:
                    self._record_reconciliation_tombstone(
                        shared_source_deletion_key(source_id)
                    )
        # Remove files from disk
        for removed_alias, removed_entry in removed:
            model_path = _resolve_store_child_path(
                self._store_path, removed_entry.store_path
            )
            if model_path is None:
                logger.warning(
                    f"ModelStore: removed unsafe registry entry for {removed_alias} "
                    f"without deleting {removed_entry.store_path!r}"
                )
            elif model_path.exists():
                shutil.rmtree(model_path, ignore_errors=True)
                if removed_alias == model_id:
                    logger.info(f"ModelStore: deleted {model_id} from {model_path}")
                else:
                    logger.info(
                        f"ModelStore: deleted {removed_alias}, a companion no "
                        f"remaining model uses, with {model_id} from {model_path}"
                    )
        # Update registry
        self._store_path.mkdir(parents=True, exist_ok=True)
        self._write_registry(registry)
        # Drop a *terminal* cached download status for the deleted model. Leaving
        # a stale "complete" here makes a later request_download short-circuit and
        # never re-fetch the model we just removed (the registry entry and files
        # are gone but the in-memory status would still say complete). Only clear
        # complete/failed/cancelled entries: an in-flight (pending/downloading) entry is
        # held by a live _do_download task, and popping it would crash that task
        # (it reads self._active_downloads[model_id]). request_download also
        # re-checks is_in_store as a backstop, so a surviving in-flight entry that
        # later completes against a since-deleted model is still self-correcting.
        for removed_alias, _ in removed:
            cached = self._active_downloads.get(removed_alias)
            if cached is not None and cached.status in (
                "complete",
                "failed",
                "cancelled",
            ):
                del self._active_downloads[removed_alias]
        return True

    async def delete_model_serialized(self, model_id: str) -> bool:
        """Delete one alias while excluding downloads and peer imports.

        Args:
            model_id: Store alias selected for operator deletion.

        Returns:
            ``True`` when the alias existed and was deleted.

        Side effects:
            Writes the durable reconciliation tombstone and removes canonical
            bytes while holding the publication lock and the download admission
            lock, so no new download can start needing a companion between the
            check for its users and its removal. Cancellation waits for the
            filesystem work to finish before either lock is released.
        """

        async with self._download_transfer_lock, self._download_lock:
            return await _settled_store_io(lambda: self.delete_model(model_id))

    def register_model(
        self,
        model_id: str,
        model_path: Path,
        files: list[str],
        total_bytes: int,
        repo_has_projector: bool | None = None,
        source_revision: str | None = None,
        source_repository: str | None = None,
        installed_card: InstalledCardRecord | None = None,
    ) -> None:
        """Add or update *model_id* in the registry.

        If an entry already exists for this model it is overwritten (idempotent).

        Args:
            model_id: HuggingFace-style model ID,
                e.g. ``"mlx-community/Qwen3-30B-A3B-4bit"``.
            model_path: Absolute path to the model directory on the store host.
                Must be inside ``store_path``.
            files: List of file paths relative to *model_path*.
            total_bytes: Sum of file sizes in bytes.
            repo_has_projector: Whether the source repository contains a GGUF
                vision projector, or ``None`` when not probed.
            source_revision: Full immutable Hugging Face commit represented by
                this entry, or ``None`` for mutable ``main``. Registration
                writes the matching filesystem marker before publishing the
                registry entry so revision-aware runners resolve the same path.
            source_repository: Upstream Hugging Face repository that supplied
                the bytes, or ``None`` when it is identical to ``model_id``.
            installed_card: Full local card and byte manifest retained beside
                the artifact for registry-independent restart.
        """
        from skulk.download.download_utils import write_source_revision_marker

        base_real = os.path.realpath(os.fspath(self._store_path))
        model_real = os.path.realpath(os.fspath(model_path))
        if model_real == base_real or not model_real.startswith(base_real + os.sep):
            raise ValueError(f"Model path must be contained by the store: {model_path}")
        resolved_root = Path(base_real)
        resolved_model_path = Path(model_real)
        relative_path = str(resolved_model_path.relative_to(resolved_root))
        effective_files = list(files)
        if installed_card is not None:
            write_installed_card(resolved_model_path, installed_card)
            sidecar_name = INSTALLED_CARD_RELATIVE_PATH.as_posix()
            if sidecar_name not in effective_files:
                effective_files.append(sidecar_name)
        entry = StoreModelEntry(
            model_id=model_id,
            store_path=relative_path,
            files=effective_files,
            downloaded_at=datetime.now(tz=timezone.utc).isoformat(),
            total_bytes=total_bytes,
            repo_has_projector=repo_has_projector,
            source_revision=source_revision,
            source_repository=source_repository,
            installed_card=installed_card,
        )
        write_source_revision_marker(resolved_model_path, source_revision)
        self._write_registry_entry(entry)
        logger.info(
            f"ModelStore: registered {model_id} at {relative_path} "
            f"({total_bytes:,} bytes, {len(effective_files)} files)"
        )

    def publish_recovery_generation(
        self,
        home: Path,
        generation_id: str,
        index: StoreRegistryIndex,
        *,
        deletions: dict[str, str],
        existing_companions: dict[str, str],
    ) -> Path:
        """Commit an already verified whole recovery under this owner's lease.

        The known byte worker owns staging, while only this live store instance
        writes the canonical index. Hidden unindexed generations are never
        discovered as partial companion installations after a crash.
        """
        if len(generation_id) != 64 or any(
            char not in "0123456789abcdef" for char in generation_id
        ):
            raise ValueError("invalid recovery generation identity")
        registry = self._read_registry()
        current_deletions = self._read_reconciliation_tombstone_index().deleted_aliases
        selected_deletions = {
            alias: stamp
            for alias, stamp in current_deletions.items()
            if alias in index.entries
        }
        if selected_deletions != deletions:
            raise ValueError("reviewed operator deletions changed")
        for alias, entry in index.entries.items():
            previous = registry.get(alias)
            if (
                alias in existing_companions
                and previous is not None
                and previous.installed_card is not None
                and entry.installed_card is not None
            ):
                from skulk.store.preservation_compatibility import compatible_companion

                if hashlib.sha256(
                    previous.model_dump_json().encode()
                ).hexdigest() != existing_companions[alias] or not compatible_companion(
                    previous.installed_card, entry.installed_card
                ):
                    raise ValueError("reviewed companion generation changed")
                continue
            if previous is not None and (
                previous.installed_card is None
                or entry.installed_card is None
                or previous.installed_card.preservation
                != entry.installed_card.preservation
                or previous.installed_card.files != entry.installed_card.files
                or previous.installed_card.model_card != entry.installed_card.model_card
            ):
                raise ValueError("recovery cannot replace an existing alias")
        existing = [alias in registry for alias in index.entries]
        if all(existing):
            if existing_companions:
                raise ValueError("an existing primary cannot be replaced")
            self._reconcile_recovery_deletions()
            return home
        if deletions:
            from skulk.store.preservation_admissions import write_recovery_admission

            manifest = next(iter(index.entries.values())).installed_card
            if manifest is None or manifest.preservation is None:
                raise ValueError("missing recovery consent identity")
            write_recovery_admission(
                home, manifest.preservation.manifest_id, tuple(index.entries), deletions
            )
        # A missing index after an uncertain commit cannot prove that a hidden
        # generation was never indexed. Establish a durable empty baseline on
        # first publication so explicit cleanup can fail closed on index loss.
        if not self._registry_path.exists():
            self._write_registry(registry, durable=True)
        generations = self._store_path / ".recoveries"
        generations.mkdir(mode=0o700, exist_ok=True)
        target = generations / generation_id
        if target.exists():
            raise ValueError("unindexed recovery generation needs reconciliation")
        # Both trees are staged on the store filesystem, so this cannot degrade
        # to a partial cross-device copy.
        home.rename(target)
        from skulk.utils.runtime_files import sync_directory

        sync_directory(generations)
        for alias, entry in index.entries.items():
            relative = (
                (target / "model-store" / entry.store_path)
                .relative_to(self._store_path)
                .as_posix()
            )
            registry[alias] = entry.model_copy(update={"store_path": relative})
        self._write_registry(registry, durable=True)
        # Windows flushes a file only through a handle that may write to it.
        with (self._registry_path).open("r+b") as stream:
            os.fsync(stream.fileno())
        sync_directory(self._store_path)
        self._reconcile_recovery_deletions()
        return target

    def _reconcile_recovery_deletions(self) -> None:
        """Honor only committed local restore consent; never replay byte work."""
        from skulk.store.preservation_admissions import (
            committed_deletion_acknowledgements,
        )

        tombstones = self._read_reconciliation_tombstone_index()
        if not tombstones.deleted_aliases:
            return
        registry = self._read_registry()
        acknowledged = committed_deletion_acknowledgements(
            self._store_path, registry, tombstones.deleted_aliases
        )
        # A shared source restored with its model is wanted again under any name.
        remaining = frozenset(tombstones.deleted_aliases) - acknowledged
        restored = {
            shared_source_deletion_key(source_id)
            for entry in registry.values()
            if entry.store_path.startswith(".recoveries/")
            and (record := entry.installed_card) is not None
            and record.preservation is not None
            and not installed_artifact_deleted(record, remaining)
            and (source_id := shared_source_id(record)) is not None
        }
        acknowledged |= restored & remaining
        if acknowledged:
            self._write_reconciliation_tombstone_index(
                tombstones.model_copy(
                    update={
                        "deleted_aliases": {
                            alias: stamp
                            for alias, stamp in tombstones.deleted_aliases.items()
                            if alias not in acknowledged
                        }
                    }
                )
            )

    def list_files_for_model(self, model_id: str) -> list[str] | None:
        """Return the file list for *model_id* from the registry, or ``None``.

        ``None`` means the model is not in the registry (equivalent to
        ``is_in_store() == False``).

        Args:
            model_id: HuggingFace-style model ID.
        """
        registry = self._read_registry()
        entry = registry.get(model_id)
        if entry is None:
            return None
        return entry.files

    # ------------------------------------------------------------------
    # Registry I/O (synchronous)
    # ------------------------------------------------------------------

    def _read_registry(self) -> dict[str, StoreModelEntry]:
        """Read and parse ``registry.json``.  Returns empty dict on any error."""
        if not self._registry_path.exists():
            return {}
        try:
            data: object = json.loads(self._registry_path.read_text())
            if not isinstance(data, dict):
                logger.warning("ModelStore: registry.json is not a dict — resetting")
                return {}
            if "schema_version" in data or "entries" in data:
                return StoreRegistryIndex.model_validate(data, strict=False).entries
            # V0 was an unversioned mapping. It remains readable and migrates
            # atomically the next time any entry changes.
            return {
                key: StoreModelEntry.model_validate(value, strict=False)
                for key, value in data.items()
                if isinstance(key, str)
            }
        except Exception as exc:
            logger.warning(f"ModelStore: failed to read registry: {exc}")
            return {}

    def _write_registry_entry(self, entry: StoreModelEntry) -> None:
        """Atomically upsert *entry* in ``registry.json``."""
        self._store_path.mkdir(parents=True, exist_ok=True)
        registry = self._read_registry()
        registry[entry.model_id] = entry
        self._write_registry(registry)

    def _write_registry(
        self, registry: dict[str, StoreModelEntry], *, durable: bool = False
    ) -> None:
        """Atomically replace the versioned rebuildable registry index."""

        self._store_path.mkdir(parents=True, exist_ok=True)
        if (
            self._registry_path.is_file()
            and not self._legacy_registry_backup_path.exists()
        ):
            try:
                existing_bytes = self._registry_path.read_bytes()
                existing_payload: object = json.loads(existing_bytes)
                if isinstance(existing_payload, dict) and not (
                    "schema_version" in existing_payload
                    or "entries" in existing_payload
                ):
                    backup_temporary = self._legacy_registry_backup_path.with_name(
                        f".{self._legacy_registry_backup_path.name}.tmp"
                    )
                    backup_temporary.write_bytes(existing_bytes)
                    backup_temporary.replace(self._legacy_registry_backup_path)
            except (OSError, ValueError):
                # A corrupt index is recovered from sidecars; there is no valid
                # legacy index to preserve as the migration backup.
                pass
        temporary = self._registry_path.with_name(".registry.json.tmp")
        with temporary.open("w") as stream:
            _ = stream.write(
                StoreRegistryIndex(entries=registry).model_dump_json(indent=2)
            )
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        temporary.replace(self._registry_path)

    def _read_reconciliation_tombstone_index(
        self,
    ) -> StoreReconciliationTombstones:
        """Read durable automatic-import suppression metadata."""

        if not self._reconciliation_tombstones_path.exists():
            return StoreReconciliationTombstones(deleted_aliases={})
        return StoreReconciliationTombstones.model_validate_json(
            self._reconciliation_tombstones_path.read_bytes(),
            strict=False,
        )

    def _write_reconciliation_tombstone_index(
        self,
        index: StoreReconciliationTombstones,
    ) -> None:
        """Atomically replace durable automatic-import suppression metadata."""

        self._reconciliation_tombstones_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._reconciliation_tombstones_path.with_name(
            f".{self._reconciliation_tombstones_path.name}.tmp"
        )
        temporary.write_text(index.model_dump_json(indent=2))
        temporary.replace(self._reconciliation_tombstones_path)

    def _record_reconciliation_tombstone(self, model_id: str) -> None:
        """Persist one operator-deleted alias before its bytes are removed."""

        index = self._read_reconciliation_tombstone_index()
        deleted_aliases = dict(index.deleted_aliases)
        deleted_aliases[model_id] = datetime.now(tz=timezone.utc).isoformat()
        self._write_reconciliation_tombstone_index(
            StoreReconciliationTombstones(deleted_aliases=deleted_aliases)
        )

    def _clear_reconciliation_tombstone(self, model_id: str) -> None:
        """Allow a successful explicit download to reintroduce one alias."""

        index = self._read_reconciliation_tombstone_index()
        if model_id not in index.deleted_aliases:
            return
        deleted_aliases = dict(index.deleted_aliases)
        del deleted_aliases[model_id]
        self._write_reconciliation_tombstone_index(
            StoreReconciliationTombstones(deleted_aliases=deleted_aliases)
        )

    async def refresh_recovered_generations(
        self,
        current_registry_cards: Iterable[ModelCard],
    ) -> None:
        """Re-select recovered generations after signed catalog discovery.

        Store construction intentionally recovers installed sidecars before any
        registry access. Once TUF discovery completes, this second pass makes
        current signed identity outrank a preserved prior index selection.
        """

        current_registry_ids = {
            str(card.model_id): card.registry_card_id
            for card in current_registry_cards
            if card.registry_card_id is not None
        }
        async with self._download_transfer_lock:
            await asyncio.to_thread(
                self._rebuild_registry_from_sidecars,
                current_registry_ids,
            )

    async def recover_installed_cards_serialized(self) -> None:
        """Adopt complete adjacent sidecars without transferring model bytes.

        Reconciliation can create a sidecar for a canonical pre-upgrade entry
        after this process constructed the store. Refresh the rebuildable index
        under the publication lock so the existing generation becomes complete
        in place and is never selected as its own peer-import source.
        """

        async with self._download_transfer_lock:
            await asyncio.to_thread(self._rebuild_registry_from_sidecars)

    def _companion_aliases_in_use(self, deleted: frozenset[str]) -> frozenset[str]:
        """Aliases of the companions that models still in this store declare.

        Reads the index and the files' own records, so a lost index does not
        make a companion look unused.
        """
        records = [entry.installed_card for entry in self._read_registry().values()]
        for directory in self._store_path.iterdir():
            if directory.is_dir() and not directory.name.startswith("."):
                with contextlib.suppress(OSError, ValueError):
                    records.append(read_installed_card(directory))
        aliases: set[str] = set()
        for record in records:
            if (
                record is not None
                and record.artifact_role == "base"
                and record.artifact_model_id not in deleted
            ):
                try:
                    aliases |= _declared_companion_aliases(record.model_card)
                except Exception:  # noqa: BLE001 - one card must not stop the store
                    logger.opt(exception=True).warning(
                        "ModelStore: could not resolve the companions of "
                        f"{record.artifact_model_id}"
                    )
        return frozenset(aliases)

    def _rebuild_registry_from_sidecars(
        self,
        current_registry_ids: dict[str, str] | None = None,
    ) -> None:
        """Recover missing index entries from artifact-owned sidecars.

        The index is intentionally rebuildable: a torn or removed
        ``registry.json`` must not make complete air-gapped artifacts disappear.
        Existing entries win unless a valid sidecar provides the same model id,
        in which case the sidecar refreshes the installed-card payload.
        """

        if not self._store_path.is_dir():
            return
        registry = self._read_registry()
        self._reconcile_recovery_deletions()
        tombstoned_aliases = frozenset(
            self._read_reconciliation_tombstone_index().deleted_aliases
        )
        in_use: frozenset[str] | None = None

        def kept_for_another_model(record: InstalledCardRecord) -> bool:
            """Whether only the deleted first owner of a companion is gone."""
            nonlocal in_use
            if (
                record.artifact_role == "base"
                or record.artifact_model_id in tombstoned_aliases
                # Exact shared sources have their own rule and never need this.
                or shared_source_id(record) is not None
            ):
                return False
            if in_use is None:
                in_use = self._companion_aliases_in_use(tombstoned_aliases)
            return record.artifact_model_id in in_use

        changed = False
        for model_id, entry in tuple(registry.items()):
            retained = entry.installed_card
            if model_id in tombstoned_aliases or (
                retained is not None
                and installed_artifact_deleted(retained, tombstoned_aliases)
                and not kept_for_another_model(retained)
            ):
                del registry[model_id]
                changed = True
                continue
            if retained is None:
                continue
            model_directory = _resolve_store_child_path(
                self._store_path, entry.store_path
            )
            try:
                adjacent = (
                    read_installed_card(model_directory)
                    if model_directory is not None
                    else None
                )
            except (OSError, ValueError):
                adjacent = None
            if (
                model_directory is not None
                and adjacent is None
                and retained.model_card.native_music_artifact_sources()
                and not (model_directory / INSTALLED_CARD_RELATIVE_PATH).exists()
                and not (model_directory / INSTALLED_CARD_RELATIVE_PATH).is_symlink()
                and verify_installed_card(
                    model_directory, retained, verify_hashes=True
                )
            ):
                # The intact index is another retained copy of this owner's
                # record. Verify every original object before restoring only
                # the absent sidecar; otherwise startup would discard the last
                # metadata needed for an offline repair of healthy bytes.
                write_installed_card(model_directory, retained)
                adjacent = retained
            if (
                model_directory is None
                or adjacent != retained
                or not verify_installed_card(model_directory, retained)
            ):
                logger.warning(
                    f"ModelStore: removing incomplete installed index entry "
                    f"for {model_id}; reconciliation may recover a healthy replica"
                )
                del registry[model_id]
                changed = True
        recovered_by_model: dict[str, list[StoreModelEntry]] = {}
        for model_directory in self._store_path.iterdir():
            if not model_directory.is_dir() or model_directory.name.startswith("."):
                continue
            try:
                record = read_installed_card(model_directory)
            except (OSError, ValueError) as error:
                logger.warning(
                    f"ModelStore: ignoring invalid installed-card sidecar at "
                    f"{model_directory}: {error}"
                )
                continue
            if record is None:
                continue
            if automatic_import_refused(
                record, tombstoned_aliases
            ) and not kept_for_another_model(record):
                logger.info(
                    "ModelStore: suppressing sidecar recovery for "
                    f"operator-deleted alias {record.artifact_model_id}"
                )
                continue
            if not verify_installed_card(model_directory, record):
                logger.warning(
                    f"ModelStore: ignoring incomplete installed artifact at "
                    f"{model_directory} while rebuilding the registry"
                )
                continue
            files = [
                *(entry.path for entry in record.files),
                INSTALLED_CARD_RELATIVE_PATH.as_posix(),
            ]
            relative_path = str(
                model_directory.resolve().relative_to(self._store_path.resolve())
            )
            previous = registry.get(record.artifact_model_id)
            recovered = StoreModelEntry(
                model_id=record.artifact_model_id,
                store_path=relative_path,
                files=files,
                downloaded_at=(
                    previous.downloaded_at
                    if previous is not None
                    else record.captured_at.isoformat()
                ),
                total_bytes=sum(entry.size_bytes for entry in record.files),
                source_revision=record.artifact_revision,
                source_repository=record.artifact_repository,
                repo_has_projector=(
                    previous.repo_has_projector if previous is not None else None
                ),
                installed_card=record,
            )
            recovered_by_model.setdefault(record.artifact_model_id, []).append(
                recovered
            )
        for model_id, candidates in recovered_by_model.items():
            previous = registry.get(model_id)
            if (
                previous is not None
                and previous.installed_card is not None
                and previous.installed_card.preservation is not None
                and previous.store_path.startswith(".recoveries/")
            ):
                # A complete committed recovery is an explicit receiver choice.
                # Healthy legacy copies left for running readers cannot undo it.
                continue
            previous_identity = (
                previous.installed_card.installed_identity
                if previous is not None and previous.installed_card is not None
                else None
            )
            previous_path = previous.store_path if previous is not None else None

            def recovery_rank(
                candidate: StoreModelEntry,
                model_id: str = model_id,
                previous_identity: str | None = previous_identity,
                previous_path: str | None = previous_path,
            ) -> tuple[bool, bool, bool, float, str]:
                installed = candidate.installed_card
                assert installed is not None
                owner_alias = installed.owner_model_id or model_id
                current_card_id = (
                    current_registry_ids.get(owner_alias)
                    if current_registry_ids is not None
                    else None
                )
                matches_previous = (
                    installed.installed_identity == previous_identity
                    if previous_identity is not None
                    else candidate.store_path == previous_path
                )
                matches_current = (
                    current_card_id is not None
                    and (
                        installed.owner_card_id or installed.model_card.registry_card_id
                    )
                    == current_card_id
                )
                return (
                    not matches_current if current_registry_ids is not None else False,
                    not matches_previous,
                    installed.verification != "registry_verified",
                    -installed.captured_at.timestamp(),
                    candidate.store_path,
                )

            recovered = min(candidates, key=recovery_rank)
            if recovered != previous:
                registry[model_id] = recovered
                changed = True
        if not changed:
            return
        self._write_registry(registry)

    # ------------------------------------------------------------------
    # Store-side HuggingFace downloads
    # ------------------------------------------------------------------

    async def vision_entry_missing_projector(self, model_id: str) -> bool:
        """True when an in-store GGUF entry is a vision model missing its projector.

        Recovers stale entries registered before the projector was retained
        (#346): such an entry lists only the LM quant, so staging it produces an
        unloadable vision model. We detect that here so a re-download request is
        not short-circuited as "already complete": the re-download skips the
        already-present weights (size-matched) and fetches only the missing
        projector, then re-registers a complete entry. Returns ``False`` when the
        model is absent, already has a projector, is not a vision GGUF, or the
        repo listing cannot be fetched (offline): we only force the redownload on
        positive evidence of an incomplete vision entry.
        """
        entry = self._read_registry().get(model_id)
        if entry is None or has_gguf_projector(entry.files):
            return False
        if (
            entry.installed_card is not None
            and entry.installed_card.preservation is not None
            and entry.installed_card.artifact_role == "base"
            and entry.installed_card.model_card.vision is None
        ):
            # The receiver already admitted this card's self-contained text
            # workload. Its availability must not depend on a Hub repo probe.
            return False
        # Steady state: the registration guard records whether the upstream repo
        # ships a projector, so the answer is local: no HF probe on this hot
        # path (it backs the worker's store-availability check). A vision GGUF
        # missing its projector is stale; a text model (no projector upstream) is
        # complete.
        if entry.repo_has_projector is not None:
            return entry.repo_has_projector
        # Legacy entry (written before the flag existed): fall back to a one-time
        # (cached) HF probe, restricted to GGUF entries so an MLX/safetensors
        # model is never probed. After it re-registers, the flag above takes over.
        if not any(name.endswith(".gguf") for name in entry.files):
            return False
        from skulk.download.download_utils import fetch_file_list_with_cache
        from skulk.shared.models.model_cards import ModelId

        try:
            repo_files = await fetch_file_list_with_cache(
                ModelId(model_id), entry.source_revision or "main", recursive=True
            )
        except Exception as exc:
            logger.debug(
                f"ModelStore: could not check projector completeness for "
                f"{model_id} ({exc}); leaving the existing entry as-is"
            )
            return False
        return has_gguf_projector(f.path for f in repo_files)

    def entry_missing_files(self, model_id: str, required_files: list[str]) -> bool:
        """True when an in-store entry omits any of ``required_files``.

        Recovers a stale base-only store entry that predates a card declaring a
        same-repo companion (e.g. a served-engine draft GGUF bundled with the
        base): the entry lists only the base quant, so staging it omits the
        companion and the served runner's ``--model-draft`` resolution fails.
        Forcing a re-download fetches just the missing file (size-matched skips
        reuse present weights) and re-registers a complete entry. Returns
        ``False`` when the model is absent (the normal download path handles it)
        or no files are required.
        """
        if not required_files:
            return False
        entry = self._read_registry().get(model_id)
        if entry is None:
            return False
        registered = set(entry.files)
        return any(name not in registered for name in required_files)

    def entry_file_requires_recovery(
        self,
        model_id: str,
        required_file: str,
        expected_size: int,
    ) -> bool:
        """Return whether one pinned file is absent or fails its installed manifest.

        An absent model returns ``False`` because the normal download path owns
        that case. A registered file without a durable installed-card manifest
        is stale: its name alone cannot prove immutable artifact identity.
        """

        entry = self._read_registry().get(model_id)
        if entry is None:
            return False
        if required_file not in entry.files or entry.installed_card is None:
            return True
        model_path = _resolve_store_child_path(self._store_path, entry.store_path)
        return model_path is None or not verify_installed_file(
            model_path,
            entry.installed_card,
            required_file,
            expected_size=expected_size,
        )

    def _remove_invalid_registered_file_for_recovery(
        self,
        model_id: str,
        required_file: str,
        expected_size: int,
        target_dir: Path,
    ) -> None:
        """Remove one invalid canonical file so the resumable downloader replaces it."""

        entry = self.get_entry(model_id)
        if entry is None or not self.entry_file_requires_recovery(
            model_id, required_file, expected_size
        ):
            return
        registered_path = _resolve_store_child_path(self._store_path, entry.store_path)
        if registered_path is None or registered_path.resolve() != target_dir.resolve():
            return
        if unlink_relative_artifact_path_without_following(
            registered_path,
            required_file,
        ):
            logger.warning(
                f"ModelStore: removed invalid pinned file {required_file!r} from "
                f"{model_id} before immutable recovery download"
            )

    @staticmethod
    def _serves_request(
        existing: StoreDownloadStatus,
        model_card: ModelCard | None,
        owner_model_id: str | None,
        owner_card_id: str | None,
    ) -> bool:
        """Whether ``existing``'s transfer serves a request from this owner.

        A video companion is the same bytes for every card that pins its
        repository at its revision, so a transfer serves another such card when
        its file selection covers that card's; concurrent placements of two
        cards sharing preprocessors then share one transfer instead of the
        second being refused. Every other artifact belongs to one owner.
        """
        if existing.artifact_role == "music_component":
            repository = existing.source_repository or existing.model_id
            expected = model_card.native_music_files_for_source(repository, existing.source_revision) if model_card is not None else ()
            return bool(expected) and existing.model_card is not None and expected == existing.model_card.native_music_files_for_source(repository, existing.source_revision)
        if existing.artifact_role == "video_companion":
            repository = existing.source_repository or existing.model_id
            requested = video_companion_selection(
                model_card, repository, existing.source_revision
            )
            return bool(requested) and requested <= video_companion_selection(
                existing.model_card, repository, existing.source_revision
            )
        return (
            ModelStore._same_requested_card(existing.model_card, model_card)
            and existing.owner_model_id == owner_model_id
            and existing.owner_card_id == owner_card_id
        )

    @staticmethod
    def _same_requested_card(
        existing: ModelCard | None,
        requested: ModelCard | None,
    ) -> bool:
        """Return whether concurrent requests carry the same full card truth."""

        if existing is None or requested is None:
            return existing is requested
        if (
            existing.registry_card_id is not None
            or requested.registry_card_id is not None
        ):
            return existing.registry_card_id == requested.registry_card_id
        return existing == requested

    def _refuse_a_card_the_store_has_moved_past(
        self,
        model_id: str,
        requested: ModelCard | None,
        artifact_role: InstalledArtifactRole,
        current_card_id: str | None,
    ) -> None:
        """Refuse a base request that would move the store off the current card.

        A request for bytes the store already holds makes the store adopt the
        card the request names, and a request for other bytes replaces the
        generation. Every node reads the store's card up to a minute late, so
        just after an update a launch can still name the card the store held
        before. Serving it would undo the update without anyone asking for
        that. The requester succeeds after it has read the store again.

        Called with the admission lock held: the entry read here is the one
        the rest of the request acts on.

        Args:
            model_id: Alias the request names.
            requested: Verified card of the request, when it carries one.
            artifact_role: Role of the requested artifact; only a base request
                names a generation of the alias itself.
            current_card_id: The registry's current signed card for the alias.

        Raises:
            ValueError: If the store holds the current signed card for the
                alias and the request names another signed card.
        """
        if self._store_has_moved_past(
            model_id, requested, artifact_role, current_card_id
        ):
            raise ValueError(
                "the model store already holds the current signed card for "
                f"{model_id}; refresh model truth and retry"
            )

    def _store_has_moved_past(
        self,
        model_id: str,
        requested: ModelCard | None,
        artifact_role: InstalledArtifactRole,
        current_card_id: str | None,
    ) -> bool:
        """Whether the store holds the current signed card and ``requested`` is another."""
        if (
            artifact_role != "base"
            or current_card_id is None
            or requested is None
            or requested.registry_card_id is None
            or requested.registry_card_id == current_card_id
        ):
            return False
        entry = self.get_entry(model_id)
        held = entry.installed_card if entry is not None else None
        return (
            held is not None
            and held.artifact_role == "base"
            and held.model_card.registry_card_id == current_card_id
        )

    def _ensure_installed_card(
        self,
        model_id: str,
        model_card: ModelCard,
        artifact_role: InstalledArtifactRole,
        owner_model_id: str | None,
        owner_card_id: str | None,
        artifact_file: str | None,
    ) -> None:
        """Materialize or refresh a sidecar without transferring model bytes."""

        entry = self.get_entry(model_id)
        if entry is None:
            raise ValueError(f"cannot attach a card to missing store model {model_id}")
        model_path = _resolve_store_child_path(self._store_path, entry.store_path)
        if model_path is None or not model_path.is_dir():
            raise ValueError(
                f"cannot attach a card to unavailable store model {model_id}"
            )
        if artifact_role == "music_component" and entry.installed_card is not None and (
            companion_owner_matches(entry.installed_card, model_card)
            and verify_installed_card(model_path, entry.installed_card, verify_hashes=True)
        ):
            # Sharing authenticated data never rewrites another owner's card
            # or grants that owner's execution policy to the requesting model.
            if read_installed_card(model_path) != entry.installed_card:
                write_installed_card(model_path, entry.installed_card)
            return
        record = build_installed_card_record(
            model_path,
            model_card,
            artifact_role=artifact_role,
            artifact_model_id=model_id,
            owner_model_id=owner_model_id,
            owner_card_id=owner_card_id,
            artifact_repository=entry.source_repository or entry.model_id,
            artifact_revision=entry.source_revision,
            artifact_file=artifact_file,
            file_manifest=(
                entry.installed_card.files
                if entry.installed_card is not None
                and entry.installed_card.artifact_repository
                == (entry.source_repository or entry.model_id)
                and entry.installed_card.artifact_revision == entry.source_revision
                and entry.installed_card.artifact_file == artifact_file
                and verify_installed_card(model_path, entry.installed_card)
                else None
            ),
            previous_record=entry.installed_card,
        )
        refreshed = entry.model_copy(update={"installed_card": record})
        write_installed_card(model_path, record)
        self._write_registry_entry(refreshed)

    async def request_download(
        self,
        model_id: str,
        pinned_gguf: str | None = None,
        extra_pinned_gguf: list[str] | None = None,
        source_revision: str | None = None,
        source_repository: str | None = None,
        model_card: ModelCard | None = None,
        artifact_role: InstalledArtifactRole = "base",
        owner_model_id: str | None = None,
        owner_card_id: str | None = None,
        current_card_id: str | None = None,
    ) -> StoreDownloadStatus:
        """Request that the store download a model from HuggingFace.

        Deduplicates: if the model is already downloading, returns the
        existing status.  If already in the store, returns "complete", unless it
        is a vision GGUF whose stored entry is missing its ``mmproj`` projector
        (a stale pre-#346 entry) or its entry omits a requested same-repo
        companion GGUF, in which case it re-downloads to recover the missing
        files instead of staging an incomplete model.

        ``pinned_gguf`` is the requester's card-pinned GGUF file, forwarded so a
        GGUF repo fetches that quant's shard group rather than the default (#344).
        ``extra_pinned_gguf`` names same-repo companion GGUFs (a served-engine
        draft bundled with the base) to co-fetch with the base quant.
        ``source_revision`` pins repository metadata and bytes to a full
        immutable Hugging Face commit. A different registered revision is
        replaced only after the requested revision has downloaded and
        registered successfully.
        ``source_repository`` names the upstream byte source when ``model_id``
        is a distinct store and runtime alias.
        ``model_card`` is the independently verified complete card retained
        beside the finished artifact.
        Companion downloads retain that owning card together with their role
        and owning identities instead of synthesizing a bare model card.
        ``current_card_id`` is the registry's current signed card for the
        alias, as the caller knows it. A base request naming another signed
        card is refused with ``ValueError`` while the store holds that current
        card: see :meth:`_refuse_a_card_the_store_has_moved_past`.
        """
        requested_repository = source_repository or model_id
        native_sources = model_card.native_music_artifact_sources() if model_card is not None else ()
        if model_card is not None and native_sources:
            expected_role = "base" if requested_repository == str(model_card.artifact_repository) else "music_component"
            if artifact_role != expected_role or not model_card.native_music_files_for_source(requested_repository, source_revision):
                raise ValueError("native music request disagrees with its complete pinned source selection")
            expected_alias = str(model_card.model_id) if artifact_role == "base" else next(
                str(source.model_id()) for source in model_card.native_music_artifact_sources()
                if (source.repository, source.revision) == (requested_repository, source_revision)
            )
            if model_id not in {expected_alias, requested_repository} or (artifact_role == "base" and model_id != expected_alias):
                raise ValueError("native music request disagrees with its exact source alias")
        pinned_projector = (
            model_card.vision.projector_file
            if model_card is not None and model_card.vision is not None
            else None
        )
        pinned_projector_size = (
            model_card.vision.projector_size
            if model_card is not None and model_card.vision is not None
            else None
        )
        requested_companions = tuple(sorted(extra_pinned_gguf or []))
        # Checked outside the lock: it may do a (cached) repo file-list fetch, and
        # holding the download lock across network I/O would serialize unrelated
        # requests.
        missing_projector = (
            self.entry_file_requires_recovery(
                model_id,
                pinned_projector,
                pinned_projector_size,
            )
            if pinned_projector is not None and pinned_projector_size is not None
            else await self.vision_entry_missing_projector(model_id)
        )
        missing_pinned_gguf = self.entry_missing_files(
            model_id,
            [pinned_gguf] if pinned_gguf is not None else [],
        )
        missing_companion = self.entry_missing_files(model_id, extra_pinned_gguf or [])
        image_files = (
            model_card.image.files_for_source(requested_repository, source_revision)
            if model_card is not None and model_card.image is not None
            else ()
        )
        missing_companion = missing_companion or any(
            self.entry_file_requires_recovery(model_id, item.path, item.size_bytes)
            for item in image_files
        )
        if model_card is not None:
            missing_companion = missing_companion or any(
                self.entry_file_requires_recovery(model_id, item.path, item.size_bytes)
                for item in model_card.native_music_files_for_source(requested_repository, source_revision)
            )
        def verify_native_cache() -> bool:
            if self._store_has_moved_past(
                model_id, model_card, artifact_role, current_card_id
            ):
                # Refused below, under the admission lock; adopt nothing here.
                return False
            complete = self.entry_matches_artifact(
                model_id, source_revision, requested_repository, model_card,
                artifact_role, verify_hashes=True,
            )
            if complete and model_card is not None:
                if artifact_role == "base":
                    for source in native_sources:
                        if source.repository == str(model_card.artifact_repository):
                            continue
                        for alias in (str(source.model_id()), source.repository):
                            if self.entry_matches_artifact(
                                alias, source.revision, source.repository,
                                model_card, "music_component",
                            ):
                                # The complete hash check above covered this
                                # source too. Restore its original retained
                                # owner record before serving cached success.
                                self._ensure_installed_card(
                                    alias, model_card, "music_component",
                                    str(model_card.model_id), model_card.registry_card_id,
                                    None,
                                )
                                break
                self._ensure_installed_card(
                    model_id, model_card, artifact_role, owner_model_id,
                    owner_card_id, pinned_gguf,
                )
            return complete

        async with self._download_admission(
            model_id, verify_native_cache if native_sources else None
        ) as native_cache_verified:
            # Under the admission lock, so an update that committed while this
            # request waited is seen before anything is adopted or replaced.
            self._refuse_a_card_the_store_has_moved_past(
                model_id, model_card, artifact_role, current_card_id
            )
            existing = self._active_downloads.get(model_id)
            if existing is not None:
                existing_repository = existing.source_repository or model_id
                if existing.status in ("pending", "downloading") and (
                    existing.source_revision != source_revision
                    or existing_repository != requested_repository
                    or existing.pinned_gguf != pinned_gguf
                    or existing.extra_pinned_gguf != requested_companions
                    or existing.artifact_role != artifact_role
                    or not self._serves_request(
                        existing, model_card, owner_model_id, owner_card_id
                    )
                ):
                    raise ValueError(
                        f"{model_id} is already downloading a different artifact "
                        f"selection from {existing_repository}@"
                        f"{existing.source_revision or 'main'}"
                    )
                # A failed entry retries. A cached-complete entry is stale when:
                #  - it is missing a newly-requested companion (or projector) --
                #    a prior base-only download in this process left a "complete"
                #    status, so returning it would skip the recovery re-download
                #    below (the registry-based missing checks would never run); or
                #  - the model is no longer actually in the store -- a store-delete
                #    (``delete_model``) or out-of-band file removal drops the
                #    registry entry and on-disk files but cannot reach this
                #    in-memory status, so trusting it would short-circuit the
                #    re-download and the model would never come back (staging then
                #    fails "not found in store"). ``is_in_store`` re-checks the
                #    registry + on-disk dir, so a cached "complete" that no longer
                #    reflects reality is dropped and re-fetched.
                # Drop a stale entry and fall through. An in-progress
                # (downloading/pending) entry is returned as-is to dedup
                # concurrent requests.
                stale_complete = existing.status == "complete" and (
                    missing_projector
                    or not native_cache_verified
                    or missing_pinned_gguf
                    or missing_companion
                    or existing.source_revision != source_revision
                    or existing_repository != requested_repository
                    or existing.artifact_role != artifact_role
                    or not self._serves_request(
                        existing, model_card, owner_model_id, owner_card_id
                    )
                    # Artifact-level, not alias-level. is_in_store() only asks
                    # whether *some* registered generation of this alias sits on
                    # disk, so a surviving generation (typically a legacy
                    # revision-None install) kept a cached pinned-revision
                    # "complete" alive after the directory that status actually
                    # referred to was cancelled, evicted, or replaced. Placement
                    # then trusted the cached status and launched a runner
                    # against a path with missing weight shards (#916).
                    or not self.entry_matches_artifact(
                        model_id,
                        existing.source_revision,
                        existing.source_repository,
                        existing.model_card,
                        existing.artifact_role,
                    )
                )
                if existing.status in ("failed", "cancelled") or stale_complete:
                    del self._active_downloads[model_id]
                else:
                    return existing
            artifact_mismatch = self.is_in_store(
                model_id
            ) and not self.entry_matches_artifact(
                model_id,
                source_revision,
                source_repository,
                model_card,
                artifact_role,
            )
            if (
                self.is_in_store(model_id)
                and not missing_projector
                and not missing_pinned_gguf
                and not missing_companion
                and not artifact_mismatch
                and native_cache_verified
            ):
                if model_card is not None and not native_sources:
                    await asyncio.to_thread(
                        self._ensure_installed_card, model_id, model_card,
                        artifact_role, owner_model_id, owner_card_id, pinned_gguf,
                    )
                return StoreDownloadStatus(
                    model_id=model_id, source_revision=source_revision,
                    source_repository=requested_repository, status="complete",
                    progress=1.0, model_card=model_card, artifact_role=artifact_role,
                    owner_model_id=owner_model_id, owner_card_id=owner_card_id,
                )
            if missing_projector:
                logger.warning(
                    f"ModelStore: {model_id} is in the store but its entry is "
                    "missing the mmproj projector for a vision GGUF; "
                    "re-downloading to recover it (existing weights are reused)."
                )
            if missing_pinned_gguf:
                logger.warning(
                    f"ModelStore: {model_id} is in the store but its entry is "
                    f"missing requested GGUF {pinned_gguf!r}; re-downloading to "
                    "recover it (existing weights are reused)."
                )
            if missing_companion:
                logger.warning(
                    f"ModelStore: {model_id} is in the store but its entry is "
                    f"missing a requested companion GGUF ({extra_pinned_gguf}); "
                    "re-downloading to recover it (existing weights are reused)."
                )
            if artifact_mismatch:
                current = self.get_entry(model_id)
                current_repository = (
                    current.source_repository or current.model_id
                    if current is not None
                    else "unknown"
                )
                current_revision = (
                    current.source_revision or "main"
                    if current is not None
                    else "unknown"
                )
                logger.warning(
                    f"ModelStore: {model_id} requests "
                    f"{requested_repository}@{source_revision or 'main'}, but the "
                    f"canonical entry identifies {current_repository}@"
                    f"{current_revision}; downloading a qualified replacement."
                )
            status = StoreDownloadStatus(
                model_id=model_id,
                source_revision=source_revision,
                source_repository=requested_repository,
                pinned_gguf=pinned_gguf,
                extra_pinned_gguf=requested_companions,
                model_card=model_card,
                artifact_role=artifact_role,
                owner_model_id=owner_model_id,
                owner_card_id=owner_card_id,
                status="pending",
            )
            self._active_downloads[model_id] = status
            task = asyncio.create_task(
                self._do_download(
                    model_id,
                    pinned_gguf,
                    extra_pinned_gguf,
                    source_revision,
                    source_repository,
                    model_card,
                    artifact_role,
                    owner_model_id,
                    owner_card_id,
                )
            )
            self._download_tasks.add(task)
            self._download_tasks_by_model[model_id] = task
            task.add_done_callback(self._download_tasks.discard)
        return status

    async def cancel_download(self, model_id: str) -> StoreDownloadStatus | None:
        """Cancel one pending or active canonical-store download.

        Partial files remain available for the resumable downloader. Repeating
        cancellation for an already-cancelled request is idempotent. ``None``
        means the model has no cancellable store transfer.

        Args:
            model_id: HuggingFace-style model identifier.

        Returns:
            The cancelled status, or ``None`` when no transfer can be cancelled.
        """

        async with self._download_lock:
            status = self._active_downloads.get(model_id)
            if status is not None and status.status == "cancelled":
                return status
            if status is None or status.status not in ("pending", "downloading"):
                return None
            task = self._download_tasks_by_model.get(model_id)
            if task is None:
                return None
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        async with self._download_lock:
            # A task cancelled before its coroutine starts never reaches the
            # downloader's cancellation handler/finally block. Settle only this
            # exact admission; a newer retry must retain its own status/owner.
            if (
                task.cancelled()
                and self._download_tasks_by_model.get(model_id) is task
                and self._active_downloads.get(model_id) is status
                and status.status in {"pending", "downloading"}
            ):
                status.status = "cancelled"
                status.error = None
                del self._download_tasks_by_model[model_id]
        final_status = self.get_download_status(model_id)
        return (
            final_status
            if final_status is not None and final_status.status == "cancelled"
            else None
        )

    def get_download_status(self, model_id: str) -> StoreDownloadStatus | None:
        """Return the download status for *model_id*, or None."""
        if model_id in self._active_downloads:
            return self._active_downloads[model_id]
        entry = self.get_entry(model_id)
        if entry is not None:
            return StoreDownloadStatus(
                model_id=model_id,
                source_revision=entry.source_revision,
                source_repository=entry.source_repository or entry.model_id,
                status="complete",
                progress=1.0,
            )
        return None

    def list_active_downloads(self) -> list[StoreDownloadStatus]:
        """Return downloads an operator still needs to see.

        Includes pending and in-flight transfers plus terminal ``failed``
        entries, whose ``error`` field carries the actionable explanation
        (for example how to authenticate for a gated Hugging Face
        repository). Failed entries previously vanished from this listing,
        which left the dashboard with no reason to show; they now stay
        visible until a retry replaces them or the process restarts.
        ``cancelled`` entries remain excluded because the operator chose
        that outcome.
        """
        return [
            s
            for s in self._active_downloads.values()
            if s.status in ("pending", "downloading", "failed")
        ]

    async def import_peer_artifact(
        self,
        record: InstalledCardRecord,
        *,
        source_base_url: str,
        capability_token: str,
        target_node_id: str,
    ) -> StoreModelEntry:
        """Pull, verify and atomically publish one peer-cached artifact.

        The transfer resumes per file through HTTP ranges and shares the same
        publication lock as normal Hugging Face downloads.  Existing source
        caches are read-only from this operation and are never evicted.
        """

        import ipaddress
        import socket
        from urllib.parse import quote, urlsplit

        import yarl
        from aiohttp.abc import AbstractResolver, ResolveResult

        def _normalize_pinned_peer_host(value: str) -> str:
            stripped = value.strip().rstrip(".")
            if not stripped:
                return ""
            try:
                encoded = yarl.URL.build(scheme="http", host=stripped).raw_host
                if encoded is not None:
                    return encoded.rstrip(".").lower()
            except ValueError:
                pass
            return stripped.lower()

        def _is_trusted_peer_ip(
            addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
        ) -> bool:
            if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
                addr = addr.ipv4_mapped
            if addr.is_multicast or addr.is_unspecified:
                return False
            return (
                addr.is_loopback
                or addr.is_private
                or addr.is_link_local
                or (
                    isinstance(addr, ipaddress.IPv4Address)
                    and addr in ipaddress.ip_network("100.64.0.0/10")
                )
            )

        parsed = urlsplit(source_base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
            raise ValueError("source_base_url must be an HTTP(S) node API")
        host = _normalize_pinned_peer_host(parsed.hostname)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        pinned_endpoints: list[tuple[int, int, str, int]] = []
        literal_addr: ipaddress.IPv4Address | ipaddress.IPv6Address | None
        try:
            literal_addr = ipaddress.ip_address(host.split("%", 1)[0])
        except ValueError:
            literal_addr = None

        if literal_addr is not None:
            if not _is_trusted_peer_ip(literal_addr):
                raise ValueError(
                    "source_base_url must target a loopback or trusted-fabric peer"
                )
            family = (
                socket.AF_INET6
                if isinstance(literal_addr, ipaddress.IPv6Address)
                else socket.AF_INET
            )
            pinned_endpoints.append((int(family), 0, str(literal_addr), port))
        else:
            try:
                address_infos = await asyncio.to_thread(
                    socket.getaddrinfo,
                    host,
                    port,
                    socket.AF_UNSPEC,
                    socket.SOCK_STREAM,
                )
            except socket.gaierror as exc:
                raise ValueError(
                    "source_base_url must target a loopback or trusted-fabric peer"
                ) from exc
            for family, _, proto, _, sockaddr in address_infos:
                raw_address = sockaddr[0]
                if family not in {socket.AF_INET, socket.AF_INET6} or not isinstance(
                    raw_address, str
                ):
                    continue
                resolved = ipaddress.ip_address(raw_address.split("%", 1)[0])
                if not _is_trusted_peer_ip(resolved):
                    raise ValueError(
                        "source_base_url must target a loopback or trusted-fabric peer"
                    )
                resolved_port = (
                    sockaddr[1]
                    if len(sockaddr) > 1 and isinstance(sockaddr[1], int)
                    else port
                )
                pinned_endpoints.append(
                    (int(family), int(proto), raw_address, resolved_port)
                )
        if not pinned_endpoints:
            raise ValueError(
                "source_base_url must target a loopback or trusted-fabric peer"
            )

        expected_host = host

        class _PinnedPeerResolver(AbstractResolver):
            async def resolve(
                self,
                host: str,
                port: int = 0,
                family: socket.AddressFamily = socket.AF_INET,
            ) -> list[ResolveResult]:
                if _normalize_pinned_peer_host(host) != expected_host:
                    raise OSError(f"Unexpected peer export host: {host}")
                results: list[ResolveResult] = []
                for ep_family, proto, ip_str, ep_port in pinned_endpoints:
                    if family not in (0, socket.AF_UNSPEC) and ep_family != family:
                        continue
                    results.append(
                        ResolveResult(
                            hostname=host,
                            host=ip_str,
                            port=port or ep_port,
                            family=ep_family,
                            proto=proto,
                            flags=socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
                        )
                    )
                if not results:
                    raise OSError(
                        f"No validated peer address matched family {family}"
                    )
                return results

            async def close(self) -> None:
                return None
        native_source = bool(record.model_card.native_music_artifact_sources())
        async with self._download_transfer_lock:
            tombstones = read_reconciliation_tombstones(self._store_path)
            if automatic_import_refused(record, tombstones):
                raise ValueError(
                    f"peer import is suppressed by an operator-deletion tombstone "
                    f"for {record.owner_model_id or record.artifact_model_id}"
                )
            existing = self.get_entry(record.artifact_model_id)
            if (
                existing is not None
                and existing.installed_card is not None
                and existing.installed_card.verification == "registry_verified"
                and record.verification != "registry_verified"
            ):
                raise ValueError(
                    "peer import cannot overwrite a registry-verified canonical "
                    f"model with verification={record.verification!r}"
                )
            existing_path = (
                _resolve_store_child_path(self._store_path, existing.store_path)
                if existing is not None
                else None
            )
            # Older indexed replicas can predate original Git-pin checks;
            # reuse must verify the received trusted selection too.
            if (
                existing is not None
                and existing.installed_card is not None
                and existing.installed_card.installed_identity
                == record.installed_identity
                and existing.installed_card.manifest_sha256 == record.manifest_sha256
                and existing_path is not None
                and await asyncio.to_thread(
                    verify_installed_card, existing_path, record,
                    verify_hashes=native_source,
                )
            ):
                return existing
            import_root = self._store_path / ".imports"
            await aios.makedirs(str(import_root), exist_ok=True)
            temporary = import_root / f"{record.installed_identity}.partial"
            await aios.makedirs(str(temporary), exist_ok=True)
            verified_destinations: set[Path] = set()
            for entry in record.files:
                destination = temporary / entry.path
                if not (
                    destination.is_file()
                    and destination.stat().st_size == entry.size_bytes
                ):
                    continue
                digest = await asyncio.to_thread(_sha256_path, destination)
                if digest == entry.sha256:
                    verified_destinations.add(destination)
                    continue
                await aios.remove(str(destination))
            remaining = 0
            for entry in record.files:
                destination = temporary / entry.path
                if destination in verified_destinations:
                    continue
                partial = destination.with_name(f"{destination.name}.partial")
                partial_bytes = partial.stat().st_size if partial.is_file() else 0
                if partial_bytes > entry.size_bytes:
                    partial.unlink()
                    partial_bytes = 0
                elif partial_bytes == entry.size_bytes:
                    digest = await asyncio.to_thread(_sha256_path, partial)
                    if digest == entry.sha256:
                        await aios.makedirs(str(destination.parent), exist_ok=True)
                        partial.replace(destination)
                        verified_destinations.add(destination)
                        continue
                    partial.unlink()
                    partial_bytes = 0
                remaining += entry.size_bytes - partial_bytes
            if remaining > 0:
                free_bytes = await asyncio.to_thread(
                    lambda: shutil.disk_usage(temporary).free
                )
                required = remaining + MINIMUM_STAGING_FREE_DISK_BYTES
                if free_bytes < required:
                    raise ModelStoreCapacityError(
                        "Insufficient canonical model-store capacity for peer import"
                    )
            headers = {"X-Skulk-Store-Node": target_node_id}
            timeout = aiohttp.ClientTimeout(total=None, connect=10, sock_read=120)
            connector = aiohttp.TCPConnector(
                resolver=_PinnedPeerResolver(),
                use_dns_cache=False,
            )
            async with aiohttp.ClientSession(
                timeout=timeout,
                connector=connector,
                trust_env=False,
            ) as session:
                for manifest_entry in record.files:
                    destination = temporary / manifest_entry.path
                    await aios.makedirs(str(destination.parent), exist_ok=True)
                    partial = destination.with_name(f"{destination.name}.partial")
                    offset = partial.stat().st_size if partial.is_file() else 0
                    if destination in verified_destinations:
                        continue
                    if offset > manifest_entry.size_bytes:
                        partial.unlink()
                        offset = 0
                    elif offset == manifest_entry.size_bytes:
                        digest = await asyncio.to_thread(_sha256_path, partial)
                        if digest == manifest_entry.sha256:
                            partial.replace(destination)
                            continue
                        partial.unlink()
                        offset = 0
                    request_headers = dict(headers)
                    if offset:
                        request_headers["Range"] = f"bytes={offset}-"
                    relative = quote(manifest_entry.path, safe="/")
                    url = (
                        f"{source_base_url.rstrip('/')}/store/internal/exports/"
                        f"{capability_token}/{relative}"
                    )
                    async with session.get(
                        url, headers=request_headers, allow_redirects=False
                    ) as response:
                        if response.status not in ({206} if offset else {200, 206}):
                            raise RuntimeError(
                                f"peer export returned HTTP {response.status}"
                            )
                        mode = "ab" if offset else "wb"
                        with partial.open(mode) as output:
                            async for chunk in response.content.iter_chunked(
                                8 * 1024 * 1024
                            ):
                                output.write(chunk)
                    if partial.stat().st_size != manifest_entry.size_bytes:
                        raise RuntimeError(
                            f"peer export size mismatch for {manifest_entry.path}"
                        )
                    partial.replace(destination)
            imported_files = await asyncio.to_thread(build_file_manifest, temporary)
            if manifest_sha256(imported_files) != record.manifest_sha256:
                raise RuntimeError("peer export manifest digest mismatch")
            # The peer controls its transfer manifest. Native Git-pinned
            # metadata must also match the original owning card before any
            # canonical generation is replaced or marked registry-verified.
            if native_source and not await asyncio.to_thread(
                verify_installed_card, temporary, record, verify_hashes=True,
            ):
                raise ValueError("native music peer artifact differs from its complete pinned source")
            final_name = (
                record.artifact_model_id.replace("/", "--")
                + "--installed-"
                + record.installed_identity[-16:]
            )
            final_path = _resolve_store_child_path(self._store_path, final_name)
            if final_path is None:
                raise ValueError(
                    f"Model path must be contained by the store: {final_name}"
                )
            if final_path.exists():
                await asyncio.to_thread(shutil.rmtree, final_path)
            temporary.replace(final_path)
            write_installed_card(final_path, record)
            files = [entry.path for entry in record.files]
            self.register_model(
                record.artifact_model_id,
                final_path,
                files,
                sum(entry.size_bytes for entry in record.files),
                source_revision=record.artifact_revision,
                source_repository=record.artifact_repository,
                installed_card=record,
            )
            if existing is not None and existing.store_path != final_name:
                previous = _resolve_store_child_path(
                    self._store_path, existing.store_path
                )
                if previous is not None:
                    await asyncio.to_thread(shutil.rmtree, previous, True)
            imported = self.get_entry(record.artifact_model_id)
            if imported is None:
                raise RuntimeError("peer import committed without a registry entry")
            return imported

    async def _ensure_native_music_companions(self, card: ModelCard) -> None:
        """Await every required native source before completing its base download.

        This runs before taking the transfer lock. Child downloads use ordinary
        store admission and may be shared by another request; cancelling the
        parent leaves their verified cache usable but never completes the base.
        """
        for source in card.native_music_artifact_sources():
            if source.repository == str(card.artifact_repository):
                continue
            alias = str(source.model_id())
            status = await self.request_download(
                alias, source_revision=source.revision,
                source_repository=source.repository, model_card=card,
                artifact_role="music_component", owner_model_id=str(card.model_id),
                owner_card_id=card.registry_card_id,
            )
            task = self._download_tasks_by_model.get(alias)
            if task is not None:
                await asyncio.shield(task)
            if status.status != "complete" or not self.entry_matches_artifact(
                alias, source.revision, source.repository, card, "music_component"
            ):
                raise RuntimeError(f"Required native music source {source.repository} did not complete: {status.error or status.status}")

    async def _reuse_verified_bundle_files(
        self,
        target_directory: Path,
        model_card: ModelCard,
        *, bundle: ArtifactBundleConfig | None = None,
        repository: str | None = None, revision: str | None = None,
    ) -> frozenset[str]:
        """Hardlink original-pinned members from registered immutable artifacts.

        The caller holds the canonical transfer lock through reuse, capacity
        admission and registration. Hashing only reads in a thread; linking
        happens after the await so cancellation cannot leave a background writer
        running after that lock is released.
        """
        bundle = bundle or model_card.artifact_bundle
        revision = revision or model_card.source_revision
        native = bool(model_card.native_music_artifact_sources())
        if bundle is None or revision is None or (model_card.registry_card_id is None and not native):
            return frozenset()
        repository = repository or str(model_card.artifact_repository)
        target_root = target_directory.resolve()
        store_root = self._store_path.resolve()
        if target_root == store_root or not target_root.is_relative_to(store_root):
            raise ValueError("bundle reuse destination must remain within the store")
        entries = tuple(
            entry
            for entry in self._read_registry().values()
            if entry.source_revision == revision
            and (entry.source_repository or entry.model_id) == repository
        )
        reused: set[str] = set()
        for member in bundle.files:
            if member.object_id is None or not member.object_id.startswith(("sha256:", "git-sha1:") if native else ("sha256:",)):
                continue
            destination = target_root / member.path
            if destination.exists() or destination.is_symlink():
                continue
            for entry in entries:
                if member.path not in entry.files:
                    continue
                source_root = _resolve_store_child_path(
                    self._store_path, entry.store_path
                )
                if source_root is None or source_root == target_root:
                    continue
                source = (source_root / member.path).resolve()
                if not source.is_relative_to(source_root) or not source.is_file():
                    continue
                try:
                    if source.stat().st_size != member.size_bytes:
                        continue
                    if member.object_id.startswith("sha256:"):
                        observed = "sha256:" + await asyncio.to_thread(_sha256_path, source)
                    else:
                        observed = await asyncio.to_thread(_git_object_id, source, member.size_bytes)
                except OSError as error:
                    logger.debug(
                        f"ModelStore: cannot verify reusable {member.path}: {error}"
                    )
                    continue
                if observed != member.object_id:
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.parent.resolve().is_relative_to(target_root):
                    raise ValueError("bundle reuse member escapes its destination")
                try:
                    # Immutable generations can share data blocks. Never copy
                    # on link failure: ordinary admission must budget the bytes.
                    os.link(source, destination, follow_symlinks=False)
                except OSError as error:
                    if error.errno not in {
                        errno.EXDEV,
                        errno.EPERM,
                        errno.EOPNOTSUPP,
                        errno.EMLINK,
                        errno.ENOENT,
                        errno.EEXIST,
                    }:
                        raise
                    logger.debug(f"ModelStore: cannot hardlink {member.path}: {error}")
                    continue
                reused.add(member.path)
                break
        return frozenset(reused)

    async def _do_download(
        self,
        model_id: str,
        pinned_gguf: str | None = None,
        extra_pinned_gguf: list[str] | None = None,
        source_revision: str | None = None,
        source_repository: str | None = None,
        model_card: ModelCard | None = None,
        artifact_role: InstalledArtifactRole = "base",
        owner_model_id: str | None = None,
        owner_card_id: str | None = None,
    ) -> None:
        """Download a model from HuggingFace into the store and register it.

        ``pinned_gguf`` (the requester's ``ModelCard.gguf_file``) selects which
        GGUF quant's shard group to fetch, honoring a custom pin (#344).
        ``extra_pinned_gguf`` names same-repo companion GGUFs (a served-engine
        draft bundled with the base) co-fetched in the same store download.
        ``source_repository`` is the upstream repository when ``model_id`` is
        a distinct immutable-artifact alias used for store identity.
        """
        from skulk.download.download_utils import (
            download_file_with_retry,
            fetch_file_list_with_cache,
            write_source_revision_marker,
        )
        from skulk.shared.models.model_cards import ModelId

        status = self._active_downloads[model_id]
        revision = source_revision or "main"
        artifact_repository = source_repository or model_id
        sanitized = model_id.replace("/", "--")
        if source_revision is not None:
            sanitized = f"{sanitized}--revision-{source_revision}"
        if source_repository is not None:
            repository_digest = hashlib.sha256(source_repository.encode()).hexdigest()[
                :12
            ]
            sanitized = f"{sanitized}--source-{repository_digest}"
        bundle = transfer_bundle(model_card, artifact_role, artifact_repository, source_revision)
        if bundle is not None:
            sanitized = (
                f"{sanitized}--bundle-{bundle.bundle_id.removeprefix('bundle_')[:16]}"
            )
        base_norm = os.path.normpath(os.fspath(self._store_path))
        target_norm = os.path.normpath(os.path.join(base_norm, sanitized))
        if target_norm == base_norm or not target_norm.startswith(base_norm + os.sep):
            raise ValueError(f"Model path must be contained by the store: {sanitized}")
        target_dir = Path(target_norm)
        previous_entry = self.get_entry(model_id)
        transfer_lock_acquired = False
        logger.info(
            f"ModelStore: downloading {model_id} from HuggingFace repository "
            f"{artifact_repository} to {target_dir}"
        )

        try:
            if artifact_role == "base" and model_card is not None:
                await self._ensure_native_music_companions(model_card)
            if source_revision is None and (
                (target_dir / _SOURCE_REVISION_MARKER).exists()
                or (target_dir / _SOURCE_REVISION_STAGING_MARKER).exists()
            ):
                # Older shared-root staging placed pinned bytes in mutable-main's
                # normalized directory. Never let size-based resume reuse those
                # bytes after an operator removes the pin.
                logger.warning(
                    f"ModelStore: clearing revision-qualified staging residue "
                    f"before downloading mutable main for {model_id}"
                )
                await asyncio.to_thread(shutil.rmtree, target_dir)
            await aios.makedirs(str(target_dir), exist_ok=True)

            repo_file_list = await fetch_file_list_with_cache(
                ModelId(artifact_repository), revision, recursive=True
            )
            # A vision GGUF (LLaVA/Qwen-VL/Gemma-VLM style) ships its multimodal
            # projector as a separate ``*mmproj*.gguf`` alongside the LM weights;
            # the llama.cpp runner cannot load the model without it. Detect that
            # from the full repo listing so we can verify the projector actually
            # lands before registering (see the post-download guard below): a
            # store entry that omits the projector stages an unloadable vision
            # model, which surfaces only as a runner crash at load time (#346).
            repo_ships_projector = (
                model_card is None or model_card.image is None
            ) and has_gguf_projector(f.path for f in repo_file_list)
            # For a GGUF repo, fetch only the preferred quant's shard group plus
            # config.json (dropping other quants, original/*, metal/*, etc.),
            # mirroring the direct-HF selective download (#339). The projector
            # glob is retained by ``gguf_allow_patterns``, so a vision GGUF keeps
            # its ``*mmproj*.gguf``.
            selected_files = (
                select_store_native_music_files(repo_file_list, model_card, artifact_repository, revision)
                if model_card is not None and model_card.native_music_artifact_sources()
                else
                select_store_image_files(
                    repo_file_list, model_card, artifact_repository, revision
                )
                if model_card is not None and model_card.image is not None
                else select_store_artifact_bundle_files(repo_file_list, model_card)
                if model_card is not None and bundle is not None
                else select_store_video_companion_files(
                    repo_file_list, model_card, artifact_repository, revision
                )
                if model_card is not None and artifact_role == "video_companion"
                else select_store_gguf_download_files(
                    repo_file_list,
                    pinned_gguf,
                    extra_pinned_gguf,
                    (
                        model_card.vision.projector_file
                        if model_card is not None and model_card.vision is not None
                        else None
                    ),
                )
            )
            if len(selected_files) != len(repo_file_list):
                logger.info(
                    f"ModelStore: {model_id} is a GGUF repo; downloading "
                    f"{len(selected_files)}/{len(repo_file_list)} files (selected "
                    "quant's shard group + config.json only)"
                )
            file_list = selected_files
            total_bytes = sum(f.size or 0 for f in file_list)
            # Store downloads share one canonical filesystem. Serialize exact
            # admission with transfer so concurrent requests cannot each spend
            # the same free bytes. The store is authoritative and therefore
            # never evicted automatically; an unsafe transfer fails closed.
            await self._download_transfer_lock.acquire()
            transfer_lock_acquired = True
            expected_projector = (
                model_card.vision.projector_file
                if model_card is not None and model_card.vision is not None
                else None
            )
            expected_projector_size = (
                model_card.vision.projector_size
                if model_card is not None and model_card.vision is not None
                else None
            )
            if expected_projector is not None and expected_projector_size is not None:
                await asyncio.to_thread(
                    self._remove_invalid_registered_file_for_recovery,
                    model_id,
                    expected_projector,
                    expected_projector_size,
                    target_dir,
                )
            # Keep the public status pending while this request is queued
            # behind another canonical transfer. Clients deliberately exclude
            # pending time from their no-progress stall budget; switching only
            # after lock acquisition makes that status truthful.
            status.status = "downloading"
            reused_files = (
                await self._reuse_verified_bundle_files(target_dir, model_card,
                    bundle=bundle, repository=artifact_repository, revision=source_revision)
                if model_card is not None
                and bundle is not None
                and (model_card.native_music_artifact_sources() or (
                    model_card.source_revision == source_revision
                    and str(model_card.artifact_repository) == artifact_repository
                ))
                else frozenset()
            )
            # Exact sizes (and object ids when signed) each selected file must
            # arrive at: the base bundle's, or a video companion's declared sizes.
            expected_files: dict[str, tuple[int, str | None]] = (
                {item.path: (item.size_bytes, item.object_id) for item in bundle.files}
                if bundle is not None
                else {
                    item.path: (item.size_bytes, None)
                    for item in (
                        model_card.video.companions
                        if model_card is not None
                        and artifact_role == "video_companion"
                        and model_card.video is not None
                        else ()
                    )
                    if item.size_bytes is not None
                    and item.repo is not None
                    and str(item.repo) == artifact_repository
                }
            )
            if model_card is not None:
                expected_files.update(
                    (item.path, (item.size_bytes, item.object_id))
                    for item in model_card.native_music_files_for_source(artifact_repository, revision)
                )

            if model_card is not None and model_card.image is not None:
                expected_files.update(
                    {
                        item.path: (item.size_bytes, item.object_id)
                        for item in model_card.image.files_for_source(
                            artifact_repository, revision
                        )
                    }
                )

            additional_bytes = await _settled_store_io(
                lambda: _remaining_store_download_bytes(
                    target_dir, file_list, expected_files
                )
            )
            if additional_bytes > 0:
                free_bytes = await asyncio.to_thread(
                    lambda: shutil.disk_usage(target_dir).free
                )
                required_free_bytes = additional_bytes + MINIMUM_STAGING_FREE_DISK_BYTES
                if free_bytes < required_free_bytes:
                    raise ModelStoreCapacityError(
                        f"Insufficient canonical model-store disk capacity for "
                        f"{model_id}: need {required_free_bytes / 2**30:.1f} GiB "
                        "free for the remaining transfer and operating-system "
                        f"reserve, but only {free_bytes / 2**30:.1f} GiB is "
                        "available. Free disk space or move the model store."
                    )
            downloaded_bytes = 0
            if model_card is not None and model_card.image is not None:
                for item in model_card.image.files_for_source(
                    artifact_repository, revision
                ):
                    await asyncio.to_thread(
                        self._remove_invalid_registered_file_for_recovery,
                        model_id,
                        item.path,
                        item.size_bytes,
                        target_dir,
                    )

            for f in file_list:
                file_size = f.size or 0
                expected_file = expected_files.get(f.path)

                if f.path in reused_files:
                    downloaded_bytes += file_size
                    status.progress = downloaded_bytes / max(total_bytes, 1)
                    continue

                def make_progress_cb(fsize: int):
                    def cb(curr: int, total: int, is_renamed: bool) -> None:
                        nonlocal downloaded_bytes
                        status.progress = (downloaded_bytes + curr) / max(  # noqa: B023
                            total_bytes, 1
                        )

                    return cb

                if expected_file is None:
                    await download_file_with_retry(
                        ModelId(artifact_repository),
                        revision,
                        f.path,
                        target_dir,
                        make_progress_cb(file_size),
                    )
                else:
                    await download_file_with_retry(
                        ModelId(artifact_repository),
                        revision,
                        f.path,
                        target_dir,
                        make_progress_cb(file_size),
                        expected_size=expected_file[0],
                        expected_object_id=expected_file[1],
                    )
                downloaded_bytes += file_size
                status.progress = downloaded_bytes / max(total_bytes, 1)

            await asyncio.to_thread(
                write_source_revision_marker, target_dir, source_revision
            )

            # Register in the store
            files = [
                str(p.relative_to(target_dir))
                for p in target_dir.rglob("*")
                if p.is_file()
            ]
            # Vision-projector completeness guard (#346): a vision GGUF whose repo
            # ships an ``mmproj`` projector MUST land its projector, or staging it
            # to a worker produces an unloadable model that only fails as a runner
            # crash at load time. Refuse to register an incomplete vision model so
            # the failure is a loud, fixable download error here (re-running the
            # download re-fetches the projector, which the selective allow-list
            # already retains) instead of a confusing crash on a remote node.
            if expected_projector is not None and expected_projector not in files:
                raise RuntimeError(
                    f"{model_id}: pinned projector {expected_projector!r} did not "
                    "land in the store download; refusing to register an "
                    "incomplete served-vision artifact."
                )
            if (
                expected_projector is not None
                and expected_projector_size is not None
                and (target_dir / expected_projector).stat().st_size
                != expected_projector_size
            ):
                raise RuntimeError(
                    f"{model_id}: pinned projector {expected_projector!r} has "
                    "the wrong immutable byte size; refusing to register a "
                    "stale served-vision artifact."
                )
            if (
                expected_projector is None
                and bundle is None
                and repo_ships_projector
                and not has_gguf_projector(files)
            ):
                raise RuntimeError(
                    f"{model_id} is a vision GGUF whose repo ships an mmproj "
                    "projector, but none landed in the store download; refusing to "
                    "register an unusable vision model. Re-run the download to "
                    "re-fetch the projector."
                )
            # Same-repo companion completeness guard: a requested companion GGUF
            # (served-engine draft) that the repo actually ships MUST land, or
            # staging produces a model the served runner can't launch (its
            # --model-draft path 404s). Refuse to register an incomplete entry so
            # the failure is a loud, fixable download error here rather than a
            # runner spawn failure on a remote node. A companion absent from the
            # repo is a card-config error surfaced at launch, not a download bug,
            # so it is not guarded here.
            repo_paths = {f.path for f in repo_file_list}
            missing_companions = [
                name
                for name in (extra_pinned_gguf or [])
                if name in repo_paths and name not in files
            ]
            if missing_companions:
                raise RuntimeError(
                    f"{model_id}: requested companion GGUF(s) {missing_companions} "
                    "are in the repo but did not land in the store download; "
                    "refusing to register an incomplete entry. Re-run the download."
                )
            total = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
            installed_card = (
                await asyncio.to_thread(
                    build_installed_card_record,
                    target_dir,
                    model_card,
                    artifact_role=artifact_role,
                    artifact_model_id=model_id,
                    owner_model_id=owner_model_id,
                    owner_card_id=owner_card_id,
                    artifact_repository=artifact_repository,
                    artifact_revision=source_revision,
                    artifact_file=pinned_gguf,
                )
                if model_card is not None
                else None
            )
            self.register_model(
                model_id,
                target_dir,
                files,
                total,
                repo_has_projector=repo_ships_projector,
                source_revision=source_revision,
                source_repository=artifact_repository,
                installed_card=installed_card,
            )
            # A successful explicit upstream download is the operator's durable
            # opt-in to reintroduce an alias that was previously deleted. Clear
            # suppression only after the replacement is complete and indexed;
            # failed transfers must leave stale peer replicas ineligible.
            self._clear_reconciliation_tombstone(model_id)
            source_id = (
                shared_source_id(installed_card) if installed_card is not None else None
            )
            if source_id is not None:
                self._clear_reconciliation_tombstone(
                    shared_source_deletion_key(source_id)
                )
            if previous_entry is not None and previous_entry.store_path != sanitized:
                previous_path = _resolve_store_child_path(
                    self._store_path, previous_entry.store_path
                )
                if previous_path is None:
                    logger.warning(
                        f"ModelStore: refusing to delete unsafe previous registry "
                        f"path for {model_id}: {previous_entry.store_path!r}"
                    )
                else:
                    await asyncio.to_thread(shutil.rmtree, previous_path, True)

            status.status = "complete"
            status.progress = 1.0
            logger.info(
                f"ModelStore: downloaded {model_id} from HuggingFace ({total:,} bytes)"
            )

        except asyncio.CancelledError:
            status.status = "cancelled"
            status.error = None
            logger.info(f"ModelStore: cancelled download of {model_id}")
            raise
        except Exception as exc:
            status.status = "failed"
            # Always record the exception TYPE: several failure modes (notably a
            # TimeoutError) stringify to "", which produced an empty, useless
            # error field that hid the real cause of a stalled large download.
            detail = str(exc)
            status.error = (
                f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            )
            logger.exception(
                f"ModelStore: download of {model_id} failed ({type(exc).__name__})"
            )
        finally:
            if transfer_lock_acquired:
                self._download_transfer_lock.release()
            current_task = asyncio.current_task()
            if self._download_tasks_by_model.get(model_id) is current_task:
                del self._download_tasks_by_model[model_id]
