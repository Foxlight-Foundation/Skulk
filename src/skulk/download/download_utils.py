import asyncio
import base64
import hashlib
import json
import os
import shutil
import socket
import ssl
import time
import traceback
from collections.abc import Awaitable
from contextlib import suppress
from datetime import timedelta
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Callable, Literal
from urllib.parse import urljoin

import aiofiles
import aiofiles.os as aios
import aiohttp
import certifi
from loguru import logger
from pydantic import (
    TypeAdapter,
)

from skulk.download.huggingface_utils import (
    HfTokenSource,
    filter_repo_objects,
    get_allow_patterns,
    get_auth_headers,
    get_hf_endpoint,
    get_hf_token_path,
    resolve_hf_token_source,
)
from skulk.shared.constants import SKULK_MODELS_DIR
from skulk.shared.models.model_cards import (
    ArtifactBundleConfig,
    ArtifactBundleFile,
    ModelCard,
    ModelTask,
)
from skulk.shared.models.remote_code_approval import require_remote_code_approval
from skulk.shared.types.common import ModelId
from skulk.shared.types.memory import Memory
from skulk.shared.types.worker.downloads import (
    DownloadProgressData,
    FileListEntry,
    ModelSafetensorsIndex,
    RepoDownloadProgress,
    RepoFileDownloadProgress,
)
from skulk.shared.types.worker.shards import PipelineShardMetadata, ShardMetadata

if TYPE_CHECKING:
    from skulk.store.installed_cards import (
        InstalledCardRecord,
        VerifiedDetachedInstalledCardCache,
    )

_SOURCE_REVISION_MARKER = ".skulk-source-revision"

MODEL_FILES_INCOMPLETE_MARKER = "model_files_incomplete"
"""Marks a runner failure whose model files are missing or incomplete at load.

Terminal for the instance: relaunching the runner reopens the same bytes, so a
retry only repeats the failure until the model is downloaded again.
"""
_SOURCE_REVISION_STAGING_MARKER = ".skulk-source-revision-staging"
_MODEL_SWAP_BACKUP_SUFFIX = ".skulk-swap-backup"
DownloadCapacityPreflight = Callable[
    [Path, list[FileListEntry]],
    Awaitable[None],
]
"""Async capacity check for an exact filtered Hugging Face transfer."""


class HuggingFaceAuthenticationError(Exception):
    """Raised when HuggingFace returns 401/403 for a model download."""


class HuggingFaceRateLimitError(Exception):
    """429 Huggingface code"""


_HF_TOKEN_SOURCE_LABELS: dict[HfTokenSource, str] = {
    "env": "the HF_TOKEN environment variable",
    "service_env": "HF_TOKEN in ~/.skulk/skulk.env",
    "config": "hf_token in skulk.yaml",
    "file": "the Hugging Face token file",
    "absent": "no configured source",
}
"""Operator-facing names for each token source, so messages name the
mechanism the operator must actually go and change."""


def _unloaded_token_hint() -> str:
    """Point at a configured token this process never loaded, if there is one.

    Both the service env file and ``hf_token:`` only reach downloads by way of
    ``HF_TOKEN`` at startup. Editing either without restarting leaves the node
    authenticating with nothing, and "no token configured" would be actively
    wrong advice for an operator who just set one.
    """
    _token, source = resolve_hf_token_source()
    if source in ("service_env", "config"):
        return (
            f" A token is configured in {_HF_TOKEN_SOURCE_LABELS[source]}, but "
            "this process has not loaded it; restart the node to apply it."
        )
    return ""


def _hf_token_remediation() -> str:
    """Say how to get a token onto this node, naming the node.

    On a formed cluster the dashboard is the easy path: a token entered in any
    node's Settings propagates over the encrypted fabric to every node,
    including this one. The per-node mechanisms remain for a machine that has
    not formed a cluster.
    """
    node = socket.gethostname()
    return (
        f"Give this node ({node}) a Hugging Face token: enter it once in any "
        f"node's dashboard Settings (it propagates to the whole cluster), run "
        f"`hf auth login` here (writes {get_hf_token_path()}, picked up "
        f"without a restart), or set HF_TOKEN in ~/.skulk/skulk.env and "
        f"restart the node. Get a token at "
        f"https://huggingface.co/settings/tokens"
    )


async def build_auth_error_message(status_code: int, model_id: ModelId) -> str:
    """Explain an HF 401/403 in terms of what the operator must actually do.

    Distinguishes the four cases that look identical in the raw status code:
    no token at all, a token that Hugging Face rejected, gated terms not yet
    accepted, and terms that may be accepted under a *different* account than
    the token belongs to.

    Args:
        status_code: The HTTP status Hugging Face answered with; 401 and 403
            get case-specific remediation, any other value a generic line.
        model_id: The repository the request was for, named in the message.

    Returns:
        A human-readable explanation naming the concrete fix for this node
        (configure a token, accept the model terms, or align the accepting
        account with the token).

    Side effects:
        Reads this process's ``HF_TOKEN`` environment variable and the
        Hugging Face token file to report which token source (if any) the
        failing request would have used. The no-token remediation
        additionally consults ``~/.skulk/skulk.env`` and ``skulk.yaml``
        (via :func:`resolve_hf_token_source`) to mention a configured token
        this process has not loaded. Nothing is written.
    """
    # In-process resolution deliberately: the Authorization header this status
    # code answers came from get_hf_token(), which reads only the environment
    # and the token file. Consulting skulk.env or skulk.yaml here would let a
    # token this process never loaded be described as "sent and rejected".
    _token, source = resolve_hf_token_source(include_config=False)
    if status_code == 401:
        if source == "absent":
            return (
                f"Model '{model_id}' requires authentication and this node sent "
                f"no Hugging Face token.{_unloaded_token_hint()} "
                f"{_hf_token_remediation()}"
            )
        return (
            f"Hugging Face rejected the configured token (from "
            f"{_HF_TOKEN_SOURCE_LABELS[source]}) for '{model_id}' (HTTP 401). "
            f"The token is likely expired, revoked, or mistyped. Replace it, "
            f"then retry. Manage tokens at https://huggingface.co/settings/tokens"
        )
    if status_code == 403:
        if source == "absent":
            return (
                f"Access to '{model_id}' is restricted and this node sent no "
                f"Hugging Face token.{_unloaded_token_hint()} Accept the model "
                f"terms at https://huggingface.co/{model_id}, then "
                f"{_hf_token_remediation()}"
            )
        return (
            f"Access denied to '{model_id}' (HTTP 403) even though a token "
            f"(from {_HF_TOKEN_SOURCE_LABELS[source]}) was sent. Accept the "
            f"model terms at https://huggingface.co/{model_id} using the same "
            f"Hugging Face account the token belongs to, and confirm the token "
            f"grants read access to gated repositories."
        )
    return f"Authentication failed for '{model_id}' (HTTP {status_code})"


def trim_etag(etag: str) -> str:
    if (etag[0] == '"' and etag[-1] == '"') or (etag[0] == "'" and etag[-1] == "'"):
        return etag[1:-1]
    return etag


def map_repo_file_download_progress_to_download_progress_data(
    repo_file_download_progress: RepoFileDownloadProgress,
) -> DownloadProgressData:
    return DownloadProgressData(
        downloaded=repo_file_download_progress.downloaded,
        downloaded_this_session=repo_file_download_progress.downloaded_this_session,
        total=repo_file_download_progress.total,
        completed_files=1 if repo_file_download_progress.status == "complete" else 0,
        total_files=1,
        speed=repo_file_download_progress.speed,
        eta_ms=int(repo_file_download_progress.eta.total_seconds() * 1000),
        files={},
    )


def map_repo_download_progress_to_download_progress_data(
    repo_download_progress: RepoDownloadProgress,
    *,
    include_files: bool = True,
) -> DownloadProgressData:
    """Map repository progress to its wire-safe aggregate representation.

    Args:
        repo_download_progress: Latest repository-level download reading.
        include_files: Whether to include the nested per-file progress map.

    Returns:
        A progress snapshot with aggregate fields and optional file details.
    """

    return DownloadProgressData(
        total=repo_download_progress.total,
        downloaded=repo_download_progress.downloaded,
        downloaded_this_session=repo_download_progress.downloaded_this_session,
        completed_files=repo_download_progress.completed_files,
        total_files=repo_download_progress.total_files,
        speed=repo_download_progress.overall_speed,
        eta_ms=int(repo_download_progress.overall_eta.total_seconds() * 1000),
        files=(
            {
                file_path: map_repo_file_download_progress_to_download_progress_data(
                    file_progress
                )
                for file_path, file_progress in repo_download_progress.file_progress.items()
            }
            if include_files
            else {}
        ),
    )


def _source_revision_matches(path: Path, source_revision: str | None) -> bool:
    """Return whether ``path`` is qualified for an optional source revision."""

    marker = path / _SOURCE_REVISION_MARKER
    staging_marker = path / _SOURCE_REVISION_STAGING_MARKER
    try:
        if staging_marker.exists():
            return False
        actual_revision = marker.read_text().strip() if marker.is_file() else None
    except (OSError, UnicodeError):
        return False
    return actual_revision == source_revision


def _source_revision_staging_matches(path: Path, source_revision: str | None) -> bool:
    """Return whether ``path`` is an interrupted download of the revision."""

    if source_revision is None:
        return False
    staging_marker = path / _SOURCE_REVISION_STAGING_MARKER
    try:
        actual_revision = (
            staging_marker.read_text().strip() if staging_marker.is_file() else None
        )
    except (OSError, UnicodeError):
        return False
    return actual_revision == source_revision


def _write_source_revision_staging_marker(path: Path, source_revision: str) -> None:
    """Mark ``path`` as non-loadable while a pinned download is in progress."""

    marker = path / _SOURCE_REVISION_STAGING_MARKER
    temporary_marker = marker.with_suffix(f"{marker.suffix}.partial")
    temporary_marker.write_text(f"{source_revision}\n")
    temporary_marker.replace(marker)


def write_source_revision_marker(path: Path, source_revision: str | None) -> None:
    """Persist the immutable revision used by a completed model download.

    Args:
        path: Completed model directory that owns the marker.
        source_revision: Full immutable Hugging Face commit, or ``None`` to
            clear a marker for a mutable-main artifact.
    """

    marker = path / _SOURCE_REVISION_MARKER
    staging_marker = path / _SOURCE_REVISION_STAGING_MARKER
    if source_revision is None:
        marker.unlink(missing_ok=True)
        staging_marker.unlink(missing_ok=True)
        return
    temporary_marker = marker.with_suffix(f"{marker.suffix}.partial")
    temporary_marker.write_text(f"{source_revision}\n")
    temporary_marker.replace(marker)
    # Keep interrupted downloads non-loadable until the final marker is
    # durable. A crash before this unlink leaves the conservative staging
    # marker in place and the next attempt safely revalidates the files.
    staging_marker.unlink(missing_ok=True)


def _replacement_model_dir(
    target_dir: Path,
    source_revision: str | None,
    replacement_identity: str | None = None,
) -> Path:
    """Return the resumable sibling directory for one replacement generation."""

    generation = replacement_identity or source_revision or "main"
    return target_dir.with_name(f".{target_dir.name}.generation-{generation}.partial")


def _recover_interrupted_model_swap(target_dir: Path) -> None:
    """Restore or clean the backup left by an interrupted directory swap."""

    backup_dir = target_dir.with_name(f".{target_dir.name}{_MODEL_SWAP_BACKUP_SUFFIX}")
    if not backup_dir.exists():
        return
    if target_dir.exists():
        shutil.rmtree(backup_dir)
        return
    backup_dir.rename(target_dir)


def _commit_replacement_model_dir(replacement_dir: Path, target_dir: Path) -> None:
    """Install a complete replacement while retaining a recoverable old copy."""

    _recover_interrupted_model_swap(target_dir)
    backup_dir = target_dir.with_name(f".{target_dir.name}{_MODEL_SWAP_BACKUP_SUFFIX}")
    if not target_dir.exists():
        replacement_dir.rename(target_dir)
        return

    target_dir.rename(backup_dir)
    try:
        replacement_dir.rename(target_dir)
    except BaseException:
        backup_dir.rename(target_dir)
        raise
    try:
        shutil.rmtree(backup_dir)
    except Exception as error:
        logger.warning(
            f"Installed replacement model at {target_dir}, but could not remove "
            f"the prior cache backup at {backup_dir}: {error}"
        )


def _artifact_candidates(
    root: Path,
    model_id: ModelId,
    source_revision: str | None,
    *,
    expected_card: ModelCard | None = None,
    include_store_index: bool = False,
) -> list[Path]:
    from skulk.store.installed_cards import (
        indexed_recovery_artifact,
        installed_card_matches,
    )
    from skulk.store.model_store import (
        StoreRegistryIndex,
        read_reconciliation_tombstones,
    )

    recovered = indexed_recovery_artifact(root, model_id)
    result = [recovered] if recovered is not None else []
    if expected_card is not None:
        try:
            if str(model_id) in read_reconciliation_tombstones(root):
                return []
        except (OSError, ValueError):
            return []
        try:
            index = StoreRegistryIndex.model_validate_json(
                (root / "registry.json").read_bytes()
            )
            entry = index.entries.get(str(model_id)) if include_store_index else None
            if (
                entry is not None
                and entry.model_id == str(model_id)
                and entry.source_revision == source_revision
                and (entry.source_repository or entry.model_id)
                == str(expected_card.artifact_repository)
            ):
                candidate = (root / entry.store_path).resolve()
                resolved_root = root.resolve()
                # The index is a location hint, not authority to select another
                # card, escape the Store, or skip installed-artifact checks.
                if (
                    candidate != resolved_root
                    and candidate.is_relative_to(resolved_root)
                    and installed_card_matches(candidate, expected_card)
                ):
                    result.append(candidate)
        except (OSError, ValueError):
            # An absent/damaged index cannot grant a new candidate. Existing
            # revision-qualified and staged locations remain independent.
            pass
    result.append(root / model_id.normalize())
    if source_revision is not None:
        result.append(root / f"{model_id.normalize()}--revision-{source_revision}")
    return result


def resolve_model_in_path(
    model_id: ModelId,
    source_revision: str | None = None,
    *,
    expected_card: ModelCard | None = None,
    artifact_root: str | None = None,
    include_store_index: bool = False,
) -> Path | None:
    """Search SKULK_MODELS_PATH directories for a pre-existing model.

    Checks each directory for the normalized name (org--model) and, for pinned
    artifacts, the store's revision-qualified sibling name. An exact card with
    explicit index access also permits a contained location with matching identity,
    including bundle-qualified names when staging is disabled. A candidate is only
    returned if ``is_model_directory_complete`` confirms all weight files are
    present and its revision marker matches. When ``expected_card`` is a signed
    registry card, the installed-card sidecar must also prove that exact card
    identity. This prevents a same-revision card replacement from bypassing the
    normal card-only refresh transaction and then failing at runner load.

    Args:
        model_id: Model repository identifier to resolve.
        source_revision: Full immutable Hugging Face commit required by the
            card. When set, the directory must carry a matching revision marker.
        expected_card: Optional complete card whose signed installed identity
            must match the resolved directory.
        artifact_root: Optional repository-relative loader root whose contents
            determine runtime completeness for a directory-scoped bundle.
        include_store_index: Explicit loader or Store-direct separator permission
            to consider canonical index hints. Defaults to false so completion
            probes cannot bypass the configured staging transaction.

    Returns:
        The first complete matching model directory, or ``None``.

    Reads the search path dynamically from ``skulk.shared.constants`` so that
    paths added at runtime (e.g. by the model store) are picked up.
    """
    import skulk.shared.constants as _constants

    search_path: tuple[Path, ...] = _constants.SKULK_MODELS_PATH or ()
    for search_dir in search_path:
        for candidate in _artifact_candidates(
            search_dir,
            model_id,
            source_revision,
            expected_card=expected_card,
            include_store_index=include_store_index,
        ):
            load_candidate = (
                candidate / artifact_root if artifact_root is not None else candidate
            )
            load_candidate_is_complete = (
                is_model_directory_complete(load_candidate)
                if artifact_root is None
                else _rooted_bundle_is_complete(candidate, load_candidate)
            )
            if (
                candidate.is_dir()
                and load_candidate.is_dir()
                and load_candidate_is_complete
                and _source_revision_matches(candidate, source_revision)
            ):
                if (
                    expected_card is not None
                    and expected_card.registry_card_id is not None
                ):
                    from skulk.store.installed_cards import (
                        require_registry_installed_artifact,
                    )

                    try:
                        require_registry_installed_artifact(candidate, expected_card)
                    except PermissionError:
                        continue
                return candidate
    return None


def build_sidecar_path(
    model_id: ModelId,
    sidecar_filename: str,
    source_revision: str | None = None,
) -> Path | None:
    """Resolve a companion-artifact file (e.g. an ``mtp.safetensors`` sidecar).

    Sidecar repos are not models: they ship a single weights file and no
    ``config.json``, so ``build_model_path``'s model-completeness checks
    reject their directories. Searches ``SKULK_MODELS_PATH`` and then
    ``SKULK_MODELS_DIR`` for ``<org--repo>/<sidecar_filename>``.

    Returns:
        The path to the sidecar file, or ``None`` if it is not on disk.
    """
    import skulk.shared.constants as _constants

    search_dirs = [*(_constants.SKULK_MODELS_PATH or ()), SKULK_MODELS_DIR]
    for search_dir in search_dirs:
        for directory in _artifact_candidates(search_dir, model_id, source_revision):
            candidate = directory / sidecar_filename
            if candidate.exists() and _source_revision_matches(
                directory, source_revision
            ):
                return candidate
    return None


def build_companion_model_path(
    model_id: ModelId, source_revision: str | None = None
) -> Path | None:
    """Resolve a companion *model* directory (e.g. a Gemma 4 assistant).

    Companion model repos ship a single ``model.safetensors`` plus
    ``config.json`` and no ``*.safetensors.index.json``, so
    ``build_model_path``'s index-based completeness check rejects them.
    Searches ``SKULK_MODELS_PATH`` then ``SKULK_MODELS_DIR``.

    Returns:
        The companion model directory, or ``None`` if it is not on disk.
    """
    import skulk.shared.constants as _constants

    search_dirs = [*(_constants.SKULK_MODELS_PATH or ()), SKULK_MODELS_DIR]
    for search_dir in search_dirs:
        for candidate in _artifact_candidates(search_dir, model_id, source_revision):
            if (
                (candidate / "config.json").is_file()
                and (candidate / "model.safetensors").is_file()
                and _source_revision_matches(candidate, source_revision)
            ):
                return candidate
    return None


def companion_artifact_location(
    model_card: ModelCard,
    repository: str,
    companion_revision: str | None,
) -> tuple[ModelId, str | None]:
    """Resolve a companion repo to its staged identity and immutable revision."""
    if repository == str(model_card.artifact_repository):
        return model_card.model_id, model_card.source_revision
    for source in model_card.native_music_artifact_sources():
        if (source.repository, source.revision) == (repository, companion_revision):
            return source.model_id(), source.revision
    return ModelId(repository), companion_revision


def companion_download_specs(
    model_card: ModelCard,
) -> list[tuple[PipelineShardMetadata, list[str], bool]]:
    """Build download shards for every companion repo a model card declares.

    Companions are the artifacts a model needs beyond its own repo: a
    separate vision-weights repo, an MTP sidecar (``mtp_sidecar_repo``), a
    speculative-decoding assistant model (``assistant_model_repo``), a
    served-engine draft model (``served_spec_draft_repo``), or a video card's
    externally hosted companions (preprocessor weights).
    Every downloader path that resolves a base model MUST also ensure its
    companions — a base model present on disk without its companion is the
    "model loads, speculative decoding silently unavailable" failure mode
    (launch smoke, 2026-06-06).

    Returns ``(shard, allow_patterns, required)`` triples; the shards carry
    bare model cards (no ``runtime``/``vision`` sections), so recursively
    ensuring a companion never yields further companions. ``required``
    distinguishes criticality: split vision weights and video preprocessor
    weights are load-bearing (a vision model without them is broken, and a
    video card would advertise guides it cannot derive — fetch failures must
    fail the base), while MTP sidecars and assistants degrade gracefully to
    run-without-speculation (best-effort).
    """

    def _bare_shard(
        repo: str,
        source_revision: str | None,
        gguf_file: str | None = None,
        artifact_bundle: ArtifactBundleConfig | None = None,
    ) -> PipelineShardMetadata:
        companion_model_id, effective_revision = companion_artifact_location(
            model_card,
            repo,
            source_revision,
        )
        return PipelineShardMetadata(
            model_card=ModelCard(
                model_id=companion_model_id,
                source_repository=ModelId(repo),
                source_revision=effective_revision,
                gguf_file=gguf_file,
                artifact_bundle=artifact_bundle,
                storage_size=Memory.from_bytes(0),
                n_layers=1,
                hidden_size=1,
                supports_tensor=False,
                tasks=[ModelTask.TextGeneration],
            ),
            device_rank=0,
            world_size=1,
            start_layer=0,
            end_layer=1,
            n_layers=1,
        )

    specs: list[tuple[PipelineShardMetadata, list[str], bool]] = []
    for source in model_card.native_music_artifact_sources():
        if source.repository != str(model_card.artifact_repository):
            specs.append(
                (
                    _bare_shard(
                        source.repository,
                        source.revision,
                        artifact_bundle=source.download_bundle(),
                    ),
                    [item.path for item in source.files],
                    True,
                )
            )
    if model_card.image is not None:
        groups: dict[tuple[str, str], list[str]] = {}
        for component in model_card.image.components:
            paths = groups.setdefault((component.repository, component.revision), [])
            for item in component.files:
                if item.path not in paths:
                    paths.append(item.path)
        for (repository, revision), paths in groups.items():
            if repository != str(model_card.artifact_repository):
                # The owning image manifest selects the whole repository group,
                # including direct-Hub fallback when a model store is unavailable.
                files = tuple(
                    ArtifactBundleFile(
                        path=item.path,
                        size_bytes=item.size_bytes,
                        object_id=item.object_id,
                    )
                    for item in sorted(
                        model_card.image.files_for_source(repository, revision),
                        key=lambda item: item.path,
                    )
                )
                manifest = [
                    {
                        "relative_path": item.path,
                        "size_bytes": item.size_bytes,
                        "object_id": item.object_id,
                    }
                    for item in files
                ]
                digest = hashlib.sha256(
                    json.dumps(
                        manifest, allow_nan=False, sort_keys=True, separators=(",", ":")
                    ).encode()
                ).digest()
                bundle = ArtifactBundleConfig(
                    bundle_id="bundle_"
                    + base64.b32encode(digest).decode().rstrip("=").lower(),
                    files=files,
                    download_size=sum(item.size_bytes for item in files),
                )
                specs.append(
                    (
                        _bare_shard(repository, revision, artifact_bundle=bundle),
                        paths,
                        True,
                    )
                )
    if model_card.vision and model_card.vision.weights_repo != str(
        model_card.artifact_repository
    ):
        specs.append(
            (
                _bare_shard(
                    model_card.vision.weights_repo,
                    model_card.vision.weights_revision,
                ),
                ["*.safetensors", "config.json"],
                True,
            )
        )
    if model_card.video is not None:
        # A video card's companions from other repositories (preprocessor
        # weights such as the pose estimator) are fetched as exact files at
        # their pinned revisions, keeping the repository's layout so the
        # engine finds each under the folder its loader reads.
        for repository, revision in model_card.external_video_companions():
            files = [
                item.path
                for item in model_card.video.companions
                if item.repo is not None
                and str(item.repo) == repository
                and item.revision == revision
            ]
            specs.append((_bare_shard(repository, revision), files, True))
    runtime = model_card.runtime
    # The runner only loads the sidecar when mtp_heads is also set (see
    # load_mlx_items); downloading one the runner will never load wastes
    # bandwidth and produces misleading speculation warnings.
    if (
        runtime
        and runtime.mtp_sidecar_repo
        and runtime.mtp_sidecar_repo != str(model_card.artifact_repository)
        and runtime.mtp_heads
    ):
        specs.append(
            (
                _bare_shard(
                    runtime.mtp_sidecar_repo,
                    runtime.mtp_sidecar_revision,
                ),
                ["mtp.safetensors", "config.json"],
                False,
            )
        )
    if (
        runtime
        and runtime.assistant_model_repo
        and runtime.assistant_model_repo != str(model_card.artifact_repository)
    ):
        # The assistant is a small full model (config + a single
        # safetensors), so pull the weights and config alongside the target.
        specs.append(
            (
                _bare_shard(
                    runtime.assistant_model_repo,
                    runtime.assistant_model_revision,
                ),
                ["*.safetensors", "config.json"],
                False,
            )
        )
    # A same-repo served draft is part of the base repository transaction and
    # is included by resolve_allow_patterns(). Treating it as a recursive bare
    # companion loses the base card's revision identity and can replace a
    # pinned cache with mutable-main bytes. Only separate repositories belong
    # in the companion path.
    if (
        runtime
        and runtime.served_spec_draft_repo
        and runtime.served_spec_draft_repo != str(model_card.artifact_repository)
        and runtime.served_spec_draft_file
    ):
        # Just the pinned draft file -- a draft GGUF is single-file and is not a
        # vision model, so do not pull mmproj projectors or sibling quants.
        specs.append(
            (
                _bare_shard(
                    runtime.served_spec_draft_repo,
                    runtime.served_spec_draft_revision,
                    runtime.served_spec_draft_file,
                ),
                [runtime.served_spec_draft_file],
                False,
            )
        )
    return specs


def same_repo_served_draft_files(model_card: ModelCard) -> list[str]:
    """Return served draft GGUFs that share the base model repository."""

    runtime = model_card.runtime
    if (
        runtime is not None
        and runtime.served_spec_draft_repo == str(model_card.artifact_repository)
        and runtime.served_spec_draft_file
    ):
        return [runtime.served_spec_draft_file]
    return []


def installed_artifact_in_path(
    model_card: ModelCard, *, include_store_index: bool = False
) -> Path | None:
    """The card's artifact on ``SKULK_MODELS_PATH`` when nothing is left to fetch.

    A base found on the search path is installed only if every companion the
    card declares is on disk too. A card that gains a companion after its base
    was staged (video preprocessors, an MTP sidecar) finds the old base
    complete; answering with it would skip the download that fetches the
    companion and the runner would then refuse the card. ``None`` sends the
    caller down the download path, where the coordinator fetches what is
    missing.

    Canonical Store-index hints require explicit loader support with staging
    disabled. Otherwise the configured downloader must stage those bytes
    before declaring the download complete.

    Args:
        model_card: The card whose artifact and companions must be present.
        include_store_index: Whether the caller can load a canonical Store copy
            directly without staging, including without network access.

    Returns:
        The complete matching model directory, or ``None``.
    """
    found = resolve_model_in_path(
        ModelId(model_card.model_id),
        model_card.source_revision,
        expected_card=model_card,
        include_store_index=include_store_index,
        artifact_root=(
            model_card.artifact_bundle.root
            if model_card.artifact_bundle is not None
            else None
        ),
    )
    if found is None or not model_companions_present_on_disk(model_card):
        return None
    return found


def model_companions_present_on_disk(model_card: ModelCard) -> bool:
    """True when every *checkable* companion the card declares is on disk.

    Used to decide whether an already-on-disk base model can be treated as
    download-complete: a staged base with a missing MTP sidecar or assistant
    must NOT short-circuit the download path, or the model loads with
    speculative decoding silently unavailable (launch smoke, 2026-06-06).

    Split vision repos are probed with BOTH layout checks (the index-based
    model-directory completeness used for bases, and the single-file
    companion layout): a repo matching neither would cost one no-op verify
    pass through the download path per session — the coordinator marks the
    model complete after ensure_shard returns, so the gate cannot loop
    within a session.
    """
    for source in model_card.native_music_artifact_sources():
        if (
            resolve_native_music_source_directory(
                model_card, source.repository, source.revision
            )
            is None
        ):
            return False
    if model_card.image is not None:
        for component in model_card.image.components:
            identifier, revision = companion_artifact_location(
                model_card, component.repository, component.revision
            )
            for item in component.files:
                path = build_sidecar_path(identifier, item.path, revision)
                if path is None or path.stat().st_size != item.size_bytes:
                    return False
    if model_card.vision and model_card.vision.weights_repo != str(
        model_card.artifact_repository
    ):
        vision_repo = ModelId(model_card.vision.weights_repo)
        # Probe BOTH search roots: SKULK_MODELS_PATH (staging/store) and
        # SKULK_MODELS_DIR (where download_shard writes) — a vision repo
        # downloaded via HF lives only in the latter, and missing it here
        # would degrade the cached base to in_progress forever.
        import skulk.shared.constants as _constants

        vision_present = (
            build_companion_model_path(vision_repo, model_card.vision.weights_revision)
            is not None
        )
        if not vision_present:
            normalized = vision_repo.normalize()
            candidate_names = [normalized]
            if model_card.vision.weights_revision is not None:
                candidate_names.append(
                    f"{normalized}--revision-{model_card.vision.weights_revision}"
                )
            for search_dir in [*(_constants.SKULK_MODELS_PATH or ()), SKULK_MODELS_DIR]:
                for candidate_name in candidate_names:
                    candidate = search_dir / candidate_name
                    if (
                        candidate.is_dir()
                        and is_model_directory_complete(candidate)
                        and _source_revision_matches(
                            candidate, model_card.vision.weights_revision
                        )
                    ):
                        vision_present = True
                        break
                if vision_present:
                    break
        if not vision_present:
            return False
    if model_card.video is not None:
        # Preprocessor weights are load-bearing: a card that advertises a
        # guide it cannot derive would fail the render, not degrade it.
        for item in model_card.video.companions:
            if item.repo is None or str(item.repo) == str(
                model_card.artifact_repository
            ):
                continue
            if build_sidecar_path(ModelId(item.repo), item.path, item.revision) is None:
                return False
    runtime = model_card.runtime
    if runtime is None:
        return True
    if runtime.mtp_sidecar_repo and runtime.mtp_heads:
        sidecar_model_id, sidecar_revision = companion_artifact_location(
            model_card,
            runtime.mtp_sidecar_repo,
            runtime.mtp_sidecar_revision,
        )
        if (
            build_sidecar_path(
                sidecar_model_id,
                "mtp.safetensors",
                sidecar_revision,
            )
            is None
        ):
            return False
    if runtime.assistant_model_repo:
        assistant_model_id, assistant_revision = companion_artifact_location(
            model_card,
            runtime.assistant_model_repo,
            runtime.assistant_model_revision,
        )
        if build_companion_model_path(assistant_model_id, assistant_revision) is None:
            return False
    # Served draft GGUF: the specific file must be on disk (it may share the
    # base's directory or live in its own repo dir).
    if runtime.served_spec_draft_repo and runtime.served_spec_draft_file:
        try:
            draft_shares_repository = runtime.served_spec_draft_repo == str(
                model_card.artifact_repository
            )
            draft_revision = (
                model_card.source_revision
                if draft_shares_repository
                else runtime.served_spec_draft_revision
            )
            draft_model_id = (
                model_card.model_id
                if draft_shares_repository
                else ModelId(runtime.served_spec_draft_repo)
            )
            draft_dir = build_model_path(draft_model_id, draft_revision)
        except FileNotFoundError:
            return False
        if not (draft_dir / runtime.served_spec_draft_file).is_file():
            return False
    return True


def _apply_artifact_root(model_directory: Path, artifact_root: str | None) -> Path:
    """Resolve a declared loader root without permitting filesystem escape."""

    if artifact_root is None:
        return model_directory
    resolved_directory = model_directory.resolve()
    resolved_root = (resolved_directory / artifact_root).resolve()
    if (
        not resolved_root.is_relative_to(resolved_directory)
        or not resolved_root.is_dir()
    ):
        raise FileNotFoundError(
            f"Artifact root {artifact_root!r} is absent beneath {model_directory}"
        )
    return resolved_root


def resolve_native_music_source_directory(
    model_card: ModelCard,
    repository: str,
    revision: str,
    *,
    require_card_identity: bool = False,
) -> Path | None:
    """Resolve one complete recorded native source, without downloading bytes.

    Each selected path may be found in a different cache generation. Accept
    only one directory whose installed record covers the entire exact source;
    never assemble an apparent model from unrelated partial cache directories.
    Returns ``None`` for an undeclared, absent or incomplete source.
    ``require_card_identity`` additionally requires a primary installation of
    this exact card, including its signed identity when present. This prevents
    data-equivalent companion records or stale custom policy from becoming a
    completed model download.
    """
    import skulk.shared.constants as _constants
    from skulk.store.installed_cards import (
        installed_card_matches,
        read_installed_card_with_fallback,
        require_registry_installed_artifact,
        verify_installed_card,
    )
    from skulk.store.model_store import (
        StoreRegistryIndex,
        read_reconciliation_tombstones,
    )

    expected = model_card.native_music_files_for_source(repository, revision)
    if not expected:
        return None
    identifier, effective_revision = companion_artifact_location(
        model_card, repository, revision
    )
    directories: list[Path] = []
    # A first-match file lookup can hide a later verified generation when an
    # interrupted earlier copy has all names but lacks an installed record.
    # Enumerate locations independently of individual files, then verify each
    # complete source. A store index is only a bounded-path location hint.
    identifiers = (
        (identifier,)
        if identifier == model_card.model_id
        else tuple(dict.fromkeys((identifier, ModelId(repository))))
    )
    for search_root in dict.fromkeys(
        [*(_constants.SKULK_MODELS_PATH or ()), SKULK_MODELS_DIR]
    ):
        try:
            deleted = read_reconciliation_tombstones(search_root)
        except (OSError, ValueError):
            # A damaged store cannot override deletion intent. Other roots
            # remain independent candidates and the shared coordinator lives.
            continue
        if str(identifier) in deleted or str(model_card.model_id) in deleted:
            continue
        candidates = [
            candidate
            for alias in identifiers
            if str(alias) not in deleted
            for candidate in _artifact_candidates(
                search_root, alias, effective_revision
            )
        ]
        try:
            index = StoreRegistryIndex.model_validate_json(
                (search_root / "registry.json").read_bytes()
            )
            for alias in identifiers:
                entry = index.entries.get(str(alias))
                if entry is not None and (
                    entry.model_id == str(alias)
                    and (entry.source_repository or entry.model_id) == repository
                    and entry.source_revision == revision
                    and str(alias) not in deleted
                    and str(identifier) not in deleted
                    and str(model_card.model_id) not in deleted
                ):
                    candidate = (search_root / entry.store_path).resolve()
                    resolved_root = search_root.resolve()
                    if candidate != resolved_root and candidate.is_relative_to(
                        resolved_root
                    ):
                        candidates.insert(0, candidate)
        except (OSError, ValueError):
            pass
        directories.extend(candidates)
    for directory in dict.fromkeys(directories):
        try:
            record = read_installed_card_with_fallback(directory)
            if record is not None and (
                record.artifact_repository == repository
                and record.artifact_revision == revision
                and _source_revision_matches(directory, revision)
                and record.model_card.native_music_files_for_source(
                    repository, revision
                )
                == expected
                and verify_installed_card(directory, record)
            ):
                if require_card_identity:
                    if (
                        record.artifact_role != "base"
                        or record.artifact_model_id != str(model_card.model_id)
                        or not installed_card_matches(directory, model_card)
                    ):
                        continue
                    require_registry_installed_artifact(directory, model_card)
                return directory
        except (OSError, ValueError):
            continue
    return None


def artifact_install_directory(load_directory: Path, artifact_root: str | None) -> Path:
    """Recover the staged generation root from its bundle loader directory.

    Args:
        load_directory: Directory returned by :func:`build_model_path`.
        artifact_root: Repository-relative loader root from the signed card.

    Returns:
        The directory beneath which repository-relative bundle paths and the
        installed-card sidecar are stored.

    Raises:
        ValueError: If the supplied loader directory cannot correspond to the
            declared artifact root.
    """

    resolved_load = load_directory.resolve()
    if artifact_root is None:
        return resolved_load
    install_directory = resolved_load
    for _ in PurePosixPath(artifact_root).parts:
        install_directory = install_directory.parent
    if _apply_artifact_root(install_directory, artifact_root) != resolved_load:
        raise ValueError("artifact loader directory does not match its signed root")
    return install_directory


def resolve_artifact_file(
    load_directory: Path,
    artifact_root: str | None,
    repository_path: str,
) -> Path:
    """Resolve one signed repository path beneath its staged generation.

    Args:
        load_directory: Engine working directory returned by
            :func:`build_model_path`.
        artifact_root: Optional signed repository-relative loader root.
        repository_path: Canonical repository-relative file path.

    Returns:
        The resolved file path, whether the bundle root is the repository root
        or a nested directory.

    Raises:
        FileNotFoundError: If the path is absent or leaves the generation.
    """

    install_directory = artifact_install_directory(load_directory, artifact_root)
    candidate = (install_directory / repository_path).resolve()
    if not candidate.is_relative_to(install_directory) or not candidate.is_file():
        raise FileNotFoundError(
            f"Artifact file {repository_path!r} is absent beneath {install_directory}"
        )
    return candidate


def _matches_requested_registry_card(
    directory: Path, expected_card: ModelCard | None
) -> bool:
    """Keep every fallback behind the requested signed installed-card identity."""
    if expected_card is None or expected_card.registry_card_id is None:
        return True
    from skulk.store.installed_cards import require_registry_installed_artifact

    try:
        require_registry_installed_artifact(directory, expected_card)
    except (OSError, ValueError):
        return False
    return True


def build_model_path(
    model_id: ModelId,
    source_revision: str | None = None,
    artifact_root: str | None = None,
    *,
    expected_card: ModelCard | None = None,
) -> Path:
    """Resolve a local filesystem path for *model_id*.

    Checks ``SKULK_MODELS_PATH`` (staging, store, etc.) first, then falls
    back to the standard ``SKULK_MODELS_DIR`` and the default staging
    directory. Raises ``FileNotFoundError`` if no valid model directory
    matching the requested source revision is found.

    Args:
        model_id: Model repository identifier to resolve.
        source_revision: Immutable source revision required by the model card,
            or ``None`` for an unpinned mutable-main cache.
        artifact_root: Optional repository-relative working directory declared
            by a bundle-aware card.
        expected_card: Optional exact card permitting an authenticated canonical
            Store index location, including bundle-qualified directory names.

    Returns:
        The complete local model directory.

    Raises:
        FileNotFoundError: If no complete revision-matching directory exists.
    """
    if expected_card is not None:
        found = resolve_model_in_path(
            model_id,
            source_revision,
            artifact_root=artifact_root,
            expected_card=expected_card,
            include_store_index=True,
        )
    else:
        found = (
            resolve_model_in_path(model_id, source_revision)
            if artifact_root is None
            else resolve_model_in_path(
                model_id, source_revision, artifact_root=artifact_root
            )
        )
    if found is not None:
        return _apply_artifact_root(found, artifact_root)
    # A safetensors/MLX repo is identified by its config.json; a bare GGUF repo
    # (no config.json) is identified by a complete GGUF shard group on disk. Both
    # must be accepted here or a bare GGUF model that downloaded fine would fail
    # to load with FileNotFoundError (#327).
    default = SKULK_MODELS_DIR / model_id.normalize()
    default_load_root = (
        default / artifact_root if artifact_root is not None else default
    )
    if (
        default.is_dir()
        and default_load_root.is_dir()
        and _rooted_bundle_is_complete(default, default_load_root)
        and _source_revision_matches(default, source_revision)
        and _matches_requested_registry_card(default, expected_card)
    ):
        return _apply_artifact_root(default, artifact_root)
    # Fallback: check the default staging directory directly.
    # This covers cases where the staging path wasn't registered in
    # SKULK_MODELS_PATH (e.g., config not yet synced) but files exist.
    staging_fallback = Path.home() / ".skulk" / "staging" / model_id.normalize()
    staging_load_root = (
        staging_fallback / artifact_root
        if artifact_root is not None
        else staging_fallback
    )
    if (
        staging_fallback.is_dir()
        and staging_load_root.is_dir()
        and _rooted_bundle_is_complete(staging_fallback, staging_load_root)
        and _source_revision_matches(staging_fallback, source_revision)
        and _matches_requested_registry_card(staging_fallback, expected_card)
    ):
        return _apply_artifact_root(staging_fallback, artifact_root)
    raise FileNotFoundError(
        f"Model {model_id} not found on disk. "
        f"Checked SKULK_MODELS_PATH, {default}, and {staging_fallback}. "
        f"Ensure the model is downloaded before loading."
    )


async def resolve_model_path_for_repo(model_id: ModelId) -> Path:
    return (await ensure_models_dir()) / model_id.normalize()


async def ensure_models_dir() -> Path:
    await aios.makedirs(SKULK_MODELS_DIR, exist_ok=True)
    return SKULK_MODELS_DIR


async def delete_model(model_id: ModelId) -> bool:
    models_dir = await ensure_models_dir()
    model_dir = models_dir / model_id.normalize()
    cache_dir = models_dir / "caches" / model_id.normalize()

    deleted = False
    if await aios.path.exists(model_dir):
        await asyncio.to_thread(shutil.rmtree, model_dir, ignore_errors=False)
        deleted = True

    # Also clear cache
    if await aios.path.exists(cache_dir):
        await asyncio.to_thread(shutil.rmtree, cache_dir, ignore_errors=False)

    return deleted


async def seed_models(seed_dir: str | Path):
    """Move models from resources folder to SKULK_MODELS_DIR."""
    source_dir = Path(seed_dir)
    dest_dir = await ensure_models_dir()
    for path in source_dir.iterdir():
        if path.is_dir() and path.name.startswith("models--"):
            dest_path = dest_dir / path.name
            if await aios.path.exists(dest_path):
                logger.info("Skipping moving model to .cache directory")
            else:
                try:
                    await aios.rename(str(path), str(dest_path))
                except Exception:
                    logger.error(f"Error seeding model {path} to {dest_path}")
                    logger.error(traceback.format_exc())


def _scan_model_directory(
    model_dir: Path, recursive: bool = False
) -> list[FileListEntry] | None:
    """Scan a local model directory and build a file list.

    Requires at least one ``*.safetensors.index.json``.  Every weight file
    referenced by the index that is missing on disk gets ``size=None``.
    """
    index_files = list(model_dir.glob("**/*.safetensors.index.json"))
    if not index_files:
        return None

    entries_by_path: dict[str, FileListEntry] = {}

    if recursive:
        for dirpath, _, filenames in os.walk(model_dir):
            for filename in filenames:
                if filename.endswith(".partial"):
                    continue
                full_path = Path(dirpath) / filename
                rel_path = str(full_path.relative_to(model_dir))
                entries_by_path[rel_path] = FileListEntry(
                    type="file",
                    path=rel_path,
                    size=full_path.stat().st_size,
                )
    else:
        for item in model_dir.iterdir():
            if item.is_file() and not item.name.endswith(".partial"):
                entries_by_path[item.name] = FileListEntry(
                    type="file",
                    path=item.name,
                    size=item.stat().st_size,
                )

    # Add expected weight files from index that haven't been downloaded yet
    for index_file in index_files:
        try:
            index_data = ModelSafetensorsIndex.model_validate_json(
                index_file.read_text()
            )
            relative_dir = index_file.parent.relative_to(model_dir)
            for filename in set(index_data.weight_map.values()):
                rel_path = (
                    str(relative_dir / filename)
                    if relative_dir != Path(".")
                    else filename
                )
                if rel_path not in entries_by_path:
                    entries_by_path[rel_path] = FileListEntry(
                        type="file",
                        path=rel_path,
                        size=None,
                    )
        except Exception:
            continue

    return list(entries_by_path.values())


def directory_has_gguf_weights(model_dir: Path) -> bool:
    """True if the directory holds a llama.cpp GGUF weights file.

    Recognizes a staged GGUF model, which has no ``*.safetensors.index.json``
    (the completeness probe used for MLX/safetensors repos). Excludes ``mmproj*``
    multimodal projector files, which are not the LM weights. An in-progress
    download is named ``*.gguf.partial`` and is not matched here.

    For a **sharded** GGUF (``<base>-00001-of-000NN.gguf``) the llama.cpp runner
    opens the first shard and needs the rest beside it, so a directory counts as
    complete only when the whole shard group of the file the runner would load
    (the first sorted one, matching ``select_gguf_file``) is present; otherwise
    an interrupted stage that left only some shards would falsely look complete.
    """
    names = sorted(
        path.name
        for path in model_dir.glob("**/*.gguf")
        if "mmproj" not in path.name.lower()
    )
    if not names:
        return False
    shard_info = _gguf_shard_info(names[0])
    if shard_info is None:
        return True  # single-file quant present
    base, total = shard_info
    present = set(names)
    return all(
        f"{base}-{index:05d}-of-{total:05d}.gguf" in present
        for index in range(1, total + 1)
    )


def _gguf_shard_info(name: str) -> "tuple[str, int] | None":
    """Parse a GGUF shard filename into ``(base, total_shards)``, or ``None``.

    ``foo-00001-of-00003.gguf`` -> ``("foo", 3)``; ``foo.gguf`` -> ``None``. The
    base may contain dashes, so only the trailing three ``-`` tokens are split.
    """
    if not name.endswith(".gguf"):
        return None
    parts = name[: -len(".gguf")].rsplit("-", 3)
    if (
        len(parts) == 4
        and parts[1].isdigit()
        and parts[2] == "of"
        and parts[3].isdigit()
    ):
        return parts[0], int(parts[3])
    return None


def selected_gguf_group_complete(directory: Path, selected: str | None) -> bool:
    """Check the exact selected GGUF and all sibling shards, independently of other quants.

    Args:
        directory: Artifact installation root, before applying a loader root.
        selected: Card's repository-relative GGUF entrypoint, or None for a
            model without a GGUF selection.

    Returns:
        Whether the selected file and its complete split group exist safely.
        Another complete quant cannot mask missing files from this selection.
    """
    if not selected:
        return True
    relative = Path(selected)
    if relative.is_absolute() or ".." in relative.parts:
        return False
    chosen = directory.joinpath(*relative.parts)
    if not chosen.is_file():
        return False
    parts = chosen.stem.rsplit("-", 3)
    if not (
        len(parts) == 4
        and parts[1].isdigit()
        and parts[2] == "of"
        and parts[3].isdigit()
    ):
        return True
    base, index_token, _, total_token = parts
    return all(
        (
            chosen.parent / f"{base}-{index:0{len(index_token)}d}-of-{total_token}.gguf"
        ).is_file()
        for index in range(1, int(total_token) + 1)
    )


def is_model_directory_complete(model_dir: Path) -> bool:
    """Check if a model directory contains all required weight files."""
    # A bundle's installed manifest is the store-verified file list and
    # outranks the layout heuristics below: a truncated companion file the
    # safetensors index never mentions still makes the artifact incomplete.
    manifest_verdict = _installed_bundle_verdict(model_dir)
    if manifest_verdict is not None:
        return manifest_verdict
    file_list = _scan_model_directory(model_dir, recursive=True)
    if file_list is not None:
        # A safetensors index is present: completeness is governed entirely by it
        # (do NOT let a stray .gguf mask a partially-downloaded safetensors set).
        return all(f.size is not None for f in file_list)
    # No safetensors index -> this may be a GGUF repo; complete once its weights
    # (the full shard group) are present.
    if directory_has_gguf_weights(model_dir):
        return True
    return _legacy_manifest_verdict(model_dir)


def _rooted_bundle_is_complete(install_dir: Path, load_dir: Path) -> bool:
    """Completeness for an artifact whose loader root sits beneath its install root.

    The installed manifest at the install root is final when present (it
    covers files outside the loader root too); without one, the loader root
    is complete when it carries a config or GGUF weights.
    """
    verdict = _installed_bundle_verdict(install_dir)
    if verdict is not None:
        return verdict
    if (load_dir / "config.json").is_file() or directory_has_gguf_weights(load_dir):
        return True
    return _legacy_manifest_verdict(install_dir)


def _legacy_manifest_verdict(model_dir: Path) -> bool:
    """Completeness by a schema-1 installed manifest, for layouts nothing else reads.

    A direct Hugging Face download of a card without an artifact bundle (an
    mflux FLUX repository, for example: weights in per-component folders, no
    root ``config.json``, no safetensors index, no GGUF) writes a schema-1
    sidecar only after every file finished downloading, and that sidecar lists
    each file with its size. The layout probes cannot recognize such a
    repository, so without this the model never counts as present and never
    loads. It is consulted only after they find nothing, so it can only turn an
    unrecognized layout into a complete one, never override them.
    """
    # A safetensors index or GGUF weights mean a layout the probes do read;
    # their verdict stands, so an incomplete shard group is never masked here.
    if any(model_dir.glob("**/*.safetensors.index.json")) or any(
        model_dir.glob("**/*.gguf")
    ):
        return False
    record = _installed_bundle_record(model_dir, accept_legacy=True)
    if record is None or record.schema_version != 1:
        return False
    return _installed_bundle_verdict(model_dir, record=record) is True


_verified_detached_records: "VerifiedDetachedInstalledCardCache | None" = None


def _detached_record_cache() -> "VerifiedDetachedInstalledCardCache":
    """The process-lifetime cache of hash-verified detached installed records."""
    global _verified_detached_records  # noqa: PLW0603 - one cache per process
    if _verified_detached_records is None:
        from skulk.store.installed_cards import VerifiedDetachedInstalledCardCache

        _verified_detached_records = VerifiedDetachedInstalledCardCache()
    return _verified_detached_records


def _installed_bundle_record(
    model_dir: Path, *, accept_legacy: bool = False
) -> "InstalledCardRecord | None":
    """Read the retained bundle inventory without inventing repository members.

    Args:
        model_dir: Artifact root holding (or mapped to) the installed sidecar.
        accept_legacy: Also return a schema-1 record. Only the last-resort
            completeness fallback (``_legacy_manifest_verdict``) asks for one.
    """
    from skulk.store import installed_cards

    try:
        record = installed_cards.read_installed_card_with_fallback(
            model_dir,
            fallback_root=installed_cards.SKULK_INSTALLED_CARD_RECORDS_DIR,
            verified_detached_cache=_detached_record_cache(),
        )
    except (OSError, ValueError):
        return None
    accepted = {1, 2, 3} if accept_legacy else {2, 3}
    if record is None or record.schema_version not in accepted or not record.files:
        return None
    return record


def _installed_bundle_verdict(
    model_dir: Path, *, record: "InstalledCardRecord | None" = None
) -> bool | None:
    """Completeness by the installed bundle manifest, or ``None`` without one.

    A bundle-scoped artifact (a diffusion stack laid out by model folder, for
    example) carries neither a safetensors index nor GGUF weights, so the
    layout probes cannot see it. Its installed-card sidecar holds the file
    manifest the store verified when it registered the bytes, and that
    manifest is the completeness truth: every listed file present at its
    recorded size. A legacy sidecar without a manifest proves nothing here.
    """
    # Detached inventories still require their path-bound full hash pass;
    # the shared stat-invalidated cache avoids repeating it on every probe.
    record = record or _installed_bundle_record(model_dir)
    if record is None:
        return None
    # Same containment rule as verify_installed_file: a manifest entry must
    # resolve to a regular file beneath the artifact root, so an equal-sized
    # symlink pointing outside the artifact never reads as its bytes.
    resolved_root = model_dir.resolve()
    for entry in record.files:
        try:
            candidate = (resolved_root / entry.path).resolve()
            if (
                not candidate.is_relative_to(resolved_root)
                or not candidate.is_file()
                or candidate.stat().st_size != entry.size_bytes
            ):
                return False
        except OSError:
            return False
    return True


def _installed_bundle_covers_card(
    record: "InstalledCardRecord", model_dir: Path, card: ModelCard
) -> bool:
    """Bind local fallback to the requested repository, revision and selected files."""
    if (
        record.artifact_repository != str(card.artifact_repository)
        or card.source_revision is not None
        and record.artifact_revision != card.source_revision
        or not _source_revision_matches(model_dir, card.source_revision)
    ):
        return False
    requested: list[tuple[str, int, str | None]] = (
        [
            (entry.path, entry.size_bytes, entry.object_id)
            for entry in card.artifact_bundle.files
        ]
        if card.artifact_bundle is not None
        else []
    )
    identities: dict[str, str | None] = (
        {
            entry.path: entry.object_id
            for entry in record.model_card.artifact_bundle.files
        }
        if record.model_card.artifact_bundle is not None
        else {}
    )
    requested.extend(
        (entry.path, entry.size_bytes, entry.object_id)
        for entry in card.native_music_files_for_source(
            str(card.artifact_repository), card.source_revision
        )
    )
    identities.update(
        (entry.path, entry.object_id)
        for entry in record.model_card.native_music_files_for_source(
            record.artifact_repository, record.artifact_revision
        )
    )
    if card.image is not None:
        requested.extend(
            (entry.path, entry.size_bytes, entry.object_id)
            for entry in card.image.files_for_source(
                str(card.artifact_repository), card.source_revision or "main"
            )
        )
    if record.model_card.image is not None:
        identities.update(
            (entry.path, entry.object_id)
            for entry in record.model_card.image.files_for_source(
                record.artifact_repository, record.artifact_revision or "main"
            )
        )
    inventory = {entry.path: entry for entry in record.files}
    for path, size, object_id in requested:
        entry = inventory.get(path)
        if entry is None or entry.size_bytes != size:
            return False
        if object_id is None:
            continue
        if object_id.startswith("sha256:"):
            if object_id != "sha256:" + entry.sha256:
                return False
        elif identities.get(path) != object_id:
            return False
    return True


async def _build_file_list_from_local_directory(
    model_id: ModelId,
    recursive: bool = False,
    *,
    card: ModelCard | None = None,
    revision: str | None = None,
) -> list[FileListEntry] | None:
    """Build a file list from locally existing model files.

    Installed bundles are resolved from their verified manifest. Safetensors
    repos are otherwise resolved from their ``*.safetensors.index.json``. GGUF
    repos have no index, so when the scanner finds none we fall back to listing
    the files on disk directly, which lets a pre-staged GGUF serve when no
    cached HF file-list exists and the remote fetch would otherwise report
    ``not_started``.
    """
    model_dir = (await ensure_models_dir()) / model_id.normalize()
    if not await aios.path.exists(model_dir):
        return None

    # A tensor bundle need not carry an MLX shard index or a GGUF. Use the
    # same complete-manifest rule as path resolution before legacy layout
    # probes, so a missing bundle member cannot hide behind an old index.
    record = await asyncio.to_thread(_installed_bundle_record, model_dir)
    if record is not None:
        if not await asyncio.to_thread(
            _installed_bundle_verdict, model_dir, record=record
        ):
            return None
        if revision not in (None, "main") and record.artifact_revision != revision:
            return None
        if card is not None and not await asyncio.to_thread(
            _installed_bundle_covers_card, record, model_dir, card
        ):
            return None
        # A retained manifest proves only its members. Walking the directory
        # could admit a different selection or fail on an unrelated symlink.
        return [
            FileListEntry(type="file", path=entry.path, size=entry.size_bytes)
            for entry in record.files
            if recursive or "/" not in entry.path
        ]
    file_list = await asyncio.to_thread(_scan_model_directory, model_dir, recursive)
    if file_list:
        return file_list
    # No safetensors index: serve a complete GGUF directory from the local files.
    if await asyncio.to_thread(directory_has_gguf_weights, model_dir):
        return await asyncio.to_thread(_list_local_files, model_dir, recursive)
    return None


def _list_local_files(model_dir: Path, recursive: bool) -> list[FileListEntry]:
    """List on-disk files as FileListEntry (skipping ``.partial`` temporaries)."""
    entries: list[FileListEntry] = []
    if recursive:
        for dirpath, _, filenames in os.walk(model_dir):
            for filename in filenames:
                if filename.endswith(".partial"):
                    continue
                full_path = Path(dirpath) / filename
                entries.append(
                    FileListEntry(
                        type="file",
                        path=str(full_path.relative_to(model_dir)),
                        size=full_path.stat().st_size,
                    )
                )
    else:
        for item in model_dir.iterdir():
            if item.is_file() and not item.name.endswith(".partial"):
                entries.append(
                    FileListEntry(type="file", path=item.name, size=item.stat().st_size)
                )
    return entries


_fetched_file_lists_this_session: set[str] = set()


async def fetch_file_list_with_cache(
    model_id: ModelId,
    revision: str = "main",
    recursive: bool = False,
    skip_internet: bool = False,
    on_connection_lost: Callable[[], None] = lambda: None,
    *,
    local_model_id: ModelId | None = None,
    local_model_card: ModelCard | None = None,
) -> list[FileListEntry]:
    """Read an upstream listing, or a complete local inventory when unreachable.

    ``model_id`` and ``revision`` identify the upstream listing/cache. An
    explicit ``local_model_id`` identifies the installed alias directory when
    a card selects artifacts from a differently named upstream repository.
    ``local_model_card`` binds a retained inventory to the requested artifact
    revision, selected sizes and object identities before reporting availability.
    Neither local fallback downloads files or replaces source/card validation.
    """
    target_dir = (await ensure_models_dir()) / "caches" / model_id.normalize()
    await aios.makedirs(target_dir, exist_ok=True)
    cache_file = target_dir / f"{model_id.normalize()}--{revision}--file_list.json"
    cache_key = f"{model_id.normalize()}--{revision}"

    if cache_key in _fetched_file_lists_this_session and await aios.path.exists(
        cache_file
    ):
        async with aiofiles.open(cache_file, "r") as f:
            return TypeAdapter(list[FileListEntry]).validate_json(await f.read())

    if skip_internet:
        if await aios.path.exists(cache_file):
            async with aiofiles.open(cache_file, "r") as f:
                return TypeAdapter(list[FileListEntry]).validate_json(await f.read())
        local_file_list = await _build_file_list_from_local_directory(
            local_model_id or model_id,
            recursive,
            card=local_model_card,
            revision=revision,
        )
        if local_file_list is not None:
            logger.warning(
                f"No internet and no cached file list for {model_id} - using local file list"
            )
            return local_file_list
        raise FileNotFoundError(
            f"No internet connection and no cached file list for {model_id}"
        )

    try:
        file_list = await fetch_file_list_with_retry(
            model_id,
            revision,
            recursive=recursive,
            on_connection_lost=on_connection_lost,
        )
        async with aiofiles.open(cache_file, "w") as f:
            await f.write(
                TypeAdapter(list[FileListEntry]).dump_json(file_list).decode()
            )
        _fetched_file_lists_this_session.add(cache_key)
        return file_list
    except Exception as e:
        logger.opt(exception=e).warning(
            "Ran into exception when fetching file list from HF."
        )

        if await aios.path.exists(cache_file):
            logger.warning(
                f"No cached file list for {model_id} - using local file list"
            )
            async with aiofiles.open(cache_file, "r") as f:
                return TypeAdapter(list[FileListEntry]).validate_json(await f.read())
        local_file_list = await _build_file_list_from_local_directory(
            local_model_id or model_id,
            recursive,
            card=local_model_card,
            revision=revision,
        )
        if local_file_list is not None:
            logger.warning(
                f"Failed to fetch file list for {model_id} and no cache exists, "
            )
            return local_file_list
        raise FileNotFoundError(f"Failed to fetch file list for {model_id}: {e}") from e


async def fetch_file_list_with_retry(
    model_id: ModelId,
    revision: str = "main",
    path: str = "",
    recursive: bool = False,
    on_connection_lost: Callable[[], None] = lambda: None,
) -> list[FileListEntry]:
    n_attempts = 3
    for attempt in range(n_attempts):
        try:
            return await _fetch_file_list(model_id, revision, path, recursive)
        except HuggingFaceAuthenticationError:
            raise
        except Exception as e:
            on_connection_lost()
            if attempt == n_attempts - 1:
                raise e
            await asyncio.sleep(2.0**attempt)
    raise Exception(
        f"Failed to fetch file list for {model_id=} {revision=} {path=} {recursive=}"
    )


async def _fetch_file_list(
    model_id: ModelId, revision: str = "main", path: str = "", recursive: bool = False
) -> list[FileListEntry]:
    api_url = f"{get_hf_endpoint()}/api/models/{model_id}/tree/{revision}"
    url = f"{api_url}/{path}" if path else api_url

    headers = await get_download_headers()
    async with (
        create_http_session(timeout_profile="short") as session,
        session.get(url, headers=headers) as response,
    ):
        if response.status in [401, 403]:
            msg = await build_auth_error_message(response.status, model_id)
            raise HuggingFaceAuthenticationError(msg)
        elif response.status == 429:
            raise HuggingFaceRateLimitError(
                f"Couldn't download {model_id} because of HuggingFace rate limit."
            )
        elif response.status == 200:
            data_json = await response.text()
            data = TypeAdapter(list[FileListEntry]).validate_json(data_json)
            files: list[FileListEntry] = []
            for item in data:
                if item.type == "file":
                    files.append(FileListEntry.model_validate(item))
                elif item.type == "directory" and recursive:
                    subfiles = await _fetch_file_list(
                        model_id, revision, item.path, recursive
                    )
                    files.extend(subfiles)
            return files
        else:
            raise Exception(f"Failed to fetch file list: {response.status}")


async def get_download_headers() -> dict[str, str]:
    return {**(await get_auth_headers()), "Accept-Encoding": "identity"}


def create_http_session(
    auto_decompress: bool = False,
    timeout_profile: Literal["short", "long"] = "long",
) -> aiohttp.ClientSession:
    total_timeout: int | None
    if timeout_profile == "short":
        total_timeout = 30
        connect_timeout = 10
        sock_read_timeout = 30
        sock_connect_timeout = 10
    else:
        # No TOTAL cap on large file-body downloads: a fixed wall-clock total
        # timeout caps the download by elapsed time regardless of progress, so a
        # multi-GB GGUF that is downloading fine just fails partway through once
        # it outlasts the cap (a 17 GB model at ~7.5 MB/s hit the old 1800 s cap
        # at ~80%, surfacing as an empty-string TimeoutError). Progress is
        # instead policed by ``sock_read`` (per-read inactivity) and
        # ``sock_connect`` — a genuinely stalled connection still times out and
        # retries (which resume from the ``.partial``), but a slow-but-alive
        # transfer of any size completes.
        total_timeout = None
        connect_timeout = 60
        sock_read_timeout = 60
        sock_connect_timeout = 60

    ssl_context = ssl.create_default_context(
        cafile=os.getenv("SSL_CERT_FILE") or certifi.where()
    )
    connector = aiohttp.TCPConnector(ssl=ssl_context)

    return aiohttp.ClientSession(
        auto_decompress=auto_decompress,
        connector=connector,
        proxy=os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or None,
        timeout=aiohttp.ClientTimeout(
            total=total_timeout,
            connect=connect_timeout,
            sock_read=sock_read_timeout,
            sock_connect=sock_connect_timeout,
        ),
    )


async def calc_hash(path: Path, hash_type: Literal["sha1", "sha256"] = "sha1") -> str:
    hasher = hashlib.sha1() if hash_type == "sha1" else hashlib.sha256()
    if hash_type == "sha1":
        header = f"blob {(await aios.stat(path)).st_size}\0".encode()
        hasher.update(header)
    async with aiofiles.open(path, "rb") as f:
        while chunk := await f.read(8 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _file_metadata_length(value: str | None, url: str) -> int:
    """Distinguish an explicit empty object from absent or invalid HTTP metadata."""
    if value is None:
        raise ValueError(f"No content length for {url}")
    try:
        length = int(value)
    except ValueError:
        raise ValueError(f"Invalid content length for {url}") from None
    if length < 0:
        raise ValueError(f"Invalid content length for {url}")
    return length


async def file_meta(
    model_id: ModelId, revision: str, path: str, redirected_location: str | None = None
) -> tuple[int, str]:
    """Fetch an explicit nonnegative byte length and immutable object hash.

    Read HEAD metadata for the repository/revision/path, preferring Hub linked
    headers and following its relative redirect when needed. Zero is a valid
    declared object length. Missing/invalid size metadata and missing hashes
    fail before a caller can accept or download the selected object.
    """
    url = (
        urljoin(f"{get_hf_endpoint()}/{model_id}/resolve/{revision}/", path)
        if redirected_location is None
        else f"{get_hf_endpoint()}{redirected_location}"
    )
    headers = await get_download_headers()
    async with (
        create_http_session(timeout_profile="short") as session,
        session.head(url, headers=headers) as r,
    ):
        if r.status == 307:
            # On redirect, only trust Hugging Face's x-linked-* headers.
            x_linked_size = r.headers.get("x-linked-size")
            x_linked_etag = r.headers.get("x-linked-etag")
            if x_linked_size and x_linked_etag:
                content_length = _file_metadata_length(x_linked_size, url)
                etag = trim_etag(x_linked_etag)
                return content_length, etag
            # Otherwise, follow the redirect to get authoritative size/hash
            redirected_location = r.headers.get("location")
            return await file_meta(model_id, revision, path, redirected_location)
        if r.status in [401, 403]:
            msg = await build_auth_error_message(r.status, model_id)
            raise HuggingFaceAuthenticationError(msg)
        content_length = _file_metadata_length(
            r.headers.get("x-linked-size") or r.headers.get("content-length"), url
        )
        etag = r.headers.get("x-linked-etag") or r.headers.get("etag")
        assert etag is not None, f"No remote hash for {url}"
        etag = trim_etag(etag)
        return content_length, etag


async def range_read(
    model_id: ModelId, revision: str, path: str, start: int, length: int
) -> bytes:
    """Read a byte range ``[start, start + length)`` of a repo file over HTTP.

    Used to read a file's header (for example, a GGUF metadata block) without
    downloading the whole multi-gigabyte weights file. Reuses the download
    auth/SSL/proxy session and follows Hugging Face's ``resolve`` to CDN
    redirect (the CDN serves range requests, which the resumable downloader
    already depends on).

    Args:
        model_id: The Hugging Face repo id.
        revision: The git revision to read (for example, ``"main"``).
        path: The repo-relative file path.
        start: The first byte offset to read (0-based, inclusive).
        length: The number of bytes to read.

    Returns:
        The bytes the server returned for the range. This may be shorter than
        ``length`` when the range runs past the end of the file.

    Raises:
        HuggingFaceAuthenticationError: The repo requires auth the caller lacks.
        FileNotFoundError: The file does not exist in the repo at ``revision``.
    """
    url = urljoin(f"{get_hf_endpoint()}/{model_id}/resolve/{revision}/", path)
    headers = {
        **(await get_download_headers()),
        "Range": f"bytes={start}-{start + length - 1}",
    }
    async with (
        create_http_session(timeout_profile="short") as session,
        session.get(url, headers=headers) as r,
    ):
        if r.status in (401, 403):
            raise HuggingFaceAuthenticationError(
                await build_auth_error_message(r.status, model_id)
            )
        if r.status == 404:
            raise FileNotFoundError(f"File {path} not found in {model_id}@{revision}")
        # A range starting at/after EOF yields 416; surface it as an empty read
        # so callers see a clean end-of-file instead of an HTTP error.
        if r.status == 416:
            return b""
        r.raise_for_status()
        # Read at most ``length`` bytes from the body. With a 206 Partial Content
        # response this is the requested range; if the CDN ever ignored the
        # Range header (returning 200), capping the read still bounds memory to
        # the header window instead of pulling the whole weights file.
        if start and r.status != 206:
            raise ValueError("Model host ignored the requested byte range")
        body = bytearray()
        while len(body) < length:
            chunk = await r.content.read(length - len(body))
            if not chunk:
                break
            body.extend(chunk)
        return bytes(body)


async def download_file_with_retry(
    model_id: ModelId,
    revision: str,
    path: str,
    target_dir: Path,
    on_progress: Callable[[int, int, bool], None] = lambda _, __, ___: None,
    on_connection_lost: Callable[[], None] = lambda: None,
    skip_internet: bool = False,
    expected_size: int | None = None,
    expected_object_id: str | None = None,
) -> Path:
    """Download one immutable repository file with optional card assertions."""
    n_attempts = 3
    for attempt in range(n_attempts):
        try:
            return await _download_file(
                model_id,
                revision,
                path,
                target_dir,
                on_progress,
                skip_internet,
                expected_size,
                expected_object_id,
            )
        except HuggingFaceAuthenticationError:
            raise
        except FileNotFoundError:
            raise
        except HuggingFaceRateLimitError as e:
            if attempt == n_attempts - 1:
                raise e
            logger.error(
                f"Download error on attempt {attempt}/{n_attempts} for {model_id=} {revision=} {path=} {target_dir=}"
            )
            logger.error(traceback.format_exc())
            await asyncio.sleep(2.0**attempt)
        except Exception as e:
            if attempt == n_attempts - 1:
                on_connection_lost()
                raise e
            logger.error(
                f"Download error on attempt {attempt + 1}/{n_attempts} for {model_id=} {revision=} {path=} {target_dir=}"
            )
            logger.error(traceback.format_exc())
            await asyncio.sleep(2.0**attempt)
    raise Exception(
        f"Failed to download file {model_id=} {revision=} {path=} {target_dir=}"
    )


async def _download_file(
    model_id: ModelId,
    revision: str,
    path: str,
    target_dir: Path,
    on_progress: Callable[[int, int, bool], None] = lambda _, __, ___: None,
    skip_internet: bool = False,
    expected_size: int | None = None,
    expected_object_id: str | None = None,
) -> Path:
    """Download a file and reject metadata that disagrees with a signed bundle."""
    target_path = target_dir / path

    if await aios.path.exists(target_path):
        local_size = (await aios.stat(target_path)).st_size
        if skip_internet:
            if not await _cached_file_matches_pin(
                target_path, local_size, expected_size, expected_object_id
            ):
                raise ValueError(f"Cached file {path} object mismatch in offline mode")
            return target_path

        # Transport failure may use a complete cached file for offline operation.
        # A successful metadata lookup followed by a signed identity mismatch is
        # deterministic evidence that the cache is not the requested object and
        # must never be downgraded to an offline fallback.
        try:
            remote_size, remote_etag = await file_meta(model_id, revision, path)
        except Exception as e:
            # Different metadata algorithms cannot make a same-size local file
            # authoritative. Signed pins remain enforceable without the Hub.
            if not await _cached_file_matches_pin(
                target_path, local_size, expected_size, expected_object_id
            ):
                raise ValueError(
                    f"Cached file {path} object mismatch while remote metadata is unavailable"
                ) from e
            logger.debug(
                f"Could not verify {path} against remote (offline?): {e}, using local file"
            )
            return target_path
        _require_expected_remote_identity(
            path,
            remote_size,
            remote_etag,
            expected_size=expected_size,
            expected_object_id=expected_object_id,
        )
        if local_size != remote_size or not await _cached_file_matches_pin(
            target_path, local_size, expected_size, expected_object_id
        ):
            logger.info(f"File {path} size or pinned identity mismatch, re-downloading")
            await aios.remove(target_path)
        else:
            return target_path

    if skip_internet:
        raise FileNotFoundError(
            f"File {path} not found locally and cannot download in offline mode"
        )

    await aios.makedirs((target_dir / path).parent, exist_ok=True)
    length, etag = await file_meta(model_id, revision, path)
    check_signed_content = _require_expected_remote_identity(
        path,
        length,
        etag,
        expected_size=expected_size,
        expected_object_id=expected_object_id,
    )
    remote_hash = etag[:-5] if etag.endswith("-gzip") else etag
    partial_path = target_dir / f"{path}.partial"
    resume_byte_pos = (
        (await aios.stat(partial_path)).st_size
        if (await aios.path.exists(partial_path))
        else None
    )
    if resume_byte_pos != length:
        url = urljoin(f"{get_hf_endpoint()}/{model_id}/resolve/{revision}/", path)
        headers = await get_download_headers()
        if resume_byte_pos:
            headers["Range"] = f"bytes={resume_byte_pos}-"
        n_read = resume_byte_pos or 0
        async with (
            create_http_session(timeout_profile="long") as session,
            session.get(url, headers=headers) as r,
        ):
            if r.status == 404:
                raise FileNotFoundError(f"File not found: {url}")
            if r.status in [401, 403]:
                msg = await build_auth_error_message(r.status, model_id)
                raise HuggingFaceAuthenticationError(msg)
            assert r.status in [200, 206], (
                f"Failed to download {path} from {url}: {r.status}"
            )
            if resume_byte_pos and r.status == 200:
                # Some artifact hosts ignore Range and return the complete
                # object. Appending that response would temporarily consume
                # both the partial and full sizes, violate the capacity
                # preflight's partial-byte credit, and fail integrity after
                # the transfer. Restart this file in place instead.
                logger.warning(
                    f"Server ignored resume range for {path}; restarting download"
                )
                resume_byte_pos = None
                n_read = 0
            async with aiofiles.open(
                partial_path, "ab" if resume_byte_pos else "wb"
            ) as f:
                while chunk := await r.content.read(8 * 1024 * 1024):
                    n_read = n_read + (await f.write(chunk))
                    on_progress(n_read, length, False)

    final_hash = await calc_hash(
        partial_path, hash_type="sha256" if len(remote_hash) == 64 else "sha1"
    )
    integrity = final_hash == remote_hash
    if not integrity:
        try:
            await aios.remove(partial_path)
        except Exception as e:
            logger.error(f"Error removing partial file {partial_path}: {e}")
        raise Exception(
            f"Downloaded file {target_dir / path} has hash {final_hash} but remote hash is {remote_hash}"
        )
    # A regular Hub file has a Git blob ETag even when the signed manifest
    # identifies its raw SHA-256. Verify both identities before publication.
    # Same-algorithm pins already passed the metadata and payload hash checks,
    # so large LFS weights do not acquire a second full-file hashing pass.
    if check_signed_content and not await _cached_file_matches_pin(
        partial_path,
        (await aios.stat(partial_path)).st_size,
        expected_size,
        expected_object_id,
    ):
        await aios.remove(partial_path)
        raise ValueError(
            f"Downloaded file {path} does not match the signed artifact bundle identity"
        )
    await aios.rename(partial_path, target_dir / path)
    on_progress(length, length, True)
    return target_dir / path


async def _cached_file_matches_pin(
    path: Path, size: int, expected_size: int | None, expected_object_id: str | None
) -> bool:
    """Verify signed size and content identity before accepting cached bytes.

    Git blob identities include the length-prefixed object header; SHA-256
    identities cover raw content. Legacy unpinned files retain their existing
    offline behavior, without imposing a new full-file hash scan.
    """
    if expected_size is not None and size != expected_size:
        return False
    if expected_object_id is None:
        return True
    algorithm, separator, digest = expected_object_id.partition(":")
    if not separator or algorithm not in {"sha256", "git-sha1"}:
        raise ValueError("Cached file object mismatch: invalid immutable identity")
    return (
        await calc_hash(path, hash_type="sha256" if algorithm == "sha256" else "sha1")
        == digest
    )


def _require_expected_remote_identity(
    path: str,
    remote_size: int,
    remote_etag: str,
    *,
    expected_size: int | None,
    expected_object_id: str | None,
) -> bool:
    """Reject comparable mismatches and report when another content hash is needed.

    Hub ETags identify Git blobs or LFS SHA-256 objects. A signed raw SHA-256
    and a regular file's Git blob hash are distinct identities of the same
    bytes, so only matching algorithms can be compared before downloading.
    The caller must independently check the signed content identity when this
    returns true, in addition to verifying the Hub payload checksum.
    """

    if expected_size is not None and remote_size != expected_size:
        raise ValueError(
            f"Signed artifact bundle size mismatch for {path}: "
            f"expected {expected_size}, Hub reports {remote_size}"
        )
    if expected_object_id is None:
        return False
    expected_algorithm, separator, expected_digest = expected_object_id.partition(":")
    observed_digest = trim_etag(remote_etag.removesuffix("-gzip"))
    observed_algorithm = (
        "sha256"
        if len(observed_digest) == 64
        else "git-sha1"
        if len(observed_digest) == 40
        else None
    )
    expected_length = 64 if expected_algorithm == "sha256" else 40
    if (
        not separator
        or expected_algorithm not in {"sha256", "git-sha1"}
        or len(expected_digest) != expected_length
        or any(character not in "0123456789abcdef" for character in expected_digest)
        or observed_algorithm is None
        or any(character not in "0123456789abcdef" for character in observed_digest)
        or (
            expected_algorithm == observed_algorithm
            and observed_digest != expected_digest
        )
    ):
        raise ValueError(
            f"Signed artifact bundle object mismatch for {path}: "
            f"expected {expected_object_id}, Hub reports {observed_digest}"
        )
    return expected_algorithm != observed_algorithm


def calculate_repo_progress(
    shard: ShardMetadata,
    model_id: ModelId,
    revision: str,
    file_progress: dict[str, RepoFileDownloadProgress],
    all_start_time: float,
) -> RepoDownloadProgress:
    all_total = sum((p.total for p in file_progress.values()), Memory.from_bytes(0))
    all_downloaded = sum(
        (p.downloaded for p in file_progress.values()), Memory.from_bytes(0)
    )
    all_downloaded_this_session = sum(
        (p.downloaded_this_session for p in file_progress.values()),
        Memory.from_bytes(0),
    )
    elapsed_time = time.time() - all_start_time
    all_speed = (
        all_downloaded_this_session.in_bytes / elapsed_time if elapsed_time > 0 else 0
    )
    all_eta = (
        timedelta(seconds=(all_total - all_downloaded).in_bytes / all_speed)
        if all_speed > 0
        else timedelta(seconds=0)
    )
    status = (
        "complete"
        if all(p.status == "complete" for p in file_progress.values())
        else "in_progress"
        if any(p.status == "in_progress" for p in file_progress.values())
        else "not_started"
    )
    return RepoDownloadProgress(
        repo_id=model_id,
        repo_revision=revision,
        shard=shard,
        completed_files=len(
            [p for p in file_progress.values() if p.downloaded == p.total]
        ),
        total_files=len(file_progress),
        downloaded=all_downloaded,
        downloaded_this_session=all_downloaded_this_session,
        total=all_total,
        overall_speed=all_speed,
        overall_eta=all_eta,
        status=status,
        file_progress=file_progress,
    )


async def get_weight_map(model_id: ModelId, revision: str = "main") -> dict[str, str]:
    target_dir = (await ensure_models_dir()) / model_id.normalize()
    await aios.makedirs(target_dir, exist_ok=True)

    from huggingface_hub import (
        snapshot_download,  # pyright: ignore[reportUnknownVariableType]
    )

    index_files_dir = snapshot_download(
        repo_id=model_id,
        local_dir=target_dir,
        allow_patterns="*.safetensors.index.json",
    )

    index_files = list(Path(index_files_dir).glob("**/*.safetensors.index.json"))

    weight_map: dict[str, str] = {}

    for index_file in index_files:
        relative_dir = index_file.parent.relative_to(index_files_dir)

        async with aiofiles.open(index_file, "r") as f:
            index_data = ModelSafetensorsIndex.model_validate_json(await f.read())

            if relative_dir != Path("."):
                prefixed_weight_map = {
                    f"{relative_dir}/{key}": str(relative_dir / value)
                    for key, value in index_data.weight_map.items()
                }
                weight_map = weight_map | prefixed_weight_map
            else:
                weight_map = weight_map | index_data.weight_map

    return weight_map


async def resolve_allow_patterns(shard: ShardMetadata) -> list[str]:
    """Select download paths, refusing component layouts not yet supported."""
    bundle = shard.model_card.artifact_bundle
    native_files = shard.model_card.native_music_files_for_source(
        str(shard.model_card.artifact_repository), shard.model_card.source_revision
    )
    if native_files:
        return [item.path for item in native_files]
    if shard.model_card.image is not None:
        # Primary-repository companions belong to the base transaction; the
        # companion downloader handles only the other pinned repositories.
        paths = [item.path for item in bundle.files] if bundle is not None else []
        paths.extend(
            item.path
            for component in shard.model_card.image.components
            if component.repository == str(shard.model_card.artifact_repository)
            for item in component.files
        )
        return list(dict.fromkeys(paths))
    if bundle is not None:
        # A v2 signed card is an exact immutable file transaction. Broad config
        # or tokenizer globs would recreate the repository-wide ambiguity this
        # contract removes.
        return [item.path for item in bundle.files]
    # GGUF: the card pins the one quant to load (model_card.gguf_file), so fetch
    # only that shard group + config.json instead of every quant the repo hosts
    # (#332). Multi-quant repos otherwise download tens of GB of unused weights.
    gguf_file = shard.model_card.gguf_file
    if gguf_file:
        from skulk.shared.models.model_cards import gguf_allow_patterns

        projector_file = (
            shard.model_card.vision.projector_file
            if shard.model_card.vision is not None
            else None
        )
        patterns = [
            *gguf_allow_patterns(gguf_file, projector_file),
            "config.json",
        ]
        for draft_file in same_repo_served_draft_files(shard.model_card):
            # A draft contributes only its own shard group. Passing the base
            # card's projector pin prevents the legacy projector glob from
            # widening an otherwise exact served-vision download.
            patterns.extend(gguf_allow_patterns(draft_file, projector_file))
        return list(dict.fromkeys(patterns))
    # Non-GGUF (safetensors/MLX): 'Smart' downloads stay disabled because
    #  (i) we don't handle all kinds of files; (ii) no sticky sessions;
    #  (iii) tensor parallel requires all files.
    return ["*"]
    try:
        weight_map = await get_weight_map(str(shard.model_card.model_id))
        return get_allow_patterns(weight_map, shard)
    except Exception:
        logger.error(f"Error getting weight map for {shard.model_card.model_id=}")
        logger.error(traceback.format_exc())
        return ["*"]


def is_image_model(shard: ShardMetadata) -> bool:
    tasks = shard.model_card.tasks
    return ModelTask.TextToImage in tasks or ModelTask.ImageToImage in tasks


async def get_downloaded_size(path: Path) -> int:
    partial_path = path.with_suffix(path.suffix + ".partial")
    if await aios.path.exists(path):
        return (await aios.stat(path)).st_size
    if await aios.path.exists(partial_path):
        return (await aios.stat(partial_path)).st_size
    return 0


async def download_shard(
    shard: ShardMetadata,
    on_progress: Callable[[ShardMetadata, RepoDownloadProgress], Awaitable[None]],
    max_parallel_downloads: int = 8,
    skip_download: bool = False,
    skip_internet: bool = False,
    allow_patterns: list[str] | None = None,
    on_connection_lost: Callable[[], None] = lambda: None,
    capacity_preflight: DownloadCapacityPreflight | None = None,
    replacement_identity: str | None = None,
) -> tuple[Path, RepoDownloadProgress]:
    """Download or inspect selected shard bytes and return their progress.

    Unsupported artifact layouts raise before cache mutation or network access,
    including requests that supply explicit patterns or skip the transfer.
    """
    if not skip_download:
        require_remote_code_approval(shard.model_card)
        logger.debug(f"Downloading {shard.model_card.model_id=}")

    revision = shard.model_card.source_revision or "main"
    canonical_target_dir = await ensure_models_dir() / str(
        shard.model_card.model_id
    ).replace("/", "--")
    if not skip_download:
        await asyncio.to_thread(_recover_interrupted_model_swap, canonical_target_dir)
    resuming_staged_revision = (
        canonical_target_dir.exists()
        and _source_revision_staging_matches(
            canonical_target_dir, shard.model_card.source_revision
        )
    )
    replacing_generation = canonical_target_dir.exists() and (
        replacement_identity is not None
        or not (
            _source_revision_matches(
                canonical_target_dir,
                shard.model_card.source_revision,
            )
            or resuming_staged_revision
        )
    )
    target_dir = (
        _replacement_model_dir(
            canonical_target_dir,
            shard.model_card.source_revision,
            replacement_identity,
        )
        if replacing_generation
        else canonical_target_dir
    )
    if not skip_download:
        await aios.makedirs(target_dir, exist_ok=True)
        source_revision = shard.model_card.source_revision
        if source_revision is not None and not _source_revision_matches(
            target_dir, source_revision
        ):
            await asyncio.to_thread(
                _write_source_revision_staging_marker,
                target_dir,
                source_revision,
            )

    if not allow_patterns:
        allow_patterns = await resolve_allow_patterns(shard)

    if not skip_download:
        logger.debug(f"Downloading {shard.model_card.model_id=} with {allow_patterns=}")

    all_start_time = time.time()
    try:
        file_list = await fetch_file_list_with_cache(
            shard.model_card.artifact_repository,
            revision,
            recursive=True,
            skip_internet=skip_internet,
            on_connection_lost=on_connection_lost,
            local_model_id=shard.model_card.model_id,
            local_model_card=shard.model_card,
        )
    except FileNotFoundError:
        not_started_progress = RepoDownloadProgress(
            repo_id=str(shard.model_card.model_id),
            repo_revision=revision,
            shard=shard,
            completed_files=0,
            total_files=0,
            downloaded=Memory.from_bytes(0),
            downloaded_this_session=Memory.from_bytes(0),
            total=Memory.from_bytes(0),
            overall_speed=0.0,
            overall_eta=timedelta(0),
            status="not_started",
            file_progress={},
        )
        return canonical_target_dir, not_started_progress
    filtered_file_list = list(
        filter_repo_objects(
            file_list,
            allow_patterns=allow_patterns,
            ignore_patterns=[]
            if shard.model_card.artifact_bundle is not None
            or shard.model_card.image is not None
            or shard.model_card.native_music_artifact_sources()
            else ["original/*", "metal/*"],
            key=lambda x: x.path,
        )
    )
    bundle = shard.model_card.artifact_bundle
    expected_files = (
        {item.path: (item.size_bytes, item.object_id) for item in bundle.files}
        if bundle is not None
        else {}
    )
    expected_files.update(
        (item.path, (item.size_bytes, item.object_id))
        for item in shard.model_card.native_music_files_for_source(
            str(shard.model_card.artifact_repository), revision
        )
    )
    if shard.model_card.image is not None:
        # A primary bundle does not replace same-repository component sources.
        # Their exact manifest outranks the legacy MLX layout exclusions.
        for item in shard.model_card.image.files_for_source(
            str(shard.model_card.artifact_repository), revision
        ):
            previous = expected_files.get(item.path)
            if previous is not None and (
                previous[0] != item.size_bytes
                or (previous[1] is not None and previous[1] != item.object_id)
            ):
                raise ValueError(
                    f"Image component conflicts with artifact bundle: {item.path}"
                )
            expected_files[item.path] = (item.size_bytes, item.object_id)
    if expected_files:
        manifest_label = (
            "Image component"
            if shard.model_card.image is not None
            else "Signed artifact bundle"
        )
        listed_by_path = {item.path: item for item in filtered_file_list}
        exact_files: list[FileListEntry] = []
        for path, (size, _object_id) in expected_files.items():
            observed = listed_by_path.get(path)
            if observed is None:
                raise FileNotFoundError(f"{manifest_label} file is absent: {path}")
            if observed.size != size:
                raise ValueError(
                    f"{manifest_label} size mismatch for {path}: "
                    f"expected {size}, listing reports {observed.size}"
                )
            exact_files.append(observed)
        filtered_file_list = exact_files

    # For image models, skip root-level safetensors files since weights
    # are stored in component subdirectories (e.g., transformer/, vae/)
    if bundle is None and shard.model_card.image is None and is_image_model(shard):
        filtered_file_list = [
            f
            for f in filtered_file_list
            if "/" in f.path or not f.path.endswith(".safetensors")
        ]
    if not skip_download and not skip_internet and capacity_preflight is not None:
        await capacity_preflight(target_dir, filtered_file_list)
    file_progress: dict[str, RepoFileDownloadProgress] = {}

    def update_file_progress(
        file: FileListEntry, curr_bytes: int, total_bytes: int, is_renamed: bool
    ) -> None:
        previous_progress = file_progress.get(file.path)

        # Detect re-download: curr_bytes < previous downloaded means file was deleted and restarted
        is_redownload = (
            previous_progress is not None
            and curr_bytes < previous_progress.downloaded.in_bytes
        )

        if is_redownload or previous_progress is None:
            # Fresh download or re-download: reset tracking
            start_time = time.time()
            downloaded_this_session = curr_bytes
        else:
            # Continuing download: accumulate
            start_time = previous_progress.start_time
            downloaded_this_session = (
                previous_progress.downloaded_this_session.in_bytes
                + (curr_bytes - previous_progress.downloaded.in_bytes)
            )

        speed = (
            downloaded_this_session / (time.time() - start_time)
            if time.time() - start_time > 0
            else 0
        )
        eta = (
            timedelta(seconds=(total_bytes - curr_bytes) / speed)
            if speed > 0
            else timedelta(seconds=0)
        )
        file_progress[file.path] = RepoFileDownloadProgress(
            repo_id=shard.model_card.model_id,
            repo_revision=revision,
            file_path=file.path,
            downloaded=Memory.from_bytes(curr_bytes),
            downloaded_this_session=Memory.from_bytes(downloaded_this_session),
            total=Memory.from_bytes(total_bytes),
            speed=speed,
            eta=eta,
            status="complete"
            if curr_bytes == total_bytes and is_renamed
            else "in_progress",
            start_time=start_time,
        )

    for file in filtered_file_list:
        downloaded_bytes = await get_downloaded_size(target_dir / file.path)
        final_file_exists = await aios.path.exists(target_dir / file.path)
        file_progress[file.path] = RepoFileDownloadProgress(
            repo_id=shard.model_card.model_id,
            repo_revision=revision,
            file_path=file.path,
            downloaded=Memory.from_bytes(downloaded_bytes),
            downloaded_this_session=Memory.from_bytes(0),
            total=Memory.from_bytes(file.size or 0),
            speed=0,
            eta=timedelta(0),
            status="complete"
            if final_file_exists and downloaded_bytes == file.size
            else "not_started",
            start_time=time.time(),
        )

    semaphore = asyncio.Semaphore(max_parallel_downloads)
    pending_progress: dict[str, tuple[FileListEntry, int, int, bool]] = {}
    progress_ready = asyncio.Event()
    progress_stopping = False

    async def emit_progress() -> None:
        """Serialize callbacks while coalescing each file to its latest value."""

        while True:
            await progress_ready.wait()
            progress_ready.clear()
            if pending_progress:
                updates = tuple(pending_progress.values())
                pending_progress.clear()
                for file, curr_bytes, total_bytes, is_renamed in updates:
                    update_file_progress(file, curr_bytes, total_bytes, is_renamed)
                await on_progress(
                    shard,
                    calculate_repo_progress(
                        shard,
                        shard.model_card.model_id,
                        revision,
                        file_progress,
                        all_start_time,
                    ),
                )
            if progress_stopping and not pending_progress:
                return

    progress_task = asyncio.create_task(emit_progress())

    def schedule_progress(
        file: FileListEntry, curr_bytes: int, total_bytes: int, is_renamed: bool
    ) -> None:
        # The downloader calls this once per 8 MB chunk and cannot await. Keep
        # one latest update per file and one emitter task instead of spawning an
        # unbounded task per chunk. The emitter is drained before the terminal
        # repository snapshot, so stale callbacks cannot follow completion.
        pending_progress[file.path] = (file, curr_bytes, total_bytes, is_renamed)
        progress_ready.set()

    async def download_with_semaphore(file: FileListEntry) -> None:
        async with semaphore:

            def progress(curr_bytes: int, total_bytes: int, is_renamed: bool) -> None:
                schedule_progress(file, curr_bytes, total_bytes, is_renamed)

            if not expected_files:
                await download_file_with_retry(
                    shard.model_card.artifact_repository,
                    revision,
                    file.path,
                    target_dir,
                    progress,
                    on_connection_lost=on_connection_lost,
                    skip_internet=skip_internet,
                )
                return
            expected_size, expected_object_id = expected_files[file.path]
            await download_file_with_retry(
                shard.model_card.artifact_repository,
                revision,
                file.path,
                target_dir,
                progress,
                on_connection_lost=on_connection_lost,
                skip_internet=skip_internet,
                expected_size=expected_size,
                expected_object_id=expected_object_id,
            )

    download_cancelled = False
    try:
        if not skip_download:
            await asyncio.gather(
                *[download_with_semaphore(file) for file in filtered_file_list]
            )
    except asyncio.CancelledError:
        download_cancelled = True
        raise
    finally:
        if download_cancelled:
            # Cancellation must not wait on a slow status consumer. Cancelling
            # the one owned emitter also guarantees that no orphan callback can
            # publish stale progress after the coordinator reports cancellation.
            progress_task.cancel()
            with suppress(asyncio.CancelledError):
                await progress_task
        else:
            progress_stopping = True
            progress_ready.set()
            try:
                await progress_task
            except asyncio.CancelledError:
                # Cancelled while draining the emitter: cancel and await it so no
                # orphaned emitter can publish stale progress after we unwind,
                # preserving the same no-stale-callback guarantee as the
                # cancelled branch above.
                progress_task.cancel()
                with suppress(asyncio.CancelledError):
                    await progress_task
                raise
    final_repo_progress = calculate_repo_progress(
        shard, shard.model_card.model_id, revision, file_progress, all_start_time
    )
    if (
        skip_download
        and (replacing_generation or resuming_staged_revision)
        and final_repo_progress.status == "complete"
    ):
        # All replacement bytes may have landed before a restart, but they are
        # not loadable until the normal ensure path validates and atomically
        # installs the replacement at the canonical cache path.
        final_repo_progress = final_repo_progress.model_copy(
            update={"status": "in_progress"}
        )
    if not skip_download:
        await asyncio.to_thread(
            write_source_revision_marker,
            target_dir,
            shard.model_card.source_revision,
        )
        if replacing_generation:
            await asyncio.to_thread(
                _commit_replacement_model_dir, target_dir, canonical_target_dir
            )
            target_dir = canonical_target_dir
    await on_progress(shard, final_repo_progress)
    if gguf := next((f for f in filtered_file_list if f.path.endswith(".gguf")), None):
        return target_dir / gguf.path, final_repo_progress
    else:
        return target_dir, final_repo_progress
