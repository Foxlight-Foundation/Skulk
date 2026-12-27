"""Read-only Sovereign Library admission for an already authorized local owner."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import struct
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from foxlight_model_preservation import safefs
from foxlight_model_preservation.archives import verify_archive_manifest
from foxlight_model_preservation.local_host.selection import NOTICE, NOTICE_PATH
from foxlight_model_preservation.local_host.skulk_link import Selection, selection
from foxlight_model_preservation.models import (
    Manifest,
    ManifestMember,
    PreservationError,
    TrustProfile,
)
from foxlight_model_preservation.signing import digest
from foxlight_model_preservation.storage import (
    copy_exact,
    directory,
    manifest_path,
    object_path,
    open_file,
    parent_directory,
    read_metadata,
)

from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    authorized_model_card_digest,
    get_card,
    get_current_registry_card,
    get_custom_card_storage_collision,
    gguf_shard_group,
)
from skulk.shared.types.common import ModelId
from skulk.store.installed_cards import (
    InstalledArtifactRole,
    InstalledCardRecord,
    InstalledFileManifestEntry,
    model_card_artifact_format,
    read_installed_card,
    verify_installed_card,
)
from skulk.store.library_source import LibraryArtifactOffer
from skulk.store.model_store import ModelStore, has_gguf_projector
from skulk.store.preservation import (
    inspect_registry_evidence,
    inspect_verified_manifest,
)
from skulk.store.preservation_closure import (
    RecoveryMember,
    bundled_mlx_vision,
    map_recovery_members,
)
from skulk.store.preservation_pmf import read_capture, verify_capture
from skulk.store.staging_eviction import MINIMUM_STAGING_FREE_DISK_BYTES

_SMALL_FILE_SUFFIXES = frozenset(
    {".json", ".model", ".txt", ".tiktoken", ".jinja", ".jinja2", ".vocab", ".bpe"}
)


@dataclass(frozen=True)
class LibraryCopy:
    """Owner-resolved local storage and capture keys. Never accepted from a view."""

    store: Path
    trust: TrustProfile
    identity: Selection
    home: Path | None = None


@dataclass(frozen=True)
class LibraryModel:
    """One exact runtime candidate selected by Skulk's existing recovery policy."""

    identity: Selection
    card: ModelCard
    card_id: str
    placement_id: str
    source: Path
    owner_copy: LibraryCopy | None = None
    files: tuple[tuple[str, int, str], ...] = ()
    closure: tuple[RecoveryMember, ...] = ()


def _bundled_vision(card: ModelCard) -> bool:
    """Only local data for built-in loaders, never a processor fetched at launch."""
    if bundled_mlx_vision(card):
        return True
    vision, bundle, weights = card.vision, card.artifact_bundle, card.gguf_file
    if (
        not card.source_revision
        or vision is None
        or vision.processor_repo is not None
        or vision.processor_revision is not None
        or vision.weights_repo not in (None, card.artifact_repository)
        or vision.weights_revision not in (None, card.source_revision)
        or not vision.projector_file
        or not has_gguf_projector([vision.projector_file])
        or not weights
        or not weights.endswith(".gguf")
        or has_gguf_projector([weights])
        or bundle is None
        or bundle.root
        or not card.placement.compatible_backends
        or any(
            not tag.startswith(("llama_cpp-", "llama_server-"))
            for tag in card.placement.compatible_backends
        )
    ):
        return False
    ggufs = {f.path: f for f in bundle.files if f.path.lower().endswith(".gguf")}
    projector = ggufs.get(vision.projector_file)
    # A draft model published beside the weights is one more verified data file.
    runtime = card.runtime
    draft = (
        {runtime.served_spec_draft_file}
        if runtime is not None
        and runtime.served_spec_draft_file
        and runtime.served_spec_draft_repo in (None, card.artifact_repository)
        and runtime.served_spec_draft_revision in (None, card.source_revision)
        else set[str]()
    )
    # Both loaders must resolve the same selection. _owner_model additionally
    # matches each digest and size with the signed capture before offering it.
    return (
        weights in ggufs
        and projector is not None
        and projector.size_bytes == vision.projector_size
        and frozenset(ggufs)
        == gguf_shard_group(weights, [(f.path, f.size_bytes) for f in ggufs.values()])
        | {vision.projector_file}
        | draft
        and all(
            f.size_bytes > 0 and (f.object_id or "").startswith("sha256:")
            for f in ggufs.values()
        )
    )


def placement_identity(card: ModelCard) -> str | None:
    """Keep operator authority separate from published registry identities.

    A signed card is answerable for the code in its exact files, for a saved copy
    as much as for a download. Nobody has vouched for the code in an owner's copy.
    """
    if card.qualification_only or (card.is_custom and card.trust_remote_code):
        return None
    # A pinned GGUF projector is data read by the engine itself, so a signed card
    # needs no more permission for it than for its weights.
    if card.vision is not None and not _bundled_vision(card):
        return None
    if card.is_custom:
        if (
            card.registry_card_id
            or card.registry_provenance
            or card.registry_snapshot_id
        ):
            return None
        return "owner:" + authorized_model_card_digest(card)
    return card.registry_card_id


def owner_current(copy: LibraryCopy) -> bool:
    """A received signature alone never authorizes an owner start."""
    from foxlight_model_preservation.local_host.owner import Journal

    from skulk.utils.runtime_files import is_private_directory, read_private

    home = copy.home
    if home is None or not is_private_directory(home):
        return False
    try:
        trust = TrustProfile.model_validate_json(
            read_private(home / "capture-trust.json")
        )
        if trust != copy.trust:
            return False
        journal = Journal.model_validate_json(
            read_private(home / "journal.json", 8 * 1024 * 1024)
        )
        return any(
            item.copy_id == copy.identity.copy_id
            and item.manifest_id == copy.identity.manifest_id
            and item.trust == trust
            for item in journal.copies
        )
    except (OSError, ValueError):
        return False


def _companion_files(item: RecoveryMember) -> dict[str, tuple[int, str]]:
    """Select only data for the reviewed text companion at its pinned revision."""
    member = item.member
    if (
        member.dependencies
        or member.retained_card is not None
        or not member.origin_revision
    ):
        raise PreservationError("explicit_admission_required")
    files = {f.path: (f.size, f.sha256) for f in member.files}
    if NOTICE_PATH in files and files.pop(NOTICE_PATH) != (len(NOTICE), digest(NOTICE)):
        raise PreservationError("selection_changed")
    paths = set(files)
    if item.role == "mtp_sidecar":
        valid = "mtp.safetensors" in paths and paths <= {
            "mtp.safetensors",
            "config.json",
        }
    elif item.role == "served_draft":
        valid = bool(
            item.selection.gguf_file
            and item.selection.gguf_file in paths
            and all(name.endswith(".gguf") for name in paths)
        )
    elif item.role == "assistant":
        valid = (
            "config.json" in paths
            and any(name.endswith(".safetensors") for name in paths)
            and all(name.endswith((".json", ".safetensors")) for name in paths)
        )
    else:
        valid = False
    if not valid:
        raise PreservationError("explicit_admission_required")
    return files


def _require_local_companions(card: ModelCard, paths: set[str]) -> None:
    """Refuse a card that names a file of its own repository the copy lacks.

    An unselected sibling must never trigger a new fetch at launch.
    """
    runtime, repository = card.runtime, str(card.artifact_repository)
    if runtime and (
        (
            runtime.mtp_heads
            and runtime.mtp_sidecar_repo == repository
            and "mtp.safetensors" not in paths
        )
        or (
            runtime.served_spec_draft_repo == repository
            and runtime.served_spec_draft_file not in paths
        )
    ):
        raise PreservationError("selection_changed")


def _owner_model(
    copy: LibraryCopy, manifest: Manifest, card: ModelCard
) -> LibraryModel:
    """Admit only the exact local generation bundle. Leave notices and extras behind."""
    key = placement_identity(card)
    closure = map_recovery_members(manifest, card)
    member = closure[0].member
    bundle = card.artifact_bundle
    if (
        not owner_current(copy)
        or len(manifest.members) != len(closure)
        or set(member.dependencies) != {c.member.member_id for c in closure[1:]}
        or member.format not in {"mlx", "gguf", "safetensors"}
        or (
            card.vision is not None
            and member.format != ("gguf" if card.gguf_file else "mlx")
        )
        or (
            member.format == "safetensors"
            and model_card_artifact_format(card) != "safetensors"
        )
        or card.tasks != [ModelTask.TextGeneration]
        or card.components is not None
        or not card.is_custom
        or key is None
        or bundle is None
        or member.artifact_identity != bundle.bundle_id
        or member.loader_root != bundle.root
        or member.origin_repository != str(card.artifact_repository)
        or member.origin_revision != card.source_revision
    ):
        raise PreservationError("explicit_admission_required")
    for companion in closure[1:]:
        _companion_files(companion)
    captured = {item.path: item for item in member.files}
    notice = captured.get(NOTICE_PATH)
    if notice is None or notice.size != len(NOTICE) or notice.sha256 != digest(NOTICE):
        raise PreservationError("explicit_admission_required")
    files: list[tuple[str, int, str]] = []
    weight = ".gguf" if member.format == "gguf" else ".safetensors"
    for item in bundle.files:
        source = captured.get(item.path)
        oid = item.object_id or ""
        suffix = Path(item.path).suffix.lower()
        if (
            source is None
            or source.size != item.size_bytes
            or item.path == NOTICE_PATH
            or suffix
            not in {weight, *_SMALL_FILE_SUFFIXES}
            or (
                oid != "sha256:" + source.sha256
                and (suffix == weight or not oid.startswith("git-sha1:"))
            )
        ):
            raise PreservationError("selection_changed")
        files.append((source.path, source.size, source.sha256))
    if not any(path.lower().endswith(weight) for path, _, _ in files):
        raise PreservationError("selection_changed")
    _require_local_companions(card, {path for path, _, _ in files})
    # Validate the original signed selection first. Never replace a catalog
    # card or infer registry trust from a matching repository and revision.
    # Only the local launch name changes. Preserve the original artifact source.
    alias = ModelId(
        f"sovereign/{card.model_id.short()[:80]}-{key.removeprefix('owner:')[:20]}"
    )
    existing = get_card(card.model_id)
    renamed = card.model_copy(
        update={"source_repository": card.artifact_repository, "model_id": alias}
    )
    prior = get_card(alias)
    # Keep using a previously approved alias across catalog changes, but
    # never choose it just because a different card happens to occupy it.
    if (
        get_current_registry_card(card.model_id) is not None
        or (existing is not None and not existing.is_custom)
        or (
            prior is not None
            and prior.model_id == alias
            and placement_identity(prior) == placement_identity(renamed)
        )
    ):
        card = renamed
        key = placement_identity(card)
        if key is None:
            raise PreservationError("selection_changed")
    return LibraryModel(
        copy.identity,
        card,
        key.removeprefix("owner:"),
        key,
        copy.store,
        copy,
        tuple(files),
        closure if len(closure) > 1 else (),
    )


def _matches(record: InstalledCardRecord, model: LibraryModel) -> bool:
    if record.artifact_role != "base":
        return False
    if model.owner_copy:
        return (
            record.verification == "custom"
            and placement_identity(record.model_card) == model.placement_id
            and sorted((f.path, f.size_bytes, f.sha256) for f in record.files)
            == sorted(model.files)
        )
    return (
        record.verification == "registry_verified"
        and record.installed_identity == model.placement_id
        and record.model_card.registry_card_id == model.placement_id
    )


def _git_files(member: ManifestMember, card: ModelCard) -> set[str]:
    """Small signed files named by Git object ID, which staging checks byte for byte.

    Only known configuration, tokenizer, Python and documentation files qualify.
    Every weight format needs a SHA-256 identity.
    """
    bundle = card.artifact_bundle
    if bundle is None or member.format not in {"mlx", "gguf", "safetensors"}:
        return set()
    return {
        item.path
        for item in bundle.files
        if (item.object_id or "").startswith("git-sha1:")
        and (
            Path(item.path).suffix.lower() in {".py", ".md", *_SMALL_FILE_SUFFIXES}
            or Path(item.path).name in {"LICENSE", ".gitattributes"}
        )
    }


def check_git_blobs(folder: Path, card: ModelCard) -> None:
    """Verify small source files against their original Hub object IDs too."""
    assert card.artifact_bundle is not None
    with directory(folder) as root:
        for item in card.artifact_bundle.files:
            if not item.object_id or not item.object_id.startswith("git-sha1:"):
                continue
            value = hashlib.sha1(
                f"blob {item.size_bytes}\0".encode(), usedforsecurity=False
            )
            with open_file(root, item.path) as stream:
                while data := stream.read(1024 * 1024):
                    value.update(data)
            if item.object_id != "git-sha1:" + value.hexdigest():
                raise PreservationError("selection_changed")


def inspect_copy(copy: LibraryCopy, *, verify_files: bool) -> LibraryModel:
    """Check a signed capture and its entire loader layout without installing it.

    Browse verifies metadata only. A placement must repeat this with verify_files
    and enforce the normal current model, engine and resource checks separately.
    Never elevate historical evidence or implicit repository-code permissions.
    """
    expected = copy.identity
    with directory(copy.store) as root:
        archive = verify_archive_manifest(
            read_metadata(root, manifest_path(expected.manifest_id)),
            copy.trust,
            expected.manifest_id,
        )
        if selection(expected.copy_id, expected.manifest_id, archive) != expected:
            raise PreservationError("selection_changed")
        manifest = read_capture(root, expected.manifest_id, copy.trust)
    admission = manifest
    from skulk.store.sovereign_legacy import (
        lacks_engines,
        project_missing_engines,
        project_owner_capture,
    )

    # Ask the copy first: checking the owner's receipt reads the whole journal.
    only = manifest.members[0] if len(manifest.members) == 1 else None
    if (
        only is not None
        and (only.retained_card is None or lacks_engines(only))
        and owner_current(copy)
    ):
        unreadable = (
            TypeError,
            LookupError,
            OverflowError,
            RecursionError,
            struct.error,
        )
        if only.retained_card is None:
            try:
                admission = project_owner_capture(copy.store, manifest)
            except unreadable as error:
                raise PreservationError("explicit_admission_required") from error
        else:
            # A copy that still cannot be placed keeps its signed card, and with
            # it the ordinary explanation that no machine can run it.
            with contextlib.suppress(ValueError, OSError, *unreadable):
                admission = project_missing_engines(copy.store, manifest) or manifest
    # Registry timestamps expire within days, and a saved copy has to outlive
    # them. Every signature and hash in the retained proof is still checked. Age
    # is not, because ``admitted`` separately requires the exact card the
    # catalog signs today, which a withdrawn or replaced card can never match.
    report, card = inspect_verified_manifest(
        admission, expected.manifest_id, "historical"
    )
    root_member = next(
        m for m in manifest.members if m.member_id == manifest.root_member
    )
    # Generic recovery treats all vision processors as executable. Only the
    # built-in MLX processor or a pinned GGUF projector needs no repository code.
    if report.publication == "owner-only" and (
        not report.requires_code_permission or _bundled_vision(card)
    ):
        model = _owner_model(copy, admission, card)
        if (
            verify_files
            and verify_capture(copy.store, expected.manifest_id, copy.trust) != manifest
        ):
            raise PreservationError("selection_changed")
        return model
    # The signed card already covers the code in its own files, and most models
    # marked as bringing code have none. A picture processor is different: unless
    # it is a pinned GGUF projector, the engine would look it up online.
    if report.publication != "registry-historical" or (
        card.vision is not None
        and (card.gguf_file is None or not _bundled_vision(card))
    ):
        raise PreservationError("explicit_admission_required")
    if report.file_coverage != "complete-sha256" or len(report.members) > 1:
        # Sovereign adds its own capture notice alongside registry payloads.
        # Accept only that exact text as extra metadata. Never pass the file or
        # the owner-projected card to the loader. The runtime must independently
        # resolve and authorize the current registry card by immutable ID.
        evidence = inspect_registry_evidence(root_member, mode="historical")
        if (
            len(manifest.members) != 1
            or set(evidence.unbound_paths) != {NOTICE_PATH, *_git_files(root_member, card)}
            or not any(
                f.path == NOTICE_PATH
                and f.size == len(NOTICE)
                and f.sha256 == digest(NOTICE)
                for f in root_member.files
            )
        ):
            raise PreservationError("explicit_admission_required")
    if card.artifact_bundle is None:
        raise PreservationError("explicit_admission_required")
    captured = {item.path: item for item in root_member.files}
    files = tuple(
        (item.path, item.size_bytes, captured[item.path].sha256)
        for item in card.artifact_bundle.files
    )
    _require_local_companions(card, {path for path, _, _ in files})
    if (
        verify_files
        and verify_capture(copy.store, expected.manifest_id, copy.trust) != manifest
    ):
        raise PreservationError("selection_changed")
    # Registry IDs include a type prefix. The v1 handoff carries 32-byte digests.
    identity = digest(b"sovereign.skulk.card.v1\x00" + report.card_id.encode())
    return LibraryModel(
        expected, card, identity, report.card_id, copy.store, files=files
    )


@dataclass(frozen=True)
class StoredArtifact:
    """What Model Store holds for one alias. ``folder`` is known on its host only."""

    record: InstalledCardRecord | None
    folder: Path | None = None


StoreLookup = Callable[[str], StoredArtifact | None]
"""Read one alias of the cluster's Model Store, or ``None`` when it is free."""


def local_store_lookup(store: ModelStore) -> StoreLookup:
    """Read the store this machine hosts, including entries on a missing drive."""

    def lookup(alias: str) -> StoredArtifact | None:
        folder = store.get_store_path(alias)
        if folder is not None:
            return StoredArtifact(read_installed_card(folder), folder)
        return StoredArtifact(None) if store.is_registered(alias) else None

    return lookup


def store_registry_lookup(entries: Iterable[Mapping[str, object]]) -> StoreLookup:
    """Read the store another machine hosts from its published registry."""
    known: dict[str, StoredArtifact] = {}
    for entry in entries:
        alias = entry.get("model_id")
        if not isinstance(alias, str):
            continue
        raw = entry.get("installed_card")
        try:
            record = (
                InstalledCardRecord.model_validate(raw, strict=False)
                if isinstance(raw, dict)
                else None
            )
        except ValueError:
            record = None
        known[alias] = StoredArtifact(record)
    return known.get


def _companions_match(lookup: StoreLookup, model: LibraryModel) -> bool:
    """Never mix a stored companion of another version into this copy."""
    for item in model.closure[1:]:
        stored = lookup(item.model_id)
        if stored is None:
            continue
        record = stored.record
        if (
            record is None
            or record.artifact_role != item.role
            or record.artifact_revision != item.member.origin_revision
            or record.artifact_repository != item.member.origin_repository
            or {f.path: (f.size_bytes, f.sha256) for f in record.files}
            != _companion_files(item)
        ):
            return False
    return True


def admitted(model: LibraryModel) -> bool:
    """Whether this cluster's catalog lets this exact copy use its alias."""
    current = get_current_registry_card(model.card.model_id)
    if model.owner_copy:
        existing = get_card(model.card.model_id)
        return (
            current is None
            and get_custom_card_storage_collision(model.card.model_id) is None
            and (existing is None or placement_identity(existing) == model.placement_id)
        )
    return (
        current is not None
        and not current.is_custom
        and placement_identity(current) == model.placement_id
        and current.artifact_bundle is not None
        and current.artifact_bundle == model.card.artifact_bundle
    )


def approved(model: LibraryModel) -> bool:
    """Whether the cluster already carries this copy's exact approved card."""
    if not admitted(model):
        return False
    if model.owner_copy is None:
        return True
    existing = get_card(model.card.model_id)
    return existing is not None and placement_identity(existing) == model.placement_id


def eligible(lookup: StoreLookup, model: LibraryModel) -> bool:
    """Require an admitted card and no different model stored under its alias."""
    if not admitted(model) or not _companions_match(lookup, model):
        return False
    stored = lookup(str(model.card.model_id))
    if stored is None:
        return True
    return (
        stored.record is not None
        and _matches(stored.record, model)
        and (
            stored.folder is None or verify_installed_card(stored.folder, stored.record)
        )
    )


def library_offers(model: LibraryModel) -> dict[str, LibraryArtifactOffer]:
    """Describe the exact files a copy provides for itself and its companions.

    Raises:
        PreservationError: When a selected file has no content digest.
    """
    card = model.card
    bundle = card.artifact_bundle
    if bundle is None or card.source_revision is None:
        raise PreservationError("explicit_admission_required")
    files = {path: (size, sha) for path, size, sha in model.files}
    if set(files) != {item.path for item in bundle.files}:
        raise PreservationError("selection_changed")
    alias = str(card.model_id)
    offers = {
        alias: _offer(
            alias,
            "base",
            str(card.artifact_repository),
            card.source_revision,
            model_card_artifact_format(card),
            card.gguf_file,
            files,
        )
    }
    for item in model.closure[1:]:
        member = item.member
        offers[item.model_id] = _offer(
            item.model_id,
            item.role,
            member.origin_repository,
            member.origin_revision,
            member.format,
            item.selection.gguf_file,
            _companion_files(item),
        )
    return offers


def _offer(
    alias: str,
    role: InstalledArtifactRole,
    repository: str,
    revision: str,
    artifact_format: str,
    artifact_file: str | None,
    files: Mapping[str, tuple[int, str]],
) -> LibraryArtifactOffer:
    return LibraryArtifactOffer(
        artifact_model_id=alias,
        artifact_role=role,
        repository=repository,
        revision=revision,
        artifact_format=artifact_format,
        artifact_file=artifact_file,
        files=tuple(
            InstalledFileManifestEntry(path=path, size_bytes=size, sha256=sha)
            for path, (size, sha) in sorted(files.items())
        ),
    )


_COPY_BLOCK_BYTES = 16 * 1024 * 1024
"""How much is copied between two checks of the owner's permission."""


def stage_bundle(
    source: int,
    target: int,
    folder: Path,
    files: dict[str, tuple[int, str]],
    authorized: Callable[[], bool],
) -> None:
    """Credit only completed clones before admitting the full remaining copy."""
    pending: list[tuple[str, int, str]] = []
    for path, (size, sha) in files.items():
        if not authorized():
            raise PreservationError("selection_changed")
        with (
            open_file(source, object_path(sha)) as origin,
            parent_directory(target, path, create=True) as (parent, name),
        ):
            if safefs.clone_file_at(origin.fileno(), parent, name):
                os.fsync(parent)
            else:
                pending.append((path, size, sha))

    required = sum(size for _, size, _ in pending) + MINIMUM_STAGING_FREE_DISK_BYTES
    if shutil.disk_usage(folder).free < required:
        raise PreservationError("insufficient_space")
    for path, size, sha in pending:
        if not authorized():
            raise PreservationError("selection_changed")
        with (
            open_file(source, object_path(sha)) as origin,
            open_file(target, path, write=True) as output,
        ):
            copy_while_authorized(origin, output, size, authorized)
            output.flush()
            os.fsync(output.fileno())


def copy_while_authorized(
    origin: BinaryIO, output: BinaryIO, size: int, authorized: Callable[[], bool]
) -> None:
    """Copy exactly ``size`` bytes, stopping soon after permission ends."""
    remaining = size
    while remaining > _COPY_BLOCK_BYTES:
        if not authorized():
            raise PreservationError("selection_changed")
        block = origin.read(_COPY_BLOCK_BYTES)
        if not block:
            raise PreservationError("source ended before the declared length")
        output.write(block)
        remaining -= len(block)
    if not authorized():
        raise PreservationError("selection_changed")
    # Only the last block may reach the end of the file, which this checks.
    copy_exact(origin, output, remaining)


def browse_library(
    home: Path,
    usable: Callable[[LibraryModel], bool],
    *,
    exact: tuple[str, str] | None = None,
) -> tuple[list[LibraryModel], int]:
    """Read at most one bounded Sovereign journal. Never restore or hash weights.

    Args:
        home: Private Library directory of this OS account or the store host.
        usable: Keeps only the copies the caller can act on.
        exact: Optional copy and manifest pair from a saved Library card.

    Returns:
        The usable copies and how many could not be read.
    """
    from foxlight_model_preservation.local_host.library import Library
    from foxlight_model_preservation.local_host.owner import Journal

    from skulk.utils.runtime_files import is_private_directory, read_private

    if not home.exists():
        return [], 0
    if not is_private_directory(home):
        raise PreservationError("library_unavailable")
    try:
        journal = Journal.model_validate_json(
            read_private(home / "journal.json", 8 * 1024 * 1024)
        )
    except FileNotFoundError:
        return [], 0
    library = Library(home)
    models: list[LibraryModel] = []
    unavailable = 0
    for copy in journal.copies:
        if exact is not None and (copy.copy_id, copy.manifest_id) != exact:
            continue
        try:
            folder = library.find("copies/" + copy.copy_id)
            with directory(folder) as root:
                manifest = verify_archive_manifest(
                    read_metadata(root, manifest_path(copy.manifest_id)),
                    copy.trust,
                    copy.manifest_id,
                )
            identity = selection(copy.copy_id, copy.manifest_id, manifest)
            model = inspect_copy(
                LibraryCopy(folder, copy.trust, identity, home), verify_files=False
            )
            if usable(model):
                models.append(model)
        except (ValueError, OSError):
            unavailable += 1
    return models, unavailable
