"""Read-only Sovereign Library admission for an already authorized local owner."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from foxlight_model_preservation import safefs
from foxlight_model_preservation.archives import verify_archive_manifest
from foxlight_model_preservation.local_host.selection import NOTICE, NOTICE_PATH
from foxlight_model_preservation.local_host.skulk_link import Selection, selection
from foxlight_model_preservation.models import Manifest, PreservationError, TrustProfile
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

from skulk.download.download_utils import write_source_revision_marker
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    authorized_model_card_digest,
    get_card,
    get_current_registry_card,
    get_custom_card_storage_collision,
)
from skulk.store.installed_cards import (
    InstalledCardRecord,
    build_installed_card_record,
    read_installed_card,
    verify_installed_card,
    write_installed_card,
)
from skulk.store.model_store import ModelStore
from skulk.store.preservation import (
    inspect_registry_evidence,
    inspect_verified_manifest,
)
from skulk.store.preservation_pmf import read_capture, verify_capture
from skulk.store.staging_eviction import MINIMUM_STAGING_FREE_DISK_BYTES
from skulk.utils.directory_publication import publish_directory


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
    owner_files: tuple[tuple[str, int, str], ...] = ()


def placement_identity(card: ModelCard) -> str | None:
    """Keep operator authority separate from published registry identities."""
    if card.qualification_only or card.trust_remote_code or card.vision is not None:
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


def _owner_model(
    copy: LibraryCopy, manifest: Manifest, card: ModelCard
) -> LibraryModel:
    """Admit only the exact local text bundle. Leave notices and extras behind."""
    key = placement_identity(card)
    member = manifest.members[0]
    bundle = card.artifact_bundle
    if (
        not owner_current(copy)
        or len(manifest.members) != 1
        or member.format not in {"mlx", "gguf"}
        or member.dependencies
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
            not in {
                weight,
                ".json",
                ".model",
                ".txt",
                ".tiktoken",
                ".jinja",
                ".jinja2",
                ".vocab",
                ".bpe",
            }
            or (
                oid != "sha256:" + source.sha256
                and (suffix == weight or not oid.startswith("git-sha1:"))
            )
        ):
            raise PreservationError("selection_changed")
        files.append((source.path, source.size, source.sha256))
    if not any(path.lower().endswith(weight) for path, _, _ in files):
        raise PreservationError("selection_changed")
    return LibraryModel(
        copy.identity,
        card,
        key.removeprefix("owner:"),
        key,
        copy.store,
        copy,
        tuple(files),
    )


def _matches(record: InstalledCardRecord, model: LibraryModel) -> bool:
    if record.artifact_role != "base":
        return False
    if model.owner_copy:
        return (
            record.verification == "custom"
            and placement_identity(record.model_card) == model.placement_id
            and sorted((f.path, f.size_bytes, f.sha256) for f in record.files)
            == sorted(model.owner_files)
        )
    return (
        record.verification == "registry_verified"
        and record.installed_identity == model.placement_id
        and record.model_card.registry_card_id == model.placement_id
    )


def _check_git_blobs(folder: Path, card: ModelCard) -> None:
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
    report, card = inspect_verified_manifest(manifest, expected.manifest_id, "fresh")
    if not report.requires_code_permission and report.publication == "owner-only":
        model = _owner_model(copy, manifest, card)
        if (
            verify_files
            and verify_capture(copy.store, expected.manifest_id, copy.trust) != manifest
        ):
            raise PreservationError("selection_changed")
        return model
    if report.requires_code_permission or report.publication != "registry-fresh":
        raise PreservationError("explicit_admission_required")
    if report.requires_owner_acceptance:
        # Sovereign adds its own capture notice alongside registry payloads.
        # Accept only that exact text as extra metadata. Never pass the file or
        # the owner-projected card to the loader. The runtime must independently
        # resolve and authorize the current registry card by immutable ID.
        root_member = next(
            m for m in manifest.members if m.member_id == manifest.root_member
        )
        evidence = inspect_registry_evidence(root_member, mode="fresh")
        if (
            len(manifest.members) != 1
            or evidence.unbound_paths != (NOTICE_PATH,)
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
    if (
        verify_files
        and verify_capture(copy.store, expected.manifest_id, copy.trust) != manifest
    ):
        raise PreservationError("selection_changed")
    # Registry IDs include a type prefix. The v1 handoff carries 32-byte digests.
    identity = digest(b"sovereign.skulk.card.v1\x00" + report.card_id.encode())
    return LibraryModel(expected, card, identity, report.card_id, copy.store)


def eligible(store: ModelStore, model: LibraryModel) -> bool:
    """Require exact installed bytes or an unoccupied alias for the reviewed card."""
    alias = str(model.card.model_id)
    current = get_current_registry_card(model.card.model_id)
    if model.owner_copy:
        existing = get_card(model.card.model_id)
        if (
            current is not None
            or get_custom_card_storage_collision(model.card.model_id) is not None
            or (
                existing is not None
                and placement_identity(existing) != model.placement_id
            )
        ):
            return False
    elif (
        current is None
        or current.registry_card_id != model.placement_id
        or current.is_custom
        or current.trust_remote_code
        or current.vision is not None
        or current.artifact_bundle is None
        or current.artifact_bundle != model.card.artifact_bundle
    ):
        return False
    folder = store.get_store_path(alias)
    if folder is None:
        return store.can_import_new_alias(alias)
    record = read_installed_card(folder)
    return (
        record is not None
        and _matches(record, model)
        and verify_installed_card(folder, record)
    )


def _stage_bundle(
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
            copy_exact(origin, output, size)
            output.flush()
            os.fsync(output.fileno())


def stage_copy(
    store: ModelStore, model: LibraryModel, authorized: Callable[[], bool]
) -> None:
    """Publish an isolated verified runtime view under the store transfer lease.

    A previously installed matching card is reused. Only exact, signed bundle
    files are materialized, with copy-on-write when available. Never hard-link
    a mutable runtime to the private archive or load an owner-supplied sidecar.
    """
    alias = str(model.card.model_id)
    if not authorized() or not eligible(store, model):
        raise PreservationError("selection_changed")
    if model.owner_copy and inspect_copy(model.owner_copy, verify_files=True) != model:
        raise PreservationError("selection_changed")
    existing = store.get_store_path(alias)
    if existing:
        prior = read_installed_card(existing)
        if (
            prior is None
            or not _matches(prior, model)
            or not verify_installed_card(existing, prior, verify_hashes=True)
        ):
            raise PreservationError("selection_changed")
        if model.owner_copy:
            _check_git_blobs(existing, model.card)
        return
    current = (
        model.card
        if model.owner_copy
        else get_current_registry_card(model.card.model_id)
    )
    if (
        current is None
        or placement_identity(current) != model.placement_id
        or current.artifact_bundle is None
    ):
        raise PreservationError("selection_changed")
    folder = Path(tempfile.mkdtemp(dir=store.store_path, prefix=".sovereign-"))
    try:
        expected: dict[str, tuple[int, str]] = {}
        with directory(model.source) as source, directory(folder) as target:
            if model.owner_copy:
                expected = {p: (size, sha) for p, size, sha in model.owner_files}
            else:
                for item in current.artifact_bundle.files:
                    if (
                        not item.object_id
                        or not item.object_id.startswith("sha256:")
                        or not authorized()
                    ):
                        raise PreservationError("selection_changed")
                    sha = item.object_id.removeprefix("sha256:")
                    expected[item.path] = (item.size_bytes, sha)
            _stage_bundle(source, target, folder, expected, authorized)
        if model.owner_copy:
            _check_git_blobs(folder, current)
        write_source_revision_marker(folder, current.source_revision)
        record = build_installed_card_record(folder, current)
        if (
            not _matches(record, model)
            or {f.path: (f.size_bytes, f.sha256) for f in record.files} != expected
            or not store.can_import_new_alias(alias)
            or not eligible(store, model)
            or not authorized()
        ):
            raise PreservationError("selection_changed")
        # Recovery and local card discovery ignore hidden staging folders.
        # Make the verified sidecar visible with its bytes in a single move.
        write_installed_card(folder, record)
        destination = folder.with_name(folder.name.removeprefix("."))
        if not authorized():
            raise PreservationError("selection_changed")
        if sys.platform == "win32":
            # Windows rename refuses an existing destination.
            folder.rename(destination)
        else:
            with directory(store.store_path) as root:
                publish_directory(folder.name, root, destination.name, root)
        folder = destination
        store.register_model(
            alias,
            folder,
            list(expected),
            sum(size for size, _ in expected.values()),
            source_repository=str(current.artifact_repository),
            source_revision=current.source_revision,
            installed_card=record,
        )
    except BaseException:
        if store.get_store_path(alias) != folder:
            shutil.rmtree(folder, ignore_errors=True)
        raise


def browse_library(home: Path, store: ModelStore) -> tuple[list[LibraryModel], int]:
    """Read at most one bounded Sovereign journal. Never restore or hash weights."""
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
            if eligible(store, model):
                models.append(model)
        except (ValueError, OSError):
            unavailable += 1
    return models, unavailable
