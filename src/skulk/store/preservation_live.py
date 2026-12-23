"""Publish a prepared full closure through the existing canonical store owner."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import anyio
from foxlight_model_preservation import safefs
from foxlight_model_preservation.models import (
    Manifest,
    PreservationError,
    TrustProfile,
    canonical_path,
)
from foxlight_model_preservation.registry_proof import ProofMode
from pydantic import TypeAdapter

from skulk.shared.models.model_cards import (
    ModelCard,
    add_to_card_cache,
    register_installed_card_record,
)
from skulk.store.installed_cards import (
    INSTALLED_CARD_RELATIVE_PATH,
    build_installed_card_record,
    is_artifact_file,
    read_installed_card,
    verify_installed_card,
)
from skulk.store.model_store import (
    ModelStore,
    StoreModelEntry,
    StoreRegistryIndex,
)
from skulk.store.preservation import inspect_verified_manifest, read_recovery_metadata
from skulk.store.preservation_closure import map_recovery_members
from skulk.store.preservation_pmf import read_recovered_capture
from skulk.utils.fs import run_to_end
from skulk.utils.runtime_files import sync_directory


def recovered_index(home: Path) -> StoreRegistryIndex:
    """Read one prepared model's bounded index, which must stay inside it.

    Another computer may have written it. Publishing renames ``home``, so an
    absolute path that verified there would point at nothing afterwards.
    """
    index = StoreRegistryIndex.model_validate_json(
        read_recovery_metadata(home / "model-store" / "registry.json")
    )
    for entry in index.entries.values():
        _ = canonical_path(entry.store_path)
    return index


async def publish_recovered_home(
    store: ModelStore,
    home: Path,
    generation_id: str,
    custom_cards: Path,
    *,
    manifest_id: str,
    trust: TrustProfile,
    mode: ProofMode,
    deletions: dict[str, str],
    existing_companions: dict[str, str],
    committing: Callable[[], None] | None = None,
) -> None:
    """Publish every member in one index update, then its new receiver admission.

    The caller holds this actual owner's mutation lease. Existing aliases and
    deletion tombstones require their exact reviewed consent. Matching owned
    companions can move to the complete generation after byte verification;
    an exact already committed closure may finish admission after an interrupted prior attempt. No existing bytes are replaced.
    ``committing`` is called once every check has passed. Nothing is awaited
    from there on, so cancelling the caller earlier leaves the store unchanged.
    """
    index = recovered_index(home)
    aliases = set(index.entries)
    cards = [entry.installed_card for entry in index.entries.values()]
    base = next(
        (
            record
            for record in cards
            if record is not None and record.artifact_role == "base"
        ),
        None,
    )
    if base is None or any(record is None for record in cards):
        raise PreservationError("prepared recovery lacks complete installed records")
    if base.model_card.is_custom:
        # The card file is unsigned too, and is what a restart reads again.
        prepared = (
            home
            / "custom_model_cards"
            / (base.model_card.model_id.normalize() + ".toml")
        )
        try:
            offered = await ModelCard.load_from_path(anyio.Path(str(prepared)))
        except (OSError, ValueError) as error:
            raise PreservationError("prepared recovery lacks its card") from error
        if offered.model_copy(update={"is_custom": True}) != base.model_card:
            raise PreservationError("prepared card differs from its signed card")
    custom_cards.mkdir(mode=0o700, parents=True, exist_ok=True)
    admission = custom_cards / (base.model_card.model_id.normalize() + ".toml")
    if admission.exists() or admission.is_symlink():
        prior = (await ModelCard.load_from_path(anyio.Path(str(admission)))).model_copy(
            update={"is_custom": True}
        )
        if prior != base.model_card:
            raise PreservationError(
                "existing local card admission differs from recovery"
            )
    original = await run_to_end(
        read_recovered_capture, home / "preservation", manifest_id, trust
    )
    await run_to_end(
        require_signed_files, home, index, original, manifest_id, base.model_card
    )
    # The worker's isolated-home publication is preparation. Freshness and
    # projection must still hold at the actual canonical store commit boundary,
    # so nothing is awaited from here on: a slow read could outlast the proof.
    review, projected = inspect_verified_manifest(original, manifest_id, mode)
    if set(review.members) != aliases or projected != base.model_card:
        raise PreservationError("prepared recovery differs from its signed projection")
    for record in cards:
        observed = record.preservation if record is not None else None
        primary = record is base
        if (
            observed is None
            or observed.card_id != review.card_id
            or observed.publication != (review.publication if primary else "owner-only")
            or observed.file_coverage
            != (review.file_coverage if primary else "partial-or-missing")
        ):
            raise PreservationError("prepared recovery misstates its original proof")
    if committing is not None:
        committing()
    published = store.publish_recovery_generation(
        home,
        generation_id,
        index,
        deletions=deletions,
        existing_companions=existing_companions,
    )
    if base.model_card.is_custom:
        # The complete closure is already indexed before a selectable custom
        # card can appear. An interrupted admission is completed by explicit retry.
        candidate = published / "custom_model_cards" / admission.name
        if not admission.exists():
            pending = custom_cards / (".recovery-admission-" + uuid.uuid4().hex)
            try:
                descriptor = safefs.open_path(
                    pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY
                )
                with os.fdopen(descriptor, "wb") as output:
                    _ = output.write(candidate.read_bytes())
                    output.flush()
                    os.fsync(output.fileno())
                safefs.link_path(pending, admission)
                sync_directory(custom_cards)
            finally:
                pending.unlink(missing_ok=True)
        add_to_card_cache(base.model_card)
    for entry in index.entries.values():
        committed = store.get_entry(entry.model_id)
        record = committed.installed_card if committed is not None else None
        if record is None:
            raise PreservationError("missing recovered record")
        register_installed_card_record(record)


def require_signed_files(
    home: Path,
    index: StoreRegistryIndex,
    manifest: Manifest,
    manifest_id: str,
    card: ModelCard,
) -> None:
    """Bind every prepared file to the signed copy, not only to its own record.

    The installed records are unsigned, and a model prepared on another computer
    brings its own. Hashing files against such a record alone would accept
    altered weights that came with an equally altered record.

    Args:
        home: Prepared home whose files were already hashed against ``index``.
        index: The home's own index.
        manifest: The authenticated signed copy.
        manifest_id: That copy's identity.
        card: Model card the caller compares with the signed copy's own.

    Raises:
        PreservationError: A file is missing, added or different, or a record
            names another source, card or copy.
    """
    for item in map_recovery_members(manifest, card):
        entry = index.entries.get(item.model_id)
        record = None if entry is None else entry.installed_card
        if entry is None or record is None:
            raise PreservationError("prepared recovery lacks an installed record")
        base = item.role == "base"
        # Entry and record are compared whole, so that no unsigned field is
        # taken on trust.
        expected = entry.model_copy(
            update={
                "model_id": item.model_id,
                "store_path": item.selection.model_id.normalize(),
                "files": [
                    *(file.path for file in record.files),
                    INSTALLED_CARD_RELATIVE_PATH.as_posix(),
                ],
                "total_bytes": sum(file.size_bytes for file in record.files),
                "repo_has_projector": base
                and card.vision is not None
                and card.gguf_file is not None,
                "source_revision": item.member.origin_revision,
                "source_repository": item.member.origin_repository,
            }
        )
        signed = {
            file.path: (file.size, file.sha256)
            for file in item.member.files
            if is_artifact_file(PurePosixPath(file.path))
        }
        folder = home / "model-store" / entry.store_path
        present = {
            path.relative_to(folder).as_posix()
            for path in folder.rglob("*")
            if not path.is_dir()
            and is_artifact_file(PurePosixPath(path.relative_to(folder).as_posix()))
        }
        rebuilt = build_installed_card_record(
            folder,
            card,
            artifact_role=item.role,
            artifact_model_id=item.model_id,
            owner_model_id=None if base else str(card.model_id),
            owner_card_id=None if base else card.registry_card_id,
            artifact_repository=item.member.origin_repository,
            artifact_revision=item.member.origin_revision,
            artifact_format=item.member.format,
            artifact_file=item.selection.gguf_file,
            file_manifest=record.files,
        ).model_copy(
            update={
                "schema_version": record.schema_version,
                "captured_at": record.captured_at,
                "preservation": record.preservation,
            }
        )
        if (
            entry != expected
            or record != rebuilt
            or record.preservation is None
            or record.preservation.manifest_id != manifest_id
            or {file.path: (file.size_bytes, file.sha256) for file in record.files}
            != signed
            or present != signed.keys()
        ):
            raise PreservationError("prepared recovery differs from its signed files")


def validate_prepared_home(home: Path) -> None:
    """Hash a complete isolated preparation before the worker reports success."""
    for entry in recovered_index(home).entries.values():
        path = home / "model-store" / entry.store_path
        if (
            read_installed_card(path) != entry.installed_card
            or entry.installed_card is None
            or not verify_installed_card(path, entry.installed_card, verify_hashes=True)
        ):
            raise PreservationError(
                "prepared recovery failed normal installed verification"
            )


def validate_existing_recovery(
    home: Path, store_root: Path, existing_companions: tuple[str, ...] = ()
) -> None:
    """Check any exact retry against the real current bytes under the host lease."""
    current = store_root / "registry.json"
    if not current.exists():
        return
    adapter: TypeAdapter[StoreRegistryIndex | dict[str, StoreModelEntry]] = TypeAdapter(
        StoreRegistryIndex | dict[str, StoreModelEntry]
    )
    value = adapter.validate_json(current.read_bytes())
    entries = value.entries if isinstance(value, StoreRegistryIndex) else value
    for alias, entry in recovered_index(home).entries.items():
        previous = entries.get(alias)
        if previous is None:
            continue
        record = previous.installed_card
        from skulk.store.preservation_compatibility import compatible_companion

        if (
            alias in existing_companions
            and record is not None
            and entry.installed_card is not None
            and compatible_companion(record, entry.installed_card)
        ):
            if not verify_installed_card(
                store_root / previous.store_path, record, verify_hashes=True
            ):
                raise PreservationError("existing companion bytes failed verification")
            continue
        if (
            record is None
            or entry.installed_card is None
            or record.files != entry.installed_card.files
            or record.model_card != entry.installed_card.model_card
            or record.preservation != entry.installed_card.preservation
        ):
            raise PreservationError("existing alias differs from recovery")
        if not verify_installed_card(
            store_root / previous.store_path, record, verify_hashes=True
        ):
            raise PreservationError("existing recovery bytes failed verification")
