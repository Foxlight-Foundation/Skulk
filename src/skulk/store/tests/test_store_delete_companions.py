"""Deleting a model from the store also deletes the companions only it used.

Companions (MTP sidecars, assistant drafts, split vision weights) are separate
store entries. Deleting a base model used to leave them on disk forever, so
deleting a model never returned all of its space.
"""

import asyncio
from pathlib import Path

from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.models.tests.test_native_music_cards import (
    _body as native_music_body,  # pyright: ignore[reportPrivateUsage]
)
from skulk.shared.types.memory import Memory
from skulk.store.installed_cards import (
    associate_installed_card,
    build_installed_card_record,
)
from skulk.store.model_store import (
    ModelStore,
    StoreDownloadStatus,
    _declared_companion_aliases,  # pyright: ignore[reportPrivateUsage]
)

_SIDECAR = "org/model-mtp"
_SIDECAR_REVISION = "b" * 40


def _base_card(model_id: str, *, card_letter: str, sidecar: bool = True) -> ModelCard:
    card = ModelCard(
        model_id=ModelId(model_id),
        storage_size=Memory.from_mb(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        source_revision="a" * 40,
        registry_card_id=f"card_{card_letter * 52}",
        registry_snapshot_id="snapshot_1_test",
        registry_provenance="foxlight",
    )
    if not sidecar:
        return card
    payload = card.model_dump(mode="json")
    payload["runtime"] = {
        "mtp_heads": True,
        "mtp_sidecar_repo": _SIDECAR,
        "mtp_sidecar_revision": _SIDECAR_REVISION,
    }
    return ModelCard.model_validate(payload)


def _register_base(store: ModelStore, root: Path, card: ModelCard) -> Path:
    directory = root / str(card.model_id).replace("/", "--")
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"weights")
    (directory / ".skulk-source-revision").write_text(f"{'a' * 40}\n")
    store.register_model(
        str(card.model_id),
        directory,
        ["config.json", "model.safetensors"],
        9,
        source_revision="a" * 40,
        installed_card=build_installed_card_record(directory, card),
    )
    return directory


def _register_sidecar(store: ModelStore, root: Path, owner: ModelCard) -> Path:
    directory = root / f"org--model-mtp--revision-{_SIDECAR_REVISION}"
    directory.mkdir()
    (directory / "weights.safetensors").write_bytes(b"mtp")
    (directory / ".skulk-source-revision").write_text(f"{_SIDECAR_REVISION}\n")
    record = associate_installed_card(directory, [owner])
    assert record is not None
    assert record.artifact_role == "mtp_sidecar"
    store.register_model(
        _SIDECAR,
        directory,
        ["weights.safetensors"],
        3,
        source_revision=_SIDECAR_REVISION,
        source_repository=_SIDECAR,
        installed_card=record,
    )
    return directory


def test_delete_removes_a_companion_no_other_model_uses(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    base_directory = _register_base(store, tmp_path, owner)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)

    assert store.delete_model("org/model")

    assert not base_directory.exists()
    assert not sidecar_directory.exists()
    assert not store.is_in_store("org/model")
    assert not store.is_in_store(_SIDECAR)


def test_delete_keeps_a_companion_another_model_declares(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    other = _base_card("org/model-8bit", card_letter="c")
    _register_base(store, tmp_path, owner)
    _register_base(store, tmp_path, other)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)

    assert store.delete_model("org/model")

    assert sidecar_directory.exists()
    assert store.is_in_store(_SIDECAR)
    assert store.is_in_store("org/model-8bit")


def test_delete_leaves_unrelated_models(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    unrelated = _base_card("org/other", card_letter="d", sidecar=False)
    _register_base(store, tmp_path, owner)
    unrelated_directory = _register_base(store, tmp_path, unrelated)

    assert store.delete_model("org/model")

    assert unrelated_directory.exists()
    assert store.is_in_store("org/other")


def test_deleting_a_companion_alias_leaves_its_owner(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    base_directory = _register_base(store, tmp_path, owner)
    _register_sidecar(store, tmp_path, owner)

    assert store.delete_model(_SIDECAR)

    assert base_directory.exists()
    assert store.is_in_store("org/model")


def test_delete_keeps_a_companion_an_unfinished_download_needs(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    arriving = _base_card("org/model-8bit", card_letter="c")
    _register_base(store, tmp_path, owner)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)
    store._active_downloads["org/model-8bit"] = StoreDownloadStatus(  # pyright: ignore[reportPrivateUsage]
        model_id="org/model-8bit", model_card=arriving, status="downloading"
    )

    assert store.delete_model("org/model")

    assert sidecar_directory.exists()
    assert store.is_in_store(_SIDECAR)


def test_delete_ignores_a_finished_download_of_the_same_model(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    _register_base(store, tmp_path, owner)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)
    store._active_downloads["org/model"] = StoreDownloadStatus(  # pyright: ignore[reportPrivateUsage]
        model_id="org/model", model_card=owner, status="complete"
    )

    assert store.delete_model("org/model")

    assert not sidecar_directory.exists()


def test_delete_keeps_companions_when_a_stored_model_has_no_card(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    _register_base(store, tmp_path, owner)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)
    legacy = tmp_path / "org--legacy"
    legacy.mkdir()
    (legacy / "model.safetensors").write_bytes(b"weights")
    store.register_model("org/legacy", legacy, ["model.safetensors"], 7)

    assert store.delete_model("org/model")

    assert sidecar_directory.exists()
    assert store.is_in_store("org/legacy")


def test_delete_keeps_companions_when_a_download_has_no_card(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    _register_base(store, tmp_path, owner)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)
    store._active_downloads["org/unknown"] = StoreDownloadStatus(  # pyright: ignore[reportPrivateUsage]
        model_id="org/unknown", status="pending"
    )

    assert store.delete_model("org/model")

    assert sidecar_directory.exists()


def test_delete_keeps_a_companion_that_is_itself_downloading(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    _register_base(store, tmp_path, owner)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)
    store._active_downloads[_SIDECAR] = StoreDownloadStatus(  # pyright: ignore[reportPrivateUsage]
        model_id=_SIDECAR, status="downloading"
    )

    assert store.delete_model("org/model")

    assert sidecar_directory.exists()


async def test_delete_sees_a_download_admitted_while_it_waited(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    owner = _base_card("org/model", card_letter="a")
    arriving = _base_card("org/model-8bit", card_letter="c")
    _register_base(store, tmp_path, owner)
    sidecar_directory = _register_sidecar(store, tmp_path, owner)

    async with store._download_lock:  # pyright: ignore[reportPrivateUsage]
        deletion = asyncio.create_task(store.delete_model_serialized("org/model"))
        await asyncio.sleep(0.05)
        assert not deletion.done()
        store._active_downloads["org/model-8bit"] = StoreDownloadStatus(  # pyright: ignore[reportPrivateUsage]
            model_id="org/model-8bit", model_card=arriving, status="pending"
        )

    assert await deletion
    assert sidecar_directory.exists()


def test_native_music_components_match_current_and_earlier_store_names() -> None:
    card = ModelCard.model_validate(native_music_body())
    components = [
        source
        for source in card.native_music_artifact_sources()
        if source.repository != str(card.artifact_repository)
    ]

    assert components
    aliases = _declared_companion_aliases(card)
    for source in components:
        assert {str(source.model_id()), source.repository} <= aliases
    assert str(card.artifact_repository) not in aliases
