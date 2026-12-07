# pyright: reportPrivateUsage=false
"""Clearing staging never deletes the model store's canonical copies.

A node may point its staging folder at the model store to load models straight
from it (on the store host, or through a shared volume on another machine). The
staging purge must then keep the store's files, while still clearing ordinary
staging and the node's own models folder.
"""

from pathlib import Path
from typing import cast

import pytest

from skulk.download import coordinator as coordinator_mod
from skulk.download.coordinator import DownloadCoordinator
from skulk.shared.models.model_cards import ModelId
from skulk.shared.types.common import NodeId
from skulk.shared.types.telemetry import NodeTelemetry
from skulk.utils.channels import channel


class _FakeDownloader:
    def on_progress(self, callback: object) -> None:
        pass


def _make_coordinator(staging: Path) -> DownloadCoordinator:
    _, command_receiver = channel[object]()
    event_sender, _ = channel[object]()
    telemetry_sender, _ = channel[NodeTelemetry]()
    return DownloadCoordinator(
        node_id=NodeId("n1"),
        shard_downloader=cast("object", _FakeDownloader()),  # pyright: ignore[reportArgumentType]
        download_command_receiver=cast("object", command_receiver),  # pyright: ignore[reportArgumentType]
        event_sender=cast("object", event_sender),  # pyright: ignore[reportArgumentType]
        telemetry_sender=telemetry_sender,
        staging_cache_path=staging,
    )


def _model_folder(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


@pytest.fixture
def models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "models"
    directory.mkdir()
    monkeypatch.setattr(coordinator_mod, "SKULK_MODELS_DIR", directory)
    return directory


async def test_purge_all_keeps_a_store_used_as_staging(
    tmp_path: Path, models_dir: Path
) -> None:
    """Staging pointed at the store: store copies stay, node models go."""
    store = tmp_path / "store"
    store.mkdir()
    (store / "registry.json").write_text('{"schema_version": 1, "entries": {}}')
    canonical = _model_folder(store, "org--model-a")
    downloaded = _model_folder(models_dir, "org--model-b")

    await _make_coordinator(store)._purge_staging_cache(None)

    assert (canonical / "model.safetensors").read_bytes() == b"weights"
    assert (store / "registry.json").is_file()
    assert not downloaded.exists()


async def test_purge_one_model_keeps_its_store_copy(
    tmp_path: Path, models_dir: Path
) -> None:
    """Clearing one model from a store-backed staging folder keeps the store copy."""
    store = tmp_path / "store"
    store.mkdir()
    (store / "registry.json").write_text('{"schema_version": 1, "entries": {}}')
    canonical = _model_folder(store, "org--model-a")

    await _make_coordinator(store)._purge_staging_cache(ModelId("org/model-a"))

    assert (canonical / "model.safetensors").read_bytes() == b"weights"


async def test_purge_all_clears_ordinary_staging(
    tmp_path: Path, models_dir: Path
) -> None:
    """Ordinary staging is still cleared completely."""
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = _model_folder(staging, "org--model-a")
    downloaded = _model_folder(models_dir, "org--model-b")

    await _make_coordinator(staging)._purge_staging_cache(None)

    assert not staged.exists()
    assert not downloaded.exists()


async def test_purge_all_keeps_a_store_inside_staging(
    tmp_path: Path, models_dir: Path
) -> None:
    """A store folder inside the staging folder is kept; its siblings are cleared."""
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = _model_folder(staging, "org--model-a")
    nested_store = staging / "shared-store"
    nested_store.mkdir()
    (nested_store / "registry.json").write_text('{"schema_version": 1, "entries": {}}')
    canonical = _model_folder(nested_store, "org--model-b")

    await _make_coordinator(staging)._purge_staging_cache(None)

    assert not staged.exists()
    assert (canonical / "model.safetensors").read_bytes() == b"weights"


async def test_purge_all_keeps_a_store_nested_deeper_in_staging(
    tmp_path: Path, models_dir: Path
) -> None:
    """A folder holding a store further down is kept whole; siblings are cleared."""
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = _model_folder(staging, "org--model-a")
    container = staging / "volumes"
    nested_store = container / "shared" / "store"
    nested_store.mkdir(parents=True)
    (nested_store / "registry.json").write_text('{"schema_version": 1, "entries": {}}')
    canonical = _model_folder(nested_store, "org--model-b")

    await _make_coordinator(staging)._purge_staging_cache(None)

    assert not staged.exists()
    assert (nested_store / "registry.json").is_file()
    assert (canonical / "model.safetensors").read_bytes() == b"weights"


async def test_purge_one_model_keeps_a_folder_holding_a_store(
    tmp_path: Path, models_dir: Path
) -> None:
    """A one-model purge keeps a model folder that has a store somewhere below it."""
    staging = tmp_path / "staging"
    model_folder = staging / "org--model-a"
    nested_store = model_folder / "mirror"
    nested_store.mkdir(parents=True)
    (nested_store / "registry.json").write_text('{"schema_version": 1, "entries": {}}')
    canonical = _model_folder(nested_store, "org--model-b")

    await _make_coordinator(staging)._purge_staging_cache(ModelId("org/model-a"))

    assert (canonical / "model.safetensors").read_bytes() == b"weights"
