# pyright: reportPrivateUsage=false
"""Direct downloads with no recognizable layout are complete by their manifest.

A card without an artifact bundle (an mflux FLUX repository, for example)
downloads straight from Hugging Face when the store is unreachable. Its
weights sit in per-component folders with no root ``config.json``, no
safetensors index and no GGUF, so the layout probes never recognize it. The
schema-1 sidecar written after the download finished lists every file; before
2.5.1 completeness ignored it and the model never loaded.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import skulk.download.download_utils as download_utils
import skulk.shared.constants as constants
from skulk.download.download_utils import build_model_path, is_model_directory_complete
from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.memory import Memory
from skulk.store.installed_cards import (
    build_installed_card_record,
    write_installed_card,
)

REVISION = "c" * 40
FILES = {
    "transformer/0.safetensors": b"transformer-bytes",
    "transformer/1.safetensors": b"more-transformer",
    "text_encoder/0.safetensors": b"clip",
    "text_encoder_2/0.safetensors": b"t5-encoder",
    "vae/0.safetensors": b"vae",
    "tokenizer/vocab.json": b"{}",
}


def _card() -> ModelCard:
    return ModelCard.model_validate(
        {
            "model_id": "org/flux-schnell-4bit",
            "source_revision": REVISION,
            "storage_size": Memory.from_bytes(sum(len(v) for v in FILES.values())),
            "n_layers": 1,
            "hidden_size": 1,
            "supports_tensor": False,
            "tasks": [ModelTask.TextGeneration],
            "trust_remote_code": False,
        }
    )


def _download(root: Path, *, with_sidecar: bool = True) -> Path:
    card = _card()
    artifact = root / card.model_id.normalize()
    for path, payload in FILES.items():
        target = artifact / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    (artifact / ".skulk-source-revision").write_text(f"{REVISION}\n")
    if with_sidecar:
        record = build_installed_card_record(artifact, card)
        assert record.schema_version == 1
        write_installed_card(artifact, record)
    return artifact


def test_unrecognized_layout_is_complete_by_its_schema_1_manifest(
    tmp_path: Path,
) -> None:
    artifact = _download(tmp_path)
    assert is_model_directory_complete(artifact)
    assert download_utils._rooted_bundle_is_complete(artifact, artifact)


@pytest.mark.parametrize("damage", ["missing", "short"])
def test_damaged_files_break_manifest_completeness(tmp_path: Path, damage: str) -> None:
    artifact = _download(tmp_path)
    target = artifact / "vae/0.safetensors"
    if damage == "missing":
        target.unlink()
    else:
        target.write_bytes(b"v")
    assert not is_model_directory_complete(artifact)
    assert not download_utils._rooted_bundle_is_complete(artifact, artifact)


def test_unrecognized_layout_without_a_sidecar_is_not_complete(tmp_path: Path) -> None:
    # A sidecar is written only after the download finished, so its absence
    # means an interrupted or foreign directory.
    artifact = _download(tmp_path, with_sidecar=False)
    assert not is_model_directory_complete(artifact)


def test_safetensors_index_still_governs_when_present(tmp_path: Path) -> None:
    # The manifest is a last resort: an incomplete indexed set stays incomplete.
    artifact = _download(tmp_path)
    (artifact / "model.safetensors.index.json").write_text(
        '{"metadata": null, "weight_map": {"w": "model-00001-of-00001.safetensors"}}'
    )
    assert not is_model_directory_complete(artifact)


def test_direct_download_resolves_for_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = _download(tmp_path)
    monkeypatch.setattr(download_utils, "SKULK_MODELS_DIR", tmp_path)
    monkeypatch.setattr(constants, "SKULK_MODELS_DIR", tmp_path)
    monkeypatch.setattr(constants, "SKULK_MODELS_PATH", None)
    assert build_model_path(ModelId(_card().model_id), REVISION) == artifact


@pytest.mark.parametrize(
    "extra",
    [
        # One shard of a split GGUF group: the GGUF probe says incomplete.
        ("model-00001-of-00002.gguf", b"GGUF-shard"),
        # An index naming a weight file that never arrived.
        (
            "model.safetensors.index.json",
            b'{"metadata": null, "weight_map": {"w": "model-00001-of-00002.safetensors"}}',
        ),
    ],
)
def test_manifest_never_masks_an_incomplete_recognized_layout(
    tmp_path: Path, extra: tuple[str, bytes]
) -> None:
    # Even a manifest that lists the extra file cannot override the verdict of
    # a layout the probes recognize.
    card = _card()
    artifact = tmp_path / card.model_id.normalize()
    name, payload = extra
    for path, content in {**FILES, name: payload}.items():
        target = artifact / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    write_installed_card(artifact, build_installed_card_record(artifact, card))
    assert not is_model_directory_complete(artifact)
    assert not download_utils._rooted_bundle_is_complete(artifact, artifact)
