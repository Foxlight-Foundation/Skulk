"""Pinned Add Model must produce Scout's exact selection under owner trust."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest
from huggingface_hub import ModelInfo

from skulk.download import download_utils
from skulk.shared.models import model_cards
from skulk.shared.models.model_cards import ModelCard
from skulk.shared.types.common import ModelId

if TYPE_CHECKING:
    from collections.abc import Mapping

REPO = ModelId("example-org/tiny-model")
REVISION = "a" * 40


def _listing(files: Mapping[str, bytes]) -> ModelInfo:
    siblings: list[dict[str, object]] = []
    for name, body in files.items():
        item: dict[str, object] = {"rfilename": name, "size": len(body)}
        if name.endswith(".json"):
            item["blobId"] = hashlib.sha1(
                b"blob " + str(len(body)).encode() + b"\0" + body, usedforsecurity=False
            ).hexdigest()
        else:
            item["lfs"] = {
                "sha256": hashlib.sha256(body).hexdigest(),
                "size": len(body),
                "pointerSize": 100,
            }
        siblings.append(item)
    return ModelInfo(
        id=REPO,
        sha=REVISION,
        pipeline_tag="text-generation",
        library_name="transformers",
        siblings=siblings,
    )


async def test_exact_mlx_bundle_matches_sovereign_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "num_hidden_layers": 4,
        "hidden_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 4096,
        "torch_dtype": "float16",
        "quantization_config": {"quant_method": "mlx", "bits": 4, "group_size": 64},
    }
    header = json.dumps(
        {
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "U32",
                "shape": [16, 16],
                "data_offsets": [0, 1024],
            }
        }
    ).encode()
    files = {
        "config.json": json.dumps(config).encode(),
        "model.safetensors": len(header).to_bytes(8, "little") + header + bytes(1024),
    }
    info = _listing(files)
    reads: list[tuple[str, int, int]] = []

    def listing(repository: str, *, revision: str, files_metadata: bool) -> ModelInfo:
        assert (repository, revision, files_metadata) == (REPO, REVISION, True)
        return info

    async def read(
        repository: ModelId, revision: str, path: str, offset: int, count: int
    ) -> bytes:
        assert repository == REPO and revision == REVISION
        reads.append((path, offset, count))
        return files[path][offset : offset + count]

    monkeypatch.setattr(model_cards, "model_info", listing)
    monkeypatch.setattr(download_utils, "range_read", read)
    card = await ModelCard.fetch_from_hf(REPO, source_revision=REVISION)
    assert card.is_custom and card.registry_card_id is None
    assert card.generator_revision == model_cards.CARD_GENERATOR_REVISION
    assert card.artifact_bundle is not None
    assert (
        card.artifact_bundle.bundle_id
        == "bundle_aby6fqhzktbnjy57upbommidzqxrdoofr4bomacw4kfljmkd4t6a"
    )
    assert reads == [
        ("config.json", 0, len(files["config.json"])),
        ("model.safetensors", 0, 8),
        ("model.safetensors", 8, len(header)),
    ]
    files["model.safetensors"] = bytes(8)
    with pytest.raises(ValueError, match="header length"):
        await ModelCard.fetch_from_hf(REPO, source_revision=REVISION)


async def test_changed_revision_is_refused_before_fetching_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = _listing({"other-Q4_K_M.gguf": bytes(8)})

    def listing(*_args: object, **_kwargs: object) -> ModelInfo:
        return info

    monkeypatch.setattr(model_cards, "model_info", listing)
    with pytest.raises(ValueError, match="pinned revision"):
        await ModelCard.fetch_from_hf(REPO, source_revision="b" * 40)
