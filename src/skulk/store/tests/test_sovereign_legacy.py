"""An old, owner-signed Hub archive can travel without a retained model card."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from foxlight_model_preservation.archives import verify_archive
from foxlight_model_preservation.local_host.owner import Copy, Journal
from foxlight_model_preservation.local_host.selection import (
    NOTICE,
    NOTICE_PATH,
    hub_recipe,
)
from foxlight_model_preservation.local_host.skulk_link import selection
from foxlight_model_preservation.models import PreservationError
from foxlight_model_preservation.signing import create_key, encode_record, load_key
from foxlight_model_preservation.storage import (
    directory,
    manifest_path,
    object_path,
    pack,
)

from skulk.store.preservation_pmf import read_capture
from skulk.store.sovereign_legacy import project_owner_capture
from skulk.store.sovereign_library import LibraryCopy, inspect_copy
from skulk.utils.runtime_files import private_directory, write_private


def _saved(tmp_path: Path, *, fmt: str = "mlx", code: bool = False) -> LibraryCopy:
    home = tmp_path / "home"
    private_directory(home)
    source = tmp_path / "files"
    source.mkdir()
    key = home / "owner.pem"
    trust = create_key(key, None)
    config: dict[str, object] = {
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
    if code:
        config["auto_map"] = {"AutoModelForCausalLM": "model.Custom"}
    header = json.dumps(
        {
            "__metadata__": {"format": fmt},
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "U32",
                "shape": [16, 16],
                "data_offsets": [0, 1024],
            },
        }
    ).encode()
    bodies = {
        "config.json": json.dumps(config).encode(),
        "model.safetensors": len(header).to_bytes(8, "little") + header + bytes(1024),
    }
    for path, body in bodies.items():
        (source / path).write_bytes(body)
    (source / NOTICE_PATH).write_bytes(NOTICE)
    recipe, _ = hub_recipe(
        "example-org/tiny-model",
        "a" * 40,
        {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in bodies.items()},
        task="text-generation",
    )
    store = tmp_path / "archive"
    manifest_id = pack(recipe, {"base": source}, store, (load_key(key, None),))
    archive = verify_archive(store, manifest_id, trust)
    identity = selection("1" * 64, manifest_id, archive)
    receipt = Copy(
        copy_id=identity.copy_id,
        manifest_id=manifest_id,
        name="Older copy",
        size_bytes=sum(len(b) for b in bodies.values()) + len(NOTICE),
        member_count=1,
        trust=trust,
    )
    write_private(home / "journal.json", encode_record(Journal(copies=(receipt,))))
    write_private(home / "capture-trust.json", encode_record(trust))
    return LibraryCopy(store, trust, identity, home)


def test_legacy_owner_requires_current_receipt_and_unchanged_bytes(
    tmp_path: Path,
) -> None:
    copy = _saved(tmp_path)
    path = copy.store / manifest_path(copy.identity.manifest_id)
    signed = path.read_bytes()
    model = inspect_copy(copy, verify_files=False)
    assert model.owner_copy == copy
    assert model.placement_id.startswith("owner:")
    assert model.card.is_custom and model.card.registry_card_id is None
    assert model.card.source_revision == "a" * 40
    assert model == inspect_copy(copy, verify_files=True)
    assert path.read_bytes() == signed
    assert copy.home
    journal = copy.home / "journal.json"
    receipt = journal.read_bytes()
    write_private(journal, encode_record(Journal()))
    with pytest.raises(PreservationError):
        inspect_copy(copy, verify_files=False)
    write_private(journal, receipt)
    _, _, digest = next(f for f in model.owner_files if f[0] == "model.safetensors")
    file = copy.store / object_path(digest)
    with file.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"x")
    assert inspect_copy(copy, verify_files=False) == model
    with pytest.raises(PreservationError):
        inspect_copy(copy, verify_files=True)
    assert path.read_bytes() == signed


@pytest.mark.parametrize(("fmt", "code"), [("pt", False), ("mlx", True)])
def test_unproven_format_and_repository_code_are_ineligible(
    tmp_path: Path, fmt: str, code: bool
) -> None:
    copy = _saved(tmp_path, fmt=fmt, code=code)
    with pytest.raises(ValueError):
        inspect_copy(copy, verify_files=False)


def test_legacy_requires_an_exact_hub_selection_and_original_notice(
    tmp_path: Path,
) -> None:
    copy = _saved(tmp_path)
    with directory(copy.store) as root:
        manifest = read_capture(root, copy.identity.manifest_id, copy.trust)
    (member,) = manifest.members
    without_notice = tuple(f for f in member.files if f.path != NOTICE_PATH)
    for changed in (
        member.model_copy(update={"files": without_notice}),
        member.model_copy(update={"origin_revision": "b" * 40}),
    ):
        with pytest.raises(PreservationError):
            project_owner_capture(
                copy.store, manifest.model_copy(update={"members": (changed,)})
            )
