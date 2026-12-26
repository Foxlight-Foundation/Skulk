"""An old, owner-signed Hub archive can travel without a retained model card."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
from foxlight_model_preservation.archives import verify_archive
from foxlight_model_preservation.assurance import load_retained_card, retain_card
from foxlight_model_preservation.cards import (
    ModelCardEnvelope,
    card_identity,
    identity_json,
)
from foxlight_model_preservation.local_host.owner import Copy, Journal
from foxlight_model_preservation.local_host.selection import (
    NOTICE,
    NOTICE_PATH,
    hub_recipe,
)
from foxlight_model_preservation.local_host.skulk_link import selection
from foxlight_model_preservation.models import (
    Manifest,
    PreservationError,
    Recipe,
    RecipeMember,
    TrustProfile,
)
from foxlight_model_preservation.signing import create_key, encode_record, load_key
from foxlight_model_preservation.storage import (
    directory,
    manifest_path,
    object_path,
    pack,
)
from pydantic import JsonValue

from skulk.store import sovereign_legacy, sovereign_library
from skulk.store.preservation_pmf import read_capture
from skulk.store.sovereign_legacy import project_missing_engines, project_owner_capture
from skulk.store.sovereign_library import LibraryCopy, inspect_copy
from skulk.utils.runtime_files import private_directory, write_private


def _with_older_card(
    recipe: Recipe,
    source: Path,
    draft: Path,
    key: Path,
    trust: TrustProfile,
    change: dict[str, JsonValue],
) -> RecipeMember:
    """Attach the card an older compiler signed: today's card with ``change``."""
    manifest_id = pack(recipe, {"base": source}, draft, (load_key(key, None),))
    with directory(draft) as root:
        manifest = read_capture(root, manifest_id, trust)
    (member,) = project_owner_capture(draft, manifest).members
    card = load_retained_card(identity_json(member.retained_card)).envelope
    document = card.model_dump(mode="json", exclude={"card_id"}) | {
        "card": card.card | change,
        "artifact": card.artifact.model_dump(mode="json") | {"format": "safetensors"},
    }
    document["card_id"] = card_identity(document)
    signed = ModelCardEnvelope.model_validate_json(identity_json(document))
    return recipe.members[0].model_copy(
        update={
            "artifact_identity": member.artifact_identity,
            "loader_root": member.loader_root,
            "format": "safetensors",
            "retained_card": retain_card(signed).model_dump(mode="json"),
        }
    )


def _tensors(tensors: dict[str, list[int]], fmt: str = "pt") -> bytes:
    """Build a small file of BF16 tensors with these names and shapes."""
    header: dict[str, object] = {"__metadata__": {"format": fmt}}
    offset = 0
    for name, shape in tensors.items():
        end = offset + 2 * math.prod(shape)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header).encode()
    return len(encoded).to_bytes(8, "little") + encoded + bytes(offset)


_Q, _K = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
)
_PARTS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
_WHOLE = "consolidated.safetensors"


def _published_twice() -> dict[str, bytes]:
    """Return the weights as Mistral publishes them: in parts and as one file."""
    return {
        _PARTS[0]: _tensors({_Q: [8, 16]}),
        _PARTS[1]: _tensors({_K: [4, 16]}),
        "model.safetensors.index.json": json.dumps(
            {"metadata": {}, "weight_map": {_Q: _PARTS[0], _K: _PARTS[1]}}
        ).encode(),
        _WHOLE: _tensors(
            {
                "layers.0.attention.wk.weight": [4, 16],
                "layers.0.attention.wq.weight": [8, 16],
            }
        ),
    }


def _saved(
    tmp_path: Path,
    *,
    fmt: str = "mlx",
    code: bool = False,
    change: dict[str, JsonValue] | None = None,
    weights: dict[str, bytes] | None = None,
) -> LibraryCopy:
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
    if weights is not None:
        del config["quantization_config"]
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
    bodies = {"config.json": json.dumps(config).encode()} | (
        {"model.safetensors": len(header).to_bytes(8, "little") + header + bytes(1024)}
        if weights is None
        else weights
    )
    for path, body in bodies.items():
        (source / path).write_bytes(body)
    (source / NOTICE_PATH).write_bytes(NOTICE)
    recipe, _ = hub_recipe(
        "example-org/tiny-model",
        "a" * 40,
        {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in bodies.items()},
        task="text-generation",
    )
    if change is not None:
        member = _with_older_card(
            recipe, source, tmp_path / "draft", key, trust, change
        )
        recipe = recipe.model_copy(update={"members": (member,)})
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
    _, _, digest = next(f for f in model.files if f[0] == "model.safetensors")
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


def test_weights_published_twice_run_from_the_parts(tmp_path: Path) -> None:
    copy = _saved(tmp_path, weights=_published_twice())
    before = {p: p.read_bytes() for p in copy.store.rglob("*") if p.is_file()}

    model = inspect_copy(copy, verify_files=True)

    paths = {path for path, _, _ in model.files}
    assert set(_PARTS) <= paths and _WHOLE not in paths
    assert "vllm-cuda" in model.card.placement.compatible_backends
    assert "mlx" not in model.card.placement.compatible_backends
    assert model.card.is_custom and not model.card.trust_remote_code
    # The copy keeps both sets, exactly as they were signed.
    assert {p: p.read_bytes() for p in copy.store.rglob("*") if p.is_file()} == before


def test_ordinary_weights_run_without_an_mlx_declaration(tmp_path: Path) -> None:
    weights = {"model.safetensors": _tensors({_Q: [8, 16], _K: [4, 16]})}
    model = inspect_copy(_saved(tmp_path, weights=weights), verify_files=True)
    assert "vllm-cuda" in model.card.placement.compatible_backends


@pytest.mark.parametrize(
    "change",
    [
        # The single file holds something the parts do not.
        {_WHOLE: _tensors({"wq": [8, 16], "wk": [4, 16], "vision": [2, 2]})},
        {_WHOLE: _tensors({"wq": [8, 16], "wk": [2, 16]})},
        # The index does not account for every tensor or every other file.
        {
            "model.safetensors.index.json": json.dumps(
                {"metadata": {}, "weight_map": {_Q: _PARTS[0]}}
            ).encode()
        },
        {"extra.safetensors": _tensors({"extra": [2, 2]})},
        # Some parts say MLX and some do not.
        {_PARTS[0]: _tensors({_Q: [8, 16]}, "mlx")},
    ],
)
def test_two_sets_of_weights_that_differ_stay_refused(
    tmp_path: Path, change: dict[str, bytes]
) -> None:
    copy = _saved(tmp_path, weights=_published_twice() | change)
    with pytest.raises(ValueError):
        inspect_copy(copy, verify_files=False)


_NO_ENGINES: dict[str, JsonValue] = {"placement": {"compatible_backends": []}}


def test_a_copy_saved_before_its_model_was_known_gets_its_engines(
    tmp_path: Path,
) -> None:
    copy = _saved(tmp_path, change=_NO_ENGINES)
    before = {p: p.read_bytes() for p in copy.store.rglob("*") if p.is_file()}

    model = inspect_copy(copy, verify_files=True)

    assert "mlx" in model.card.placement.compatible_backends
    assert model.card.is_custom and model.card.registry_card_id is None
    assert {p: p.read_bytes() for p in copy.store.rglob("*") if p.is_file()} == before
    # Another owner's receipt is never enough to work out new facts.
    assert copy.home
    write_private(copy.home / "journal.json", encode_record(Journal()))
    with pytest.raises(PreservationError):
        inspect_copy(copy, verify_files=False)


@pytest.mark.parametrize(
    "change",
    [
        {"placement": {"compatible_backends": ["vllm-cuda"]}},
        _NO_ENGINES | {"tasks": ["TextEmbedding"]},
        _NO_ENGINES | {"trust_remote_code": True},
    ],
)
def test_a_signed_card_that_disagrees_keeps_its_own_facts(
    tmp_path: Path, change: dict[str, JsonValue]
) -> None:
    copy = _saved(tmp_path, change=change)
    with directory(copy.store) as root:
        manifest = read_capture(root, copy.identity.manifest_id, copy.trust)
    assert project_missing_engines(copy.store, manifest) is None


def test_a_copy_that_still_has_no_engine_is_listed_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _saved(tmp_path, change=_NO_ENGINES)

    def unreadable(_store: Path, _manifest: Manifest) -> None:
        raise PreservationError("explicit_admission_required")

    monkeypatch.setattr(sovereign_legacy, "project_missing_engines", unreadable)
    model = inspect_copy(copy, verify_files=False)
    assert not model.card.placement.compatible_backends


def test_a_copy_that_names_an_engine_reads_the_owners_records_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Looking for missing engines adds no journal read to an ordinary copy."""
    copy = _saved(
        tmp_path, change={"placement": {"compatible_backends": ["vllm-cuda"]}}
    )
    reads: list[LibraryCopy] = []

    def owner_current(checked: LibraryCopy) -> bool:
        reads.append(checked)
        return True

    monkeypatch.setattr(sovereign_library, "owner_current", owner_current)
    model = inspect_copy(copy, verify_files=False)

    assert model.card.placement.compatible_backends == {"vllm-cuda"}
    assert len(reads) == 1


async def test_the_engines_are_found_inside_an_event_loop_too(tmp_path: Path) -> None:
    copy = _saved(tmp_path, change=_NO_ENGINES)
    assert inspect_copy(copy, verify_files=False).card.placement.compatible_backends
