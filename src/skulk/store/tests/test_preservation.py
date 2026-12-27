"""Receiver trust, atomic publication and ordinary offline catalog recovery."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, cast

import foxlight_model_preservation.registry_proof as proof_verifier
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from foxlight_model_preservation.assurance import retain_card
from foxlight_model_preservation.cards import (
    ArtifactFile,
    ModelCardEnvelope,
    bundle_identity,
    create_card,
    identity_json,
)
from foxlight_model_preservation.models import (
    Intake,
    Manifest,
    PreservationError,
    Recipe,
    RecipeMember,
    SourceFile,
    TrustProfile,
)
from foxlight_model_preservation.registry_proof import (
    RegistryProof,
    create_registry_proof,
)
from foxlight_model_preservation.signing import (
    create_key,
    load_key,
)
from foxlight_model_preservation.storage import pack, restore
from pydantic import JsonValue

import skulk.download.download_utils as download_utils
import skulk.store.preservation as preservation
from skulk.shared.models.registry import REGISTRY_PROOF_ANCHOR
from skulk.shared.types.worker.downloads import FileListEntry
from skulk.store.installed_cards import build_installed_card_record, read_installed_card
from skulk.store.model_store import ModelStore
from skulk.store.preservation_cli import main

if TYPE_CHECKING:
    from skulk.store.sovereign_library import LibraryModel


@dataclass(frozen=True)
class _Capture:
    store: Path
    manifest_id: str
    trust: TrustProfile
    trust_path: Path


def _registry_proof(
    card: ModelCardEnvelope, root_path: Path, *, expired: bool
) -> RegistryProof:
    signer = Ed25519PrivateKey.generate()
    expires = (datetime.now(UTC) + timedelta(days=-1 if expired else 30)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    key: dict[str, JsonValue] = {
        "keytype": "ed25519",
        "scheme": "ed25519",
        "keyval": {"public": signer.public_key().public_bytes_raw().hex()},
    }
    key_id = hashlib.sha256(identity_json(key)).hexdigest()

    def signed(role: str, payload: dict[str, JsonValue]) -> bytes:
        content: dict[str, JsonValue] = {
            "_type": role,
            "spec_version": "1.0.31",
            "version": 1,
            "expires": expires,
            **payload,
        }
        return identity_json(
            {
                "signed": content,
                "signatures": [
                    {"keyid": key_id, "sig": signer.sign(identity_json(content)).hex()}
                ],
            }
        )

    def binding(data: bytes) -> dict[str, JsonValue]:
        return {
            "version": 1,
            "length": len(data),
            "hashes": {"sha256": hashlib.sha256(data).hexdigest()},
        }

    root = signed(
        "root",
        {
            "consistent_snapshot": True,
            "keys": {key_id: key},
            "roles": {
                role: {"keyids": [key_id], "threshold": 1}
                for role in ("root", "timestamp", "snapshot", "targets")
            },
        },
    )
    target_path = f"v1/cards/{card.card_id}.json"
    target = identity_json(card.model_dump(mode="json"))
    targets = signed(
        "targets",
        {
            "targets": {
                target_path: {
                    "length": len(target),
                    "hashes": {"sha256": hashlib.sha256(target).hexdigest()},
                }
            }
        },
    )
    snapshot = signed("snapshot", {"meta": {"targets.json": binding(targets)}})
    timestamp = signed("timestamp", {"meta": {"snapshot.json": binding(snapshot)}})
    root_path.write_bytes(root)
    return create_registry_proof(
        trusted_root=root,
        root_chain=(),
        timestamp=timestamp,
        snapshot=snapshot,
        targets=targets,
        target_path=target_path,
        target=target,
    )


def _git_object_id(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode()
    return "git-sha1:" + hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def _capture(
    temporary: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    registry: bool = False,
    owner_bundle: bool = False,
    vision: bool = False,
    gguf_vision: bool = False,
    sidecar: str = "",
    code: bool = False,
    expired: bool = False,
    invalid_proof: bool = False,
    incomplete: bool = False,
    companion: bool = False,
    split: bool = False,
    complete_split: bool = False,
    composite: bool = False,
    reserved_metadata: bool = False,
    git_files: tuple[str, ...] = (),
    extra_files: tuple[str, ...] = (),
    mlx_layout: Literal[
        "none",
        "unindexed",
        "indexed",
        "missing",
        "escape",
        "malformed",
        "split-missing",
        "split-complete",
        "no-weights",
    ] = "none",
) -> _Capture:
    from foxlight_model_preservation.local_host.selection import NOTICE, NOTICE_PATH

    source = temporary / "source"
    source.mkdir()
    (source / "model.gguf").write_bytes(b"synthetic-weights")
    (source / "LICENSE").write_text("Synthetic test fixture only")
    files = ("LICENSE",) if incomplete else ("LICENSE", "model.gguf")
    selected = "model.gguf"
    if reserved_metadata:
        nested = source / "weights" / ".skulk"
        nested.mkdir(parents=True)
        (nested / "installed-card.json").write_text("{}")
        files += ("weights/.skulk/installed-card.json",)
    if split:
        selected = "model-00001-of-00002.gguf"
        (source / selected).write_bytes(b"first")
        (source / "a.gguf").write_bytes(b"unrelated-complete-quant")
        files = ("LICENSE", "a.gguf", selected)
        if complete_split:
            (source / "model-00002-of-00002.gguf").write_bytes(b"second")
            files += ("model-00002-of-00002.gguf",)
    if mlx_layout != "none":
        (source / "config.json").write_text('{"model_type":"llama"}')
        (source / "model.safetensors").write_bytes(b"synthetic-weights")
        files = ("LICENSE", "config.json", "model.safetensors")
        if mlx_layout == "no-weights":
            files = ("LICENSE", "config.json")
        elif mlx_layout.startswith("split-"):
            (source / "model-00001-of-00002.safetensors").write_bytes(b"first")
            files = ("LICENSE", "config.json", "model-00001-of-00002.safetensors")
            if mlx_layout == "split-complete":
                (source / "model-00002-of-00002.safetensors").write_bytes(b"second")
                files += ("model-00002-of-00002.safetensors",)
        elif mlx_layout != "unindexed":
            reference = (
                "../outside.safetensors"
                if mlx_layout == "escape"
                else "absent.safetensors"
                if mlx_layout == "missing"
                else "model.safetensors"
            )
            (temporary / "outside.safetensors").write_bytes(b"outside")
            (source / "model.safetensors.index.json").write_text(
                "invalid"
                if mlx_layout == "malformed"
                else json.dumps(
                    {
                        "metadata": {"total_size": 16},
                        "weight_map": {"tensor": reference},
                    }
                )
            )
            files += ("model.safetensors.index.json",)
    body: dict[str, JsonValue] = {
        "model_id": "example/recovered",
        "source_revision": "a" * 40,
        "storage_size": {"in_bytes": 16},
        "n_layers": 1,
        "hidden_size": 16,
        "supports_tensor": False,
        "tasks": ["TextGeneration"],
        "trust_remote_code": code,
        "gguf_file": selected if not incomplete and mlx_layout == "none" else None,
    }
    if composite:
        body["components"] = [
            {
                "component_name": "encoder",
                "component_path": "encoder",
                "storage_size": {"in_bytes": 16},
                "can_shard": False,
            }
        ]
    if companion:
        body["runtime"] = {
            "assistant_model_repo": "example/assistant",
            "assistant_model_revision": "b" * 40,
        }
    if sidecar and sidecar not in ("local", "missing"):
        runtime = {
            "assistant": {
                "assistant_model_repo": "example/helper",
                "assistant_model_revision": "b" * 40,
            },
            "mtp_sidecar": {
                "mtp_sidecar_repo": "example/helper",
                "mtp_sidecar_revision": "b" * 40,
                "mtp_heads": True,
            },
            "served_draft": {
                "served_spec_draft_repo": "example/helper",
                "served_spec_draft_revision": "b" * 40,
                "served_spec_draft_file": "draft.gguf",
            },
        }
        body["runtime"] = cast(JsonValue, runtime[sidecar])
    if sidecar in ("local", "missing"):
        body["runtime"] = {
            "served_spec_draft_repo": "example/recovered",
            "served_spec_draft_file": "draft.gguf",
            "served_spec_draft_revision": "a" * 40,
        }
    if owner_bundle:
        (source / NOTICE_PATH).write_bytes(NOTICE)
        if mlx_layout == "none":
            files = ("model.gguf",)
        for extra in {*git_files, *extra_files} - set(files):
            (source / extra).write_bytes(b"synthetic-extra")
            files += (extra,)
        if vision:
            body["gguf_file"] = None
            body["vision"] = {
                "model_type": "qwen3_5",
                "image_token_id": 248056,
                "processor_repo": "example/recovered",
                "processor_revision": "a" * 40,
            }
            files = (
                "config.json",
                "model.safetensors",
                "preprocessor_config.json",
                "tokenizer.json",
            )
            for filename in files:
                (source / filename).write_bytes(b"{}")
        if gguf_vision:
            (source / "mmproj.gguf").write_bytes(b"projector")
            body["vision"] = {
                "model_type": "qwen4exp",
                "weights_repo": "example/recovered",
                "projector_file": "mmproj.gguf",
                "projector_size": 9,
            }
            body["placement"] = {"compatible_backends": ["llama_server-cpu"]}
            files += ("mmproj.gguf",)
        if sidecar == "local":
            (source / "draft.gguf").write_bytes(b"local-draft")
            files += ("draft.gguf",)
    if registry or owner_bundle:
        declared = tuple(
            ArtifactFile(
                path=name,
                size_bytes=(source / name).stat().st_size,
                object_id=_git_object_id((source / name).read_bytes())
                if name in git_files
                else "sha256:"
                + hashlib.sha256((source / name).read_bytes()).hexdigest(),
            )
            for name in files
        )
        body["artifact_bundle"] = {
            "bundle_id": bundle_identity(declared),
            "files": [item.model_dump(mode="json") for item in declared],
            "download_size": sum(item.size_bytes for item in declared),
        }
    if owner_bundle:
        files += (NOTICE_PATH,)
    card = create_card(body)
    proof = None
    if registry:
        root_path = temporary / "root.json"
        proof = _registry_proof(card, root_path, expired=expired)
        monkeypatch.setattr(preservation, "REGISTRY_PROOF_ANCHOR", root_path)
        if invalid_proof:
            proof = proof.model_copy(update={"anchor_sha256": "0" * 64})
    retained = retain_card(card, registry_proof=proof)
    member = RecipeMember(
        member_id="primary",
        role="base",
        format=card.artifact.format,
        origin_repository=card.artifact.repository,
        origin_revision=card.artifact.revision,
        artifact_identity=card.artifact.bundle.bundle_id
        if owner_bundle and card.artifact.bundle
        else card.card_id,
        retained_card=cast(dict[str, JsonValue], retained.model_dump(mode="json")),
        intake=Intake(
            audience="private",
            license_id="test",
            terms_reference="fixture",
            decision="synthetic fixture",
            notice_paths=(NOTICE_PATH,) if owner_bundle else ("LICENSE",),
        ),
        files=tuple(SourceFile(path=name) for name in files),
    )
    sources = {"primary": source}
    members = (member,)
    if sidecar and sidecar not in ("local", "missing"):
        helper = temporary / "helper"
        helper.mkdir()
        names = {
            "assistant": ("config.json", "model.safetensors"),
            "mtp_sidecar": ("mtp.safetensors",),
            "served_draft": ("draft.gguf",),
        }[sidecar]
        for name in names:
            (helper / name).write_bytes(
                b'{"model_type":"llama"}'
                if name == "config.json"
                else b"helper-weights"
            )
        (helper / NOTICE_PATH).write_bytes(NOTICE)
        sources["helper"] = helper
        members = (
            member.model_copy(update={"dependencies": ("helper",)}),
            RecipeMember(
                member_id="helper",
                role=sidecar,
                format="gguf" if sidecar == "served_draft" else "mlx",
                origin_repository="example/helper",
                origin_revision="b" * 40,
                artifact_identity="helper",
                intake=member.intake,
                files=tuple(SourceFile(path=name) for name in (*names, NOTICE_PATH)),
            ),
        )
    recipe = Recipe(
        schema_version="foxlight.model-preservation.v1",
        name="Synthetic",
        root_member="primary",
        workloads=("text",),
        runtime_requirements=(),
        members=members,
    )
    key_path, store = temporary / "owner.pem", temporary / "archive"
    trust = create_key(key_path, None)
    manifest = pack(recipe, sources, store, (load_key(key_path, None),))
    trust_path = temporary / "owner-trust.json"
    trust_path.write_text(trust.model_dump_json())
    return _Capture(store, manifest, trust, trust_path)


def test_owner_warning_and_separate_code_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch, code=True)
    home = tmp_path / "home"
    report = preservation.inspect_recovery(
        capture.store, capture.manifest_id, capture.trust
    )
    assert report.publication == "owner-only"
    assert report.requires_owner_acceptance and report.requires_code_permission
    with pytest.raises(PreservationError, match="accept this owner capture"):
        preservation.recover_home(
            capture.store, capture.manifest_id, capture.trust, home
        )
    with pytest.raises(PreservationError, match="code permission"):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            home,
            accept_owner_capture=True,
        )
    assert not home.exists()
    preservation.recover_home(
        capture.store,
        capture.manifest_id,
        capture.trust,
        home,
        accept_owner_capture=True,
        allow_repository_code=True,
    )
    record = read_installed_card(home / "model-store" / "example--recovered")
    assert record is not None and record.verification == "custom"
    assert record.model_card.registry_card_id is None
    assert (
        record.preservation is not None
        and record.preservation.repository_code_authorized
    )


@pytest.mark.parametrize("registry", [False, True])
def test_fresh_process_normal_catalog_and_store_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: bool
) -> None:
    capture = _capture(tmp_path, monkeypatch, registry=registry)
    home = tmp_path / "home"
    report = preservation.recover_home(
        capture.store,
        capture.manifest_id,
        capture.trust,
        home,
        accept_owner_capture=not registry,
    )
    assert report.publication == ("registry-fresh" if registry else "owner-only")
    script = """
import asyncio, json, socket
from pathlib import Path
def denied(*args, **kwargs):
    raise AssertionError("network attempted")
socket.socket.connect = denied
socket.create_connection = denied
from skulk.shared.constants import add_model_search_path
from skulk.shared.models.model_cards import get_all_model_cards, ModelCard, ModelId
from skulk.shared.models.remote_code_approval import require_remote_code_approval
from skulk.store.config import load_skulk_config
from skulk.store.model_store import ModelStore
from skulk.store.installed_cards import verify_installed_card
config = load_skulk_config()
assert config and config.model_store and not config.model_store.download.allow_hf_fallback
root = Path(config.model_store.store_path)
assert Path(config.model_store.staging.node_cache_path) == Path.cwd() / "staging"
add_model_search_path(root)
async def check():
    cards = await get_all_model_cards()
    card = await ModelCard.load(ModelId("example/recovered"))
    assert any(item.model_id == card.model_id for item in cards)
    require_remote_code_approval(card)
    store = ModelStore(root)
    entry = store.get_entry(str(card.model_id))
    assert entry and entry.installed_card
    assert verify_installed_card(root / entry.store_path, entry.installed_card, verify_hashes=True)
    assert store.get_store_path(str(card.model_id)) == root / entry.store_path
    print(json.dumps({"selectable": True, "verification": entry.installed_card.verification, "custom": card.is_custom}))
asyncio.run(check())
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=home,
        env={
            **os.environ,
            "SKULK_HOME": str(home),
            # The recovered home must work with the registry out of reach.
            "SKULK_MODEL_REGISTRY_ENABLED": "false",
            "SKULK_MODELS_DIR": str(home / "models"),
            "SKULK_MODELS_PATH": "",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    observation = cast(object, json.loads(result.stdout))
    assert observation == {
        "selectable": True,
        "verification": "registry_verified" if registry else "custom",
        "custom": not registry,
    }
    index = home / "model-store" / "registry.json"
    index.unlink()
    rebuilt = ModelStore(home / "model-store")
    assert rebuilt.is_in_store("example/recovered")


def test_invalid_proof_never_downgrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch, registry=True, invalid_proof=True)
    with pytest.raises(PreservationError):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            tmp_path / "home",
            accept_owner_capture=True,
            allow_repository_code=True,
        )
    assert not (tmp_path / "home").exists()


def test_bundle_cannot_enroll_its_own_registry_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch, registry=True)
    monkeypatch.setattr(preservation, "REGISTRY_PROOF_ANCHOR", REGISTRY_PROOF_ANCHOR)
    with pytest.raises(PreservationError):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            tmp_path / "home",
            accept_owner_capture=True,
            allow_repository_code=True,
        )
    assert not (tmp_path / "home").exists()


@pytest.mark.parametrize("boundary", ["restore", "flush"])
def test_registry_expiry_during_copy_blocks_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: Literal["restore", "flush"],
) -> None:
    capture = _capture(tmp_path, monkeypatch, registry=True)
    copied = False

    class Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Self:
            shift = timedelta(days=60 if copied else 0).total_seconds()
            return cls.fromtimestamp(datetime.now(tz).timestamp() + shift, tz)

    def delayed_restore(
        store: Path, manifest_id: str, trust: TrustProfile, destination: Path
    ) -> Manifest:
        nonlocal copied
        result = restore(store, manifest_id, trust, destination)
        copied = boundary == "restore"
        return result

    def delayed_flush(root: Path) -> None:
        nonlocal copied
        assert root.is_dir()
        copied = True

    if boundary == "flush":
        monkeypatch.setattr(preservation, "flush_tree", delayed_flush)
    monkeypatch.setattr(proof_verifier, "datetime", Clock)
    monkeypatch.setattr(preservation, "restore", delayed_restore)
    with pytest.raises(PreservationError):
        preservation.recover_home(
            capture.store, capture.manifest_id, capture.trust, tmp_path / "home"
        )
    assert copied and not (tmp_path / "home").exists()


def test_concurrent_destination_is_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch)
    home = tmp_path / "home"

    def competing_creator(staging: Path) -> None:
        assert staging.is_dir()
        home.mkdir()
        (home / "keep").write_text("existing operator data")

    monkeypatch.setattr(preservation, "flush_tree", competing_creator)
    with pytest.raises(FileExistsError):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            home,
            accept_owner_capture=True,
        )
    assert (home / "keep").read_text() == "existing operator data"


def test_historical_is_explicit_custom_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch, registry=True, expired=True)
    with pytest.raises(PreservationError):
        preservation.inspect_recovery(capture.store, capture.manifest_id, capture.trust)
    report = preservation.recover_home(
        capture.store,
        capture.manifest_id,
        capture.trust,
        tmp_path / "home",
        mode="historical",
        accept_owner_capture=True,
    )
    assert report.publication == "registry-historical"
    assert report.requires_owner_acceptance
    record = read_installed_card(
        tmp_path / "home" / "model-store" / "example--recovered"
    )
    assert (
        record
        and record.verification == "custom"
        and record.model_card.registry_card_id is None
    )


def test_tamper_blocks_even_with_all_acceptances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch)
    weight = b"synthetic-weights"
    # Locate by content without relying on the worker's internal path format.
    selected = next(
        path
        for path in capture.store.rglob("*")
        if path.is_file() and path.read_bytes() == weight
    )
    selected.write_bytes(b"tampered-weights")
    with pytest.raises(PreservationError):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            tmp_path / "home",
            accept_owner_capture=True,
            allow_repository_code=True,
        )
    assert not (tmp_path / "home").exists()


def test_failure_keeps_destination_unpublished_and_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch)

    def interrupted(root: Path) -> None:
        assert root.is_dir()
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(preservation, "flush_tree", interrupted)
        with pytest.raises(KeyboardInterrupt):
            preservation.recover_home(
                capture.store,
                capture.manifest_id,
                capture.trust,
                tmp_path / "home",
                accept_owner_capture=True,
            )
        assert not (tmp_path / "home").exists()
        assert not list(tmp_path.glob(".skulk-recovery-*"))
    preservation.recover_home(
        capture.store,
        capture.manifest_id,
        capture.trust,
        tmp_path / "home",
        accept_owner_capture=True,
    )
    with pytest.raises(PreservationError, match="new home"):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            tmp_path / "home",
            accept_owner_capture=True,
        )


@pytest.mark.parametrize("companion,incomplete", [(True, False), (False, True)])
def test_unsupported_closure_or_incomplete_weights_never_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, companion: bool, incomplete: bool
) -> None:
    capture = _capture(
        tmp_path, monkeypatch, companion=companion, incomplete=incomplete
    )
    with pytest.raises(PreservationError, match="companions|weight layout"):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            tmp_path / "home",
            accept_owner_capture=True,
        )
    assert not (tmp_path / "home").exists()


def test_cli_and_wrong_owner_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capture = _capture(tmp_path, monkeypatch)
    assert (
        main(
            [
                "inspect",
                capture.manifest_id,
                "--store",
                str(capture.store),
                "--trust",
                str(capture.trust_path),
            ]
        )
        == 0
    )
    assert '"publication": "owner-only"' in capsys.readouterr().out
    other = create_key(tmp_path / "other.pem", None)
    with pytest.raises(PreservationError):
        preservation.inspect_recovery(capture.store, capture.manifest_id, other)
    assert (
        main(
            [
                "recover",
                capture.manifest_id,
                "--store",
                str(capture.store),
                "--trust",
                str(capture.trust_path),
                "--destination",
                str(tmp_path / "home"),
            ]
        )
        == 1
    )
    assert "accept this owner capture" in capsys.readouterr().err


@pytest.mark.parametrize("complete", [False, True])
def test_another_quant_cannot_mask_missing_selected_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, complete: bool
) -> None:
    capture = _capture(tmp_path, monkeypatch, split=True, complete_split=complete)
    home = tmp_path / "home"
    if complete:
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            home,
            accept_owner_capture=True,
        )
        assert home.exists()
    else:
        with pytest.raises(PreservationError, match="weight layout"):
            preservation.recover_home(
                capture.store,
                capture.manifest_id,
                capture.trust,
                home,
                accept_owner_capture=True,
            )
        assert not home.exists()


def test_composite_model_requires_the_closure_importer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch, composite=True)
    with pytest.raises(PreservationError, match="exact artifact bundle"):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            tmp_path / "home",
            accept_owner_capture=True,
        )


def test_nested_copied_sidecar_cannot_become_receiver_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _capture(tmp_path, monkeypatch, reserved_metadata=True)
    with pytest.raises(PreservationError, match="reserved Skulk"):
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            tmp_path / "home",
            accept_owner_capture=True,
        )
    assert not (tmp_path / "home").exists()


@pytest.mark.parametrize(
    "layout,accepted",
    [
        ("unindexed", True),
        ("indexed", True),
        ("missing", False),
        ("escape", False),
        ("malformed", False),
        ("split-missing", False),
        ("split-complete", True),
        ("no-weights", False),
    ],
)
def test_mlx_layouts_are_checked_before_issuing_a_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: Literal[
        "unindexed",
        "indexed",
        "missing",
        "escape",
        "malformed",
        "split-missing",
        "split-complete",
        "no-weights",
    ],
    accepted: bool,
) -> None:
    capture = _capture(tmp_path, monkeypatch, mlx_layout=layout)
    home = tmp_path / "home"
    if accepted:
        preservation.recover_home(
            capture.store,
            capture.manifest_id,
            capture.trust,
            home,
            accept_owner_capture=True,
        )
        record = read_installed_card(home / "model-store" / "example--recovered")
        assert record and record.schema_version == 3
    else:
        with pytest.raises(PreservationError, match="weight layout"):
            preservation.recover_home(
                capture.store,
                capture.manifest_id,
                capture.trust,
                home,
                accept_owner_capture=True,
            )
        assert not home.exists()


@pytest.mark.parametrize("publication", ["owner", "fresh", "historical"])
@pytest.mark.parametrize("format_name", ["mlx", "gguf"])
async def test_normal_complete_store_request_retains_receiving_evidence_without_hub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publication: Literal["owner", "fresh", "historical"],
    format_name: Literal["mlx", "gguf"],
) -> None:
    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=publication != "owner",
        expired=publication == "historical",
        mlx_layout="unindexed" if format_name == "mlx" else "none",
    )
    home = tmp_path / "home"
    await asyncio.to_thread(
        preservation.recover_home,
        capture.store,
        capture.manifest_id,
        capture.trust,
        home,
        mode="historical" if publication == "historical" else "fresh",
        accept_owner_capture=publication != "fresh",
    )
    directory = home / "model-store" / "example--recovered"
    before = read_installed_card(directory)
    assert before and before.preservation
    probes: list[str] = []

    async def forbidden_probe(*_args: object, **_kwargs: object) -> list[FileListEntry]:
        probes.append("hub")
        raise AssertionError("a complete recovered model must not contact the Hub")

    monkeypatch.setattr(download_utils, "fetch_file_list_with_cache", forbidden_probe)
    store = ModelStore(home / "model-store")
    status = await store.request_download(
        before.artifact_model_id,
        pinned_gguf=before.artifact_file,
        source_revision=before.artifact_revision,
        source_repository=before.artifact_repository,
        model_card=before.model_card,
    )
    assert status.status == "complete" and probes == []
    assert read_installed_card(directory) == before
    entry = store.get_entry(before.artifact_model_id)
    assert entry and entry.installed_card == before


@pytest.mark.parametrize("change", ["snapshot", "card", "bytes"])
def test_receiving_observations_are_scoped_to_unchanged_card_and_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Literal["snapshot", "card", "bytes"],
) -> None:
    capture = _capture(tmp_path, monkeypatch, registry=True, mlx_layout="unindexed")
    home = tmp_path / "home"
    preservation.recover_home(capture.store, capture.manifest_id, capture.trust, home)
    directory = home / "model-store" / "example--recovered"
    before = read_installed_card(directory)
    assert before and before.preservation
    card = before.model_card
    if change == "snapshot":
        card = card.model_copy(
            update={"registry_snapshot_id": "new-observation-of-same-card"}
        )
    elif change == "card":
        card = card.model_copy(update={"trust_remote_code": True})
    else:
        path = directory / "model.safetensors"
        path.write_bytes(b"x" * path.stat().st_size)
    after = build_installed_card_record(directory, card, previous_record=before)
    if change == "snapshot":
        assert after.preservation == before.preservation and after.schema_version == 3
        assert after.captured_at == before.captured_at
    else:
        assert after.preservation is None and after.schema_version == 2


def test_preserve_retains_explicit_original_registry_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from foxlight_model_preservation.assurance import load_retained_card
    from foxlight_model_preservation.storage import verify_store

    import skulk.store.preservation_export as exporter

    capture = _capture(tmp_path, monkeypatch, registry=True)
    source_home = tmp_path / "first-home"
    original_report = preservation.recover_home(
        capture.store, capture.manifest_id, capture.trust, source_home
    )
    manifest = verify_store(capture.store, capture.manifest_id, capture.trust)
    original = manifest.members[0].retained_card
    assert original is not None
    retained = load_retained_card(identity_json(original))
    monkeypatch.setattr(
        exporter, "REGISTRY_PROOF_ANCHOR", preservation.REGISTRY_PROOF_ANCHOR
    )
    archive = tmp_path / "second-archive"
    archive.mkdir()
    exported = exporter.preserve_installed(
        source_home / "model-store" / "example--recovered",
        archive,
        (load_key(tmp_path / "owner.pem", None),),
        retained_card=retained,
    )
    report = preservation.inspect_recovery(archive, exported, capture.trust)
    assert report.publication == "registry-fresh"
    assert report.card_id == original_report.card_id
    assert (
        report.file_coverage == "complete-sha256"
        and not report.requires_owner_acceptance
    )
    assert retained.registry_proof
    automatic_archive = tmp_path / "automatic-archive"
    automatic_archive.mkdir()
    automatic = exporter.preserve_installed(
        source_home / "model-store" / "example--recovered",
        automatic_archive,
        (load_key(tmp_path / "owner.pem", None),),
    )
    automatic_manifest = verify_store(automatic_archive, automatic, capture.trust)
    assert automatic_manifest.members[0].retained_card == original
    forged = retained.model_copy(
        update={
            "registry_proof": retained.registry_proof.model_copy(
                update={"anchor_sha256": "0" * 64}
            )
        }
    )
    with pytest.raises(PreservationError):
        exporter.preserve_installed(
            source_home / "model-store" / "example--recovered",
            archive,
            (load_key(tmp_path / "owner.pem", None),),
            retained_card=forged,
        )
    assert len(list((archive / "manifests").glob("*.json"))) == 1


def test_future_card_properties_remain_verifiable_without_unsafe_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    from foxlight_model_preservation.assurance import load_retained_card
    from foxlight_model_preservation.cards import create_card
    from foxlight_model_preservation.signing import digest, encode_record, sign_manifest
    from foxlight_model_preservation.storage import (
        atomic_bytes,
        directory,
        manifest_path,
        verify_store,
    )

    capture = _capture(tmp_path, monkeypatch)
    manifest = verify_store(capture.store, capture.manifest_id, capture.trust)
    original = manifest.members[0].retained_card
    assert original is not None
    retained = load_retained_card(identity_json(original))
    raw_card = dict(retained.envelope.card)
    raw_card["future_runtime_contract"] = {"required": True, "version": 99}
    # Use the ordinary public writer: additive metadata is identity-bound and
    # preservable even though this runtime cannot interpret the new requirement.
    future_card = create_card(raw_card, alias=retained.envelope.alias)
    envelope = future_card.model_dump(mode="json")
    future = {
        **original,
        "card_base64": base64.b64encode(identity_json(envelope)).decode(),
    }
    member = manifest.members[0].model_copy(update={"retained_card": future})
    updated = manifest.model_copy(update={"members": (member, *manifest.members[1:])})
    identity = digest(encode_record(updated))
    signed = sign_manifest(updated, (load_key(tmp_path / "owner.pem", None),))
    with directory(capture.store) as root:
        atomic_bytes(root, manifest_path(identity), encode_record(signed))
    assert (
        verify_store(capture.store, identity, capture.trust).members[0].retained_card
        == future
    )
    restore(capture.store, identity, capture.trust, tmp_path / "future-files")
    with pytest.raises(
        preservation.RecoveryCompatibilityError, match="compatible reader"
    ):
        preservation.inspect_recovery(capture.store, identity, capture.trust)


@pytest.mark.parametrize("portable", [False, True])
def test_derived_runtime_view_keeps_original_signed_source_across_recapture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, portable: bool
) -> None:
    from foxlight_model_preservation.assurance import load_retained_card
    from foxlight_model_preservation.storage import object_path, verify_store

    import skulk.store.preservation_export as exporter
    import skulk.store.preservation_provenance as provenance
    from skulk.store.installed_cards import write_installed_card
    from skulk.store.preservation_pmf import verify_capture

    capture = _capture(tmp_path, monkeypatch, registry=True)
    first_home = tmp_path / "first-view"
    preservation.recover_home(
        capture.store, capture.manifest_id, capture.trust, first_home
    )
    original_manifest = verify_store(capture.store, capture.manifest_id, capture.trust)
    original = original_manifest.members[0].retained_card
    assert original is not None
    primary = first_home / "model-store/example--recovered"
    record = read_installed_card(primary)
    assert record is not None
    # Runtime-derived header facts can differ from the original signed view.
    write_installed_card(
        primary,
        record.model_copy(
            update={
                "model_card": record.model_card.model_copy(
                    update={"hidden_size": record.model_card.hidden_size + 16}
                )
            }
        ),
    )
    monkeypatch.setattr(
        exporter, "REGISTRY_PROOF_ANCHOR", preservation.REGISTRY_PROOF_ANCHOR
    )

    def no_cached_card(card_id: str) -> None:
        return None

    monkeypatch.setattr(provenance, "cached_registry_card", no_cached_card)
    for number in (1, 2):
        archive = tmp_path / f"derived-archive-{number}"
        archive.mkdir()
        identity = exporter.preserve_installed(
            primary,
            archive,
            (load_key(tmp_path / "owner.pem", None),),
            portable=portable,
        )
        manifest = verify_capture(archive, identity, capture.trust)
        root = load_retained_card(identity_json(manifest.members[0].retained_card))
        assert root.registry_proof is None
        assert (
            preservation.inspect_recovery(archive, identity, capture.trust).publication
            == "owner-only"
        )
        evidence = next(
            member
            for member in manifest.members
            if member.member_id == "source-evidence"
        )
        source = next(
            file for file in evidence.files if file.path == "registry-source-card.json"
        )
        assert (
            load_retained_card(
                (archive / object_path(source.sha256)).read_bytes()
            ).model_dump(mode="json")
            == original
        )
        if number == 1:
            second_home = tmp_path / "second-view"
            preservation.recover_home(
                archive, identity, capture.trust, second_home, accept_owner_capture=True
            )
            primary = second_home / "model-store/example--recovered"
    retained_file = (
        primary.parent.parent
        / "preservation/source-evidence/source-evidence/registry-source-card.json"
    )
    retained_file.write_bytes(retained_file.read_bytes() + b"x")
    rejected = tmp_path / "bad-source-archive"
    rejected.mkdir()
    with pytest.raises(PreservationError, match="integrity"):
        exporter.preserve_installed(
            primary, rejected, (load_key(tmp_path / "owner.pem", None),)
        )


@pytest.mark.parametrize(
    "registry,expired,code,invalid",
    [
        (False, False, True, False),
        (True, False, False, False),
        (True, True, False, False),
        (True, False, False, True),
    ],
)
def test_pmf_cannot_change_registry_or_code_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: bool,
    expired: bool,
    code: bool,
    invalid: bool,
) -> None:
    from foxlight_model_preservation.pmf_preservation import import_preservation

    from skulk.store.preservation_pmf import read_recovered_capture

    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=registry,
        expired=expired,
        code=code,
        invalid_proof=invalid,
    )
    archive = tmp_path / "pmf"
    result = import_preservation(
        capture.store,
        capture.manifest_id,
        capture.trust,
        archive,
        (load_key(tmp_path / "owner.pem", None),),
    )
    identity = result.output_identity
    shutil.rmtree(capture.store)
    home = tmp_path / "home"
    if invalid:
        with pytest.raises(PreservationError):
            preservation.recover_home(
                archive,
                identity,
                capture.trust,
                home,
                mode="historical",
                accept_owner_capture=True,
                allow_repository_code=True,
            )
        assert not home.exists()
        return
    if expired:
        with pytest.raises(PreservationError):
            preservation.inspect_recovery(archive, identity, capture.trust)
    report = preservation.inspect_recovery(
        archive, identity, capture.trust, mode="historical" if expired else "fresh"
    )
    assert report.publication == (
        "registry-historical"
        if expired
        else "registry-fresh"
        if registry
        else "owner-only"
    )
    assert report.requires_code_permission == code
    if code:
        with pytest.raises(PreservationError, match="code permission"):
            preservation.recover_home(
                archive, identity, capture.trust, home, accept_owner_capture=True
            )
        assert not home.exists()
    preservation.recover_home(
        archive,
        identity,
        capture.trust,
        home,
        mode="historical" if expired else "fresh",
        accept_owner_capture=report.requires_owner_acceptance,
        allow_repository_code=code,
    )
    # A changed original record is refused again at the live-store boundary.
    document = home / "preservation/documents/preservation-envelope"
    document.write_bytes(document.read_bytes() + b" ")
    with pytest.raises(PreservationError):
        read_recovered_capture(home / "preservation", identity, capture.trust)


def test_a_proof_cannot_substitute_a_shipped_registry_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore refuses a proof whose root chain carries a different shipped root."""
    import base64

    from foxlight_model_preservation.assurance import load_retained_card
    from foxlight_model_preservation.storage import verify_store

    from skulk.shared.models.registry import shipped_registry_roots

    capture = _capture(tmp_path, monkeypatch, registry=True)
    manifest = verify_store(capture.store, capture.manifest_id, capture.trust)
    member = manifest.members[0]
    assert member.retained_card is not None
    evidence = preservation.inspect_registry_evidence(member, mode="historical")
    assert evidence.publication == "registry-historical"
    retained = load_retained_card(identity_json(member.retained_card))
    assert retained.registry_proof is not None
    shipped = shipped_registry_roots()
    document = cast(dict[str, dict[str, object]], json.loads(shipped[max(shipped)]))
    document["signed"]["expires"] = "2099-01-01T00:00:00Z"
    forged = base64.b64encode(json.dumps(document).encode()).decode()
    altered = retain_card(
        retained.envelope,
        registry_proof=retained.registry_proof.model_copy(
            update={"root_chain": (forged,)}
        ),
    )
    forged_member = member.model_copy(
        update={
            "retained_card": cast(dict[str, JsonValue], altered.model_dump(mode="json"))
        }
    )
    with pytest.raises(
        PreservationError, match="differs from the root this release ships"
    ):
        preservation.inspect_registry_evidence(forged_member, mode="historical")


def test_cached_registry_proofs_anchor_at_the_first_root_and_carry_shipped_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New proofs stay verifiable by releases that ship only the first root."""
    from types import SimpleNamespace

    import skulk.store.preservation_provenance as provenance
    from skulk.shared.models.registry import shipped_registry_roots

    shipped = shipped_registry_roots()
    newest = max(shipped)
    cache = tmp_path / "cache"
    metadata = cache / "metadata"
    history = metadata / "root_history"
    history.mkdir(parents=True)
    for name in ("timestamp.json", "snapshot.json", "targets.json"):
        (metadata / name).write_text("{}")
    (cache / "last-known-good-catalog.json").write_text("{}")
    for version, data in shipped.items():
        (history / f"{version}.root.json").write_bytes(data)
    successor = cast(dict[str, dict[str, object]], json.loads(shipped[newest]))
    successor["signed"]["version"] = newest + 1
    successor_bytes = json.dumps(successor).encode()
    (history / f"{newest + 1}.root.json").write_bytes(successor_bytes)
    created: list[tuple[bytes, tuple[bytes, ...]]] = []

    def create(
        *, trusted_root: bytes, root_chain: tuple[bytes, ...], **_: object
    ) -> str:
        created.append((trusted_root, root_chain))
        return "proof"

    def verify(*_: object, **__: object) -> SimpleNamespace:
        return SimpleNamespace(card="card")

    def encode(_: object) -> bytes:
        return b"{}"

    def retain(card: object, *, registry_proof: object) -> tuple[object, object]:
        return card, registry_proof

    monkeypatch.setattr(provenance, "create_registry_proof", create)
    monkeypatch.setattr(provenance, "verify_registry_proof", verify)
    monkeypatch.setattr(provenance, "encode_record", encode)
    monkeypatch.setattr(provenance, "retain_card", retain)
    assert provenance.cached_registry_card("card", cache=cache) == ("card", "proof")
    anchor, chain = created[0]
    assert anchor == REGISTRY_PROOF_ANCHOR.read_bytes()
    assert chain == (
        *(shipped[version] for version in sorted(shipped) if version > 1),
        successor_bytes,
    )
    # A cached root that differs from the shipped root of its version is not evidence.
    substituted = cast(dict[str, dict[str, object]], json.loads(shipped[newest]))
    substituted["signed"]["expires"] = "2099-01-01T00:00:00Z"
    (history / f"{newest}.root.json").write_bytes(json.dumps(substituted).encode())
    assert provenance.cached_registry_card("card", cache=cache) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reopen", [False, True])
async def test_sovereign_exact_copy_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reopen: bool
) -> None:
    """A real Sovereign client can review, start once, observe and lose access."""
    import asyncio

    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import (
        Selection,
        SkulkLink,
        selection,
    )

    from skulk.store.sovereign_library import LibraryCopy
    from skulk.store.sovereign_session import Connection, LibrarySession, Progress

    capture = _capture(tmp_path, monkeypatch, registry=True)
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    identity = selection("1" * 64, capture.manifest_id, archive)
    copy = LibraryCopy(capture.store, capture.trust, identity)
    connection = Connection(
        installation="2" * 64, cluster_id="3" * 64, label="Test cluster"
    )
    grant = [connection]
    submitted: list[str] = []
    verified: list[bool] = []
    observations: list[bytes] = []
    live = Progress(state="ready", instance_id="4" * 64)

    async def place(model: LibraryModel, operation: str) -> Progress:
        assert str(model.card.model_id) == "example/recovered"
        assert model.identity == identity
        submitted.append(operation)
        return Progress(state="starting", instance_id="4" * 64)

    async def observe(operation: str) -> Progress:
        assert submitted == [operation]
        return live

    session = LibrarySession(
        connection,
        grant=lambda: grant[0],
        locate=lambda _identity: copy,
        place=place,
        observe=observe,
        eligible=lambda _model: True,
    )
    loop = asyncio.get_running_loop()

    def transport(message: bytes) -> bytes:
        if json.loads(message)["action"] == "observe":
            observations.append(message)
        return asyncio.run_coroutine_threadsafe(session.exchange(message), loop).result(
            timeout=10
        )

    def lookup(identifier: str, verify: bool) -> Selection:
        assert identifier == identity.copy_id
        verified.append(verify)
        return identity

    link = SkulkLink(transport)
    assert await asyncio.to_thread(link.status) == {
        "state": "connected",
        "cluster_id": connection.cluster_id,
        "label": connection.label,
    }

    async def control(**body: JsonValue) -> dict[str, JsonValue]:
        return await asyncio.to_thread(link.control, body, lookup)

    review = await control(
        action="inspect",
        copy_id=identity.copy_id,
        manifest_id=identity.manifest_id,
        cluster_id=connection.cluster_id,
    )
    assert review["state"] == "available", review
    assert verified == [False] and not submitted
    op = review["operation_id"]
    for _ in range(2):
        assert (await control(action="place", operation_id=op))["state"] == "starting"
    assert submitted == [op] and verified == [False, True]
    assert (await control(action="observe", operation_id=op))["state"] == "ready"
    live = Progress(state="failed", instance_id="4" * 64)
    if reopen:
        # Reopening the desktop sheet sends a fresh inspection for this copy.
        reopened = await control(
            action="inspect",
            copy_id=identity.copy_id,
            manifest_id=identity.manifest_id,
            cluster_id=connection.cluster_id,
        )
        # The model stopped since, so the copy can be reviewed and started again.
        assert reopened["state"] == "available"
        assert reopened["operation_id"] != op
    else:
        # Replay a real wire observation. The client stops polling after ready.
        assert len(observations) == 1
        reply = cast(
            dict[str, JsonValue], json.loads(await session.exchange(observations[0]))
        )
        assert reply["state"] == "failed"
        assert reply["instance_id"] == live.instance_id
    assert submitted == [op]
    grant[0] = connection.model_copy(update={"installation": "5" * 64})
    assert await asyncio.to_thread(link.status) == {"state": "running"}
    grant[0] = connection
    assert await asyncio.to_thread(link.status) == {"state": "running"}


def test_sovereign_rechecks_bytes_after_read_only_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached inventory result cannot authorize changed files."""
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection
    from foxlight_model_preservation.storage import object_path

    from skulk.store.sovereign_library import LibraryCopy, inspect_copy

    capture = _capture(tmp_path, monkeypatch, registry=True)
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    identity = selection("1" * 64, capture.manifest_id, archive)
    copy = LibraryCopy(capture.store, capture.trust, identity)
    weight = next(
        file for file in archive.members[0].files if file.path == "model.gguf"
    )
    (capture.store / object_path(weight.sha256)).write_bytes(b"changed")
    assert inspect_copy(copy, verify_files=False).identity == identity
    with pytest.raises(PreservationError):
        inspect_copy(copy, verify_files=True)
    with pytest.raises(PreservationError, match="selection_changed"):
        inspect_copy(
            LibraryCopy(
                copy.store,
                copy.trust,
                identity.model_copy(update={"layout_id": "2" * 64}),
            ),
            verify_files=False,
        )


def test_sovereign_refuses_implicit_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner-only captures cannot acquire registry execution authority by matching a name."""
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection

    from skulk.store.sovereign_library import LibraryCopy, inspect_copy

    capture = _capture(tmp_path, monkeypatch)
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    copy = LibraryCopy(
        capture.store, capture.trust, selection("1" * 64, capture.manifest_id, archive)
    )
    with pytest.raises(PreservationError, match="explicit_admission_required"):
        inspect_copy(copy, verify_files=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("gguf", [False, True])
async def test_sovereign_bundled_vision_requires_data_only_pinned_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gguf: bool
) -> None:
    """A local processor is not permission to fetch companions or run Python."""
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.owner import Copy, Journal
    from foxlight_model_preservation.local_host.skulk_link import selection
    from foxlight_model_preservation.signing import encode_record

    from skulk.store.sovereign_library import (
        LibraryCopy,
        inspect_copy,
        placement_identity,
    )
    from skulk.utils.runtime_files import private_directory, write_private

    capture = _capture(
        tmp_path, monkeypatch, owner_bundle=True, vision=not gguf, gguf_vision=gguf
    )
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    identity = selection("1" * 64, capture.manifest_id, archive)
    home = tmp_path / "home"
    private_directory(home)
    copy = LibraryCopy(capture.store, capture.trust, identity, home)
    receipt = Copy(
        copy_id=identity.copy_id,
        manifest_id=identity.manifest_id,
        name="Vision",
        size_bytes=archive.total_bytes,
        member_count=len(archive.members),
        trust=capture.trust,
    )
    write_private(home / "journal.json", encode_record(Journal(copies=(receipt,))))
    with pytest.raises(PreservationError, match="explicit_admission_required"):
        inspect_copy(copy, verify_files=False)
    write_private(home / "capture-trust.json", encode_record(capture.trust))
    model = inspect_copy(copy, verify_files=True)
    assert model.owner_copy
    card = model.card
    assert placement_identity(card) == model.placement_id
    assert card.vision and card.artifact_bundle
    if not gguf:
        from skulk.store.preservation_closure import companion_selections

        assert card.vision.processor_repo
        assert companion_selections(card) == ()
        with pytest.raises(PreservationError, match="offline loader adapter"):
            companion_selections(card.model_copy(update={"is_custom": False}))
    if gguf:
        assert {path for path, _, _ in model.files} == {
            "model.gguf",
            "mmproj.gguf",
        }
        root = tmp_path / "staging"
        root.mkdir()
        folder = await _stage_offer(model, root)
        assert (folder / "mmproj.gguf").read_bytes() == b"projector"
        assert (folder / "model.gguf").read_bytes() == b"synthetic-weights"
        assert not (folder / ".sovereign-capture-notice.txt").exists()
    for change in (
        {"processor_repo": "example/elsewhere"},
        {"weights_repo": "example/elsewhere"},
        {"weights_revision": "b" * 40},
        {"processor_revision": "b" * 40},
        *(
            [
                {"projector_file": "missing.gguf"},
                {"projector_file": "model.gguf"},
                {"projector_size": 12},
                {"projector_file": None, "projector_size": None},
            ]
            if gguf
            else [{"model_type": "unknown"}]
        ),
    ):
        altered = card.vision.model_copy(update=change)
        assert placement_identity(card.model_copy(update={"vision": altered})) is None
    assert (
        placement_identity(card.model_copy(update={"trust_remote_code": True})) is None
    )
    bundle = card.artifact_bundle
    incomplete = bundle.model_copy(
        update={
            "files": tuple(
                f
                for f in bundle.files
                if f.path != ("mmproj.gguf" if gguf else "preprocessor_config.json")
            )
        }
    )
    assert (
        placement_identity(card.model_copy(update={"artifact_bundle": incomplete}))
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("draft", [False, True])
async def test_sovereign_registry_vision_copy_needs_the_current_signed_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, draft: bool, expired: bool
) -> None:
    """A saved catalog image model starts, but only as the catalog signs it today.

    The proof saved with it expires within days. That must not stop the copy.
    """
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection

    from skulk.shared.models.model_cards import ModelCard, ModelId
    from skulk.store import sovereign_library as library

    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=True,
        owner_bundle=True,
        gguf_vision=True,
        sidecar="local" if draft else "",
        expired=expired,
    )
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    model = library.inspect_copy(
        library.LibraryCopy(
            capture.store,
            capture.trust,
            selection("1" * 64, capture.manifest_id, archive),
        ),
        verify_files=True,
    )
    # The copy carries a local projection. Only the catalog's own card may run it.
    card = model.card.model_copy(
        update={"is_custom": False, "registry_card_id": model.placement_id}
    )
    assert model.owner_copy is None and card.vision and card.artifact_bundle
    assert library.placement_identity(card) == model.placement_id
    signed: list[ModelCard | None] = [card]

    def current(_: ModelId) -> ModelCard | None:
        return signed[0]

    monkeypatch.setattr(library, "get_current_registry_card", current)
    lookup = library.local_store_lookup(ModelStore(tmp_path / "store"))
    assert library.eligible(lookup, model) and library.approved(model)
    root = tmp_path / "staging"
    root.mkdir()
    folder = await _stage_offer(model, root)
    assert {item.name for item in folder.rglob("*.gguf")} == {
        "model.gguf",
        "mmproj.gguf",
        *(["draft.gguf"] if draft else []),
    }
    assert not (folder / ".sovereign-capture-notice.txt").exists()

    # Withdrawn, replaced, or no longer servable from this one signed bundle.
    for replacement in (
        None,
        card.model_copy(update={"registry_card_id": "card_" + "b" * 52}),
        card.model_copy(update={"is_custom": True}),
        card.model_copy(update={"qualification_only": True}),
        card.model_copy(
            update={
                "artifact_bundle": card.artifact_bundle.model_copy(
                    update={"files": card.artifact_bundle.files[:1]}
                )
            }
        ),
        *(
            card.model_copy(update={"vision": card.vision.model_copy(update=change)})
            for change in (
                {"processor_repo": "example/elsewhere"},
                {"weights_repo": "example/elsewhere"},
                {"weights_revision": "b" * 40},
                {"projector_file": "missing.gguf"},
                {"projector_size": 12},
            )
        ),
    ):
        signed[0] = replacement
        assert not library.eligible(lookup, model)
        assert not library.approved(model)


@pytest.mark.asyncio
async def test_sovereign_registry_mlx_copy_checks_small_files_by_git_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A signed Mac model stages when its small files match their Git object IDs."""
    from dataclasses import replace

    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection

    from skulk.shared.models.model_cards import ModelCard, ModelId
    from skulk.store import sovereign_library as library
    from skulk.store.library_source import LibraryTransferError

    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=True,
        owner_bundle=True,
        mlx_layout="unindexed",
        git_files=("config.json",),
    )
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    model = library.inspect_copy(
        library.LibraryCopy(
            capture.store,
            capture.trust,
            selection("1" * 64, capture.manifest_id, archive),
        ),
        verify_files=True,
    )
    assert model.owner_copy is None and model.card.artifact_bundle
    current = model.card.model_copy(
        update={"is_custom": False, "registry_card_id": model.placement_id}
    )

    def signed(_: ModelId) -> ModelCard:
        return current

    monkeypatch.setattr(library, "get_current_registry_card", signed)
    lookup = library.local_store_lookup(ModelStore(tmp_path / "store"))
    assert library.eligible(lookup, model) and library.approved(model)

    root = tmp_path / "staging"
    root.mkdir()
    folder = await _stage_offer(replace(model, card=current), root)
    assert (folder / "config.json").read_text() == '{"model_type":"llama"}'
    assert not (folder / ".sovereign-capture-notice.txt").exists()

    # The capture's own SHA-256 cannot vouch for bytes the signed card disowns.
    bundle = model.card.artifact_bundle
    disowned = current.model_copy(
        update={
            "artifact_bundle": bundle.model_copy(
                update={
                    "files": tuple(
                        item.model_copy(update={"object_id": "git-sha1:" + "0" * 40})
                        if item.path == "config.json"
                        else item
                        for item in bundle.files
                    )
                }
            )
        }
    )
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(LibraryTransferError):
        await _stage_offer(replace(model, card=disowned), other)
    assert not any(other.glob("example--*"))


@pytest.mark.parametrize("sidecar", ["missing", "served_draft"])
def test_sovereign_registry_copy_needs_every_file_its_card_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: str
) -> None:
    """A draft that is absent or lives in another repository is never fetched."""
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection

    from skulk.store import sovereign_library as library

    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=True,
        owner_bundle=True,
        gguf_vision=True,
        sidecar=sidecar,
    )
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    with pytest.raises(
        PreservationError, match="selection_changed|explicit_admission_required"
    ):
        library.inspect_copy(
            library.LibraryCopy(
                capture.store,
                capture.trust,
                selection("1" * 64, capture.manifest_id, archive),
            ),
            verify_files=False,
        )


@pytest.mark.parametrize("name", ["model.safetensors", "extra.npz", "extra.bin"])
def test_sovereign_registry_copy_refuses_weights_without_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A Git object ID is not enough to identify a weight file."""
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection

    from skulk.store import sovereign_library as library

    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=True,
        owner_bundle=True,
        mlx_layout="unindexed",
        git_files=(name,),
    )
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    with pytest.raises(PreservationError, match="explicit_admission_required"):
        library.inspect_copy(
            library.LibraryCopy(
                capture.store,
                capture.trust,
                selection("1" * 64, capture.manifest_id, archive),
            ),
            verify_files=False,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gguf_vision", "code_file"),
    [(False, ""), (True, ""), (False, "sha256"), (False, "git")],
)
async def test_sovereign_registry_copy_starts_with_the_code_its_card_signs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gguf_vision: bool,
    code_file: str,
) -> None:
    """A signed model marked as bringing code starts, as its download already does."""
    from dataclasses import replace

    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection

    from skulk.shared.models.model_cards import ModelCard, ModelId
    from skulk.store import sovereign_library as library

    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=True,
        owner_bundle=True,
        gguf_vision=gguf_vision,
        mlx_layout="unindexed" if code_file else "none",
        git_files=("modeling.py",) if code_file == "git" else (),
        extra_files=("modeling.py",) if code_file else (),
        code=True,
    )
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    model = library.inspect_copy(
        library.LibraryCopy(
            capture.store,
            capture.trust,
            selection("1" * 64, capture.manifest_id, archive),
        ),
        verify_files=True,
    )
    assert model.owner_copy is None and model.card.trust_remote_code
    current = model.card.model_copy(
        update={"is_custom": False, "registry_card_id": model.placement_id}
    )
    signed: list[ModelCard | None] = [current]

    def catalog(_: ModelId) -> ModelCard | None:
        return signed[0]

    monkeypatch.setattr(library, "get_current_registry_card", catalog)
    lookup = library.local_store_lookup(ModelStore(tmp_path / "store"))
    assert library.eligible(lookup, model) and library.approved(model)
    root = tmp_path / "staging"
    root.mkdir()
    folder = await _stage_offer(replace(model, card=current), root)
    assert (folder / "modeling.py").exists() == bool(code_file)

    # Nothing but the signed card vouches for that code: not a withdrawn one, and
    # not an owner's own card for the same files.
    for other in (None, model.card):
        signed[0] = other
        assert not library.eligible(lookup, model)
    assert library.placement_identity(model.card) is None


def test_sovereign_registry_copy_still_refuses_a_forged_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accepting an old proof never means accepting one that does not verify."""
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection

    from skulk.store import sovereign_library as library

    capture = _capture(
        tmp_path,
        monkeypatch,
        registry=True,
        owner_bundle=True,
        gguf_vision=True,
        expired=True,
        invalid_proof=True,
    )
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    with pytest.raises(PreservationError):
        library.inspect_copy(
            library.LibraryCopy(
                capture.store,
                capture.trust,
                selection("1" * 64, capture.manifest_id, archive),
            ),
            verify_files=False,
        )


async def _stage_offer(
    model: "LibraryModel",
    root: Path,
    alias: str | None = None,
    *,
    authorized: Callable[[], bool] = lambda: True,
    preflight: list[int] | None = None,
) -> Path:
    """Stage one artifact of a Library copy that is on this machine."""
    from skulk.api.library_transfer import LocalLibraryTransfer
    from skulk.api.sovereign import LibraryExport
    from skulk.store.library_source import stage_library_artifact
    from skulk.store.sovereign_library import library_offers

    name = alias or str(model.card.model_id)

    async def capacity(additional: int) -> None:
        if preflight is not None:
            preflight.append(additional)

    async def progress(_done: int, _total: int) -> None:
        return None

    return await stage_library_artifact(
        LocalLibraryTransfer(
            LibraryExport(library_offers(model)[name], model.source, authorized)
        ),
        model.card,
        staging_root=root,
        destination=root / name.replace("/", "--"),
        capacity_preflight=capacity,
        on_progress=progress,
    )


@pytest.mark.asyncio
async def test_sovereign_stage_isolated_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staging never changes or shares a mutable file with the archive."""
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import patch

    from foxlight_model_preservation import safefs
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.skulk_link import selection
    from foxlight_model_preservation.storage import object_path

    from skulk.shared.models.model_cards import ModelCard, ModelId
    from skulk.store import sovereign_library as library
    from skulk.store.installed_cards import (
        InstalledFileManifestEntry,
        build_file_manifest,
        discover_installed_cards,
    )
    from skulk.store.library_source import LibraryTransferError
    from skulk.store.staging_eviction import MINIMUM_STAGING_FREE_DISK_BYTES

    capture = _capture(tmp_path, monkeypatch, registry=True)
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    copy = library.LibraryCopy(
        capture.store, capture.trust, selection("1" * 64, capture.manifest_id, archive)
    )
    model = library.inspect_copy(copy, verify_files=True)
    # The copy supplies bytes only. A start runs the card the catalog signs now.
    signed = model.card.model_copy(
        update={"is_custom": False, "registry_card_id": model.placement_id}
    )
    model = replace(model, card=signed)

    def current(_: ModelId) -> ModelCard:
        return signed

    monkeypatch.setattr(library, "get_current_registry_card", current)
    store = ModelStore(tmp_path / "store")
    assert library.eligible(library.local_store_lookup(store), model)
    root = tmp_path / "staging"
    root.mkdir()
    destination = root / "example--recovered"
    with pytest.raises(LibraryTransferError):
        await _stage_offer(model, root, authorized=lambda: False)
    assert not destination.exists()
    room: list[int] = []
    with (
        patch.object(safefs, "clone_file_at", return_value=False),
        patch.object(
            shutil,
            "disk_usage",
            return_value=SimpleNamespace(free=MINIMUM_STAGING_FREE_DISK_BYTES),
        ),
        pytest.raises(LibraryTransferError, match="insufficient_space"),
    ):
        await _stage_offer(model, root, preflight=room)
    # Cloning needs no room, so eviction is asked for only once a copy is certain.
    assert room == [0, sum(f.size for m in archive.members for f in m.files)]
    assert not destination.exists()
    # Permission that ends while the finished copy is hashed still counts.
    allowed = [True]

    def withdrawn_while_hashing(
        folder: Path, canceled: Callable[[], bool]
    ) -> tuple[InstalledFileManifestEntry, ...]:
        allowed[0] = False
        return build_file_manifest(folder, canceled)

    with (
        patch(
            "skulk.store.library_source.build_file_manifest", withdrawn_while_hashing
        ),
        pytest.raises(LibraryTransferError, match="permission"),
    ):
        await _stage_offer(model, root, authorized=lambda: allowed[0])
    assert not [item for item in root.rglob("*") if item.is_file()]
    # Exercise actual byte-copy fallback even on clone-capable filesystems, with
    # weights longer than one block, as every real model is.
    with (
        patch.object(safefs, "clone_file_at", return_value=False),
        patch.object(library, "_COPY_BLOCK_BYTES", 4),
    ):
        assert await _stage_offer(model, root) == destination
    assert (destination / "model.gguf").read_bytes() == b"synthetic-weights"
    assert not store.list_models()
    assert any(
        card.installed_identity == model.placement_id
        for card in discover_installed_cards([root])
    )
    (destination / "model.gguf").write_bytes(b"changed")
    assert verify_archive(capture.store, capture.manifest_id, capture.trust) == archive
    await _stage_offer(model, root)
    assert (destination / "model.gguf").read_bytes() == b"synthetic-weights"
    weights = next(
        f for m in archive.members for f in m.files if f.path == "model.gguf"
    )
    stored = capture.store / object_path(weights.sha256)
    stored.chmod(0o600)
    stored.write_bytes(b"x" * weights.size)
    with pytest.raises(LibraryTransferError):
        await _stage_offer(model, root)
    # A copy that fails its hashes never replaces the one already staged.
    assert (destination / "model.gguf").read_bytes() == b"synthetic-weights"


@pytest.mark.parametrize("size", [0, 3, 4, 8, 9])
def test_a_block_copy_is_exact_and_stops_when_permission_ends(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    from skulk.store import sovereign_library as library

    monkeypatch.setattr(library, "_COPY_BLOCK_BYTES", 4)
    content = b"abcdefghi"[:size]
    copied = io.BytesIO()
    library.copy_while_authorized(io.BytesIO(content), copied, size, lambda: True)
    assert copied.getvalue() == content
    for wrong in (content + b"x", content[:-1]):
        if len(wrong) != size:
            with pytest.raises(ValueError, match="declared length"):
                library.copy_while_authorized(
                    io.BytesIO(wrong), io.BytesIO(), size, lambda: True
                )
    answers = iter([True, False])
    if size > 4:
        with pytest.raises(ValueError, match="selection_changed"):
            library.copy_while_authorized(
                io.BytesIO(content), io.BytesIO(), size, lambda: next(answers)
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sidecar", ["", "mtp_sidecar", "assistant", "served_draft", "local", "missing"]
)
async def test_owner_copy_requires_exact_approval_and_live_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: str
) -> None:
    """A valid local signature and a grant are insufficient without approval."""
    from foxlight_model_preservation.archives import verify_archive
    from foxlight_model_preservation.local_host.owner import Copy, Journal
    from foxlight_model_preservation.local_host.skulk_link import selection
    from foxlight_model_preservation.signing import encode_record

    from skulk.store.sovereign_library import (
        LibraryCopy,
        StoreLookup,
        eligible,
        inspect_copy,
        local_store_lookup,
        store_registry_lookup,
    )
    from skulk.store.sovereign_session import Connection, LibrarySession, Progress
    from skulk.utils.runtime_files import private_directory, write_private

    capture = _capture(tmp_path, monkeypatch, owner_bundle=True, sidecar=sidecar)
    home = tmp_path / "home"
    private_directory(home)
    archive = verify_archive(capture.store, capture.manifest_id, capture.trust)
    identity = selection("1" * 64, capture.manifest_id, archive)
    copy = LibraryCopy(capture.store, capture.trust, identity, home)
    receipt = Copy(
        copy_id=identity.copy_id,
        manifest_id=identity.manifest_id,
        name="Test",
        size_bytes=17,
        member_count=len(archive.members),
        trust=capture.trust,
    )
    write_private(home / "journal.json", encode_record(Journal(copies=(receipt,))))
    with pytest.raises(PreservationError):
        inspect_copy(copy, verify_files=False)
    write_private(home / "capture-trust.json", encode_record(capture.trust))
    if sidecar == "missing":
        with pytest.raises(PreservationError, match="selection_changed"):
            inspect_copy(copy, verify_files=False)
        return
    model = inspect_copy(copy, verify_files=False)
    assert model.owner_copy and model.placement_id.startswith("owner:")
    store = ModelStore(tmp_path / "store")
    sent: list[str] = []

    async def place(item: LibraryModel, op: str) -> Progress:
        assert model == item
        sent.append(op)
        return Progress(state="starting")

    async def observe(_: str) -> Progress:
        return Progress(state="starting")

    connection = Connection(installation="2" * 64, cluster_id="3" * 64, label="Test")
    session = LibrarySession(
        connection,
        grant=lambda: connection,
        locate=lambda _: copy,
        place=place,
        observe=observe,
        eligible=lambda _: True,
    )
    request = dict(version="sovereign.skulk.v1", operation_id="4" * 64)
    review = cast(
        dict[str, JsonValue],
        json.loads(
            await session.exchange(
                json.dumps(
                    dict(
                        request,
                        action="inspect",
                        cluster_id=connection.cluster_id,
                        selection=identity.model_dump(),
                    )
                ).encode()
            )
        ),
    )
    assert review["state"] == "approval_required"

    async def follow(action: str) -> str:
        body = json.dumps(
            dict(request, action=action, target=review["target"])
        ).encode()
        return str(
            cast(dict[str, JsonValue], json.loads(await session.exchange(body)))[
                "state"
            ]
        )

    assert await follow("place") == "unavailable"
    assert not sent
    assert await follow("approve") == "starting"
    assert await follow("approve") == "starting"
    assert sent == [request["operation_id"]]
    root = tmp_path / "staging"
    root.mkdir()
    folder = await _stage_offer(model, root)
    record = read_installed_card(folder)
    assert record and record.verification == "custom"
    assert record.model_card.registry_card_id is None
    assert sorted(f.path for f in record.files) == (
        ["draft.gguf", "model.gguf"] if sidecar == "local" else ["model.gguf"]
    )
    # Model Store was only read, on this node or through another one's registry.
    assert not store.list_models()
    assert eligible(local_store_lookup(store), model)
    alias = str(model.card.model_id)

    def published(name: str, card: object | None) -> StoreLookup:
        return store_registry_lookup([{"model_id": name, "installed_card": card}])

    same = record.model_dump(mode="json")
    assert eligible(published(alias, same), model)
    # A different or unidentified model under this alias blocks a start.
    assert not eligible(published(alias, None), model)
    assert not eligible(published(alias, {"not": "a record"}), model)
    assert not eligible(
        published(alias, {**same, "verification": "local_legacy"}), model
    )
    if model.closure:
        helper = await _stage_offer(model, root, "example/helper")
        helper_record = read_installed_card(helper)
        assert helper_record and helper_record.artifact_role == sidecar
        assert helper_record.owner_model_id == alias
        stored = helper_record.model_dump(mode="json")
        assert eligible(published("example/helper", stored), model)
        assert not eligible(
            published("example/helper", {**stored, "artifact_revision": "c" * 40}),
            model,
        )
    write_private(home / "journal.json", encode_record(Journal()))
    with pytest.raises(PreservationError):
        inspect_copy(copy, verify_files=False)
