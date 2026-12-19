"""Exercise the actual production writer with synthetic, fully pinned files."""

import hashlib
import json
from pathlib import Path

import pytest

from skulk.engines.artifact_facts import ArtifactSelection
from skulk.engines.protocol import ModelIdentity
from skulk.engines.selection_receipt import (
    verify_selection_bytes,
    write_selection_receipt,
)
from skulk.utils.runtime_files import read_private


def test_private_receipt_complete_inventory(tmp_path: Path) -> None:
    """Bind the private receipt to the complete local selection and reject unexpected files."""
    root = tmp_path / "nested"
    root.mkdir()
    model = ModelIdentity(
        model_id="example/text", source_revision="a" * 40, directory=str(root)
    )
    config = b"{}"
    companion = b"synthetic"
    (root / "config.json").write_bytes(config)
    (root / "mtp.safetensors").write_bytes(companion)
    (root / ".skulk-source-revision").write_text("a" * 40 + "\n")
    sidecar = root / ".skulk" / "installed-card.json"
    sidecar.parent.mkdir()
    sidecar.write_text('{"files":[]}')
    selection = ArtifactSelection.model_validate_json(
        json.dumps(
            {
                "repository": "example/text",
                "revision": "a" * 40,
                "root": "nested",
                "selected_file": None,
                "index_file": None,
                "files": [
                    {
                        "path": "nested/config.json",
                        "size_bytes": 2,
                        "object_id": "git-sha1:"
                        + hashlib.sha1(
                            b"blob 2\0{}", usedforsecurity=False
                        ).hexdigest(),
                    },
                    {
                        "path": "nested/mtp.safetensors",
                        "size_bytes": len(companion),
                        "object_id": "sha256:" + hashlib.sha256(companion).hexdigest(),
                    },
                ],
            }
        )
    )
    receipt = write_selection_receipt(
        tmp_path / "state",
        model=model,
        lane="cuda",
        build_digest="a" * 64,
        selection=selection,
    )
    assert json.loads(read_private(receipt)) == {
        "schema_version": 1,
        "lane": "cuda",
        "model": model.model_dump(),
        "build_digest": "a" * 64,
        "selection": selection.model_dump(mode="json"),
        "selection_sha256": selection.selection_sha256(),
    }
    extra = sidecar.parent / "override.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        verify_selection_bytes(model, selection)
    extra.unlink()
    (root / "mtp.safetensors").write_bytes(b"X" * len(companion))
    with pytest.raises(ValueError, match="file_changed"):
        verify_selection_bytes(model, selection)
    (root / "mtp.safetensors").write_bytes(companion)
    (root / ".skulk-source-revision").write_text("b" * 40)
    with pytest.raises(ValueError, match="revision"):
        verify_selection_bytes(model, selection)
    sidecar.unlink()
    sidecar.symlink_to(root / "config.json")
    with pytest.raises(ValueError, match="link"):
        verify_selection_bytes(model, selection)
