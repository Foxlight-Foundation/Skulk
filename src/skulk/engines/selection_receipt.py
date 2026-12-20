"""Local byte verification and private protocol 2 adapter input.

The caller supplies a selection independently authorized by the host. The
receipt is for a single adapter process. It is never a source of host trust.
"""

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Final

from skulk.engines.artifact_facts import ArtifactSelection
from skulk.engines.protocol import ModelIdentity
from skulk.provisioning.engine_packages import EngineLane
from skulk.store.staging_eviction import LAST_USED_MARKER_FILENAME
from skulk.utils.runtime_files import write_private

RECEIPT_NAME: Final = "selection-v1.json"
MAX_RECEIPT_BYTES: Final = 4 * 1024 * 1024


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _inventory(root: Path) -> dict[str, tuple[int, ...]]:
    if (
        not root.is_absolute()
        or root.is_symlink()
        or root.is_junction()
        or not root.is_dir()
    ):
        raise ValueError("selection_root_invalid")
    files: dict[str, tuple[int, ...]] = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            info = path.lstat()
            if path.is_junction() or stat.S_ISLNK(info.st_mode):
                raise ValueError("selection_link")
            if directory == root and path.name == LAST_USED_MARKER_FILENAME:
                # The staging cache touches this file even while a runner loads.
                # Only its standalone regular file is outside both inventories.
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("selection_file_invalid")
                if info.st_nlink != 1:
                    raise ValueError("selection_link")
                continue
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                files[path.relative_to(root).as_posix()] = _stamp(info)
            else:
                raise ValueError("selection_file_invalid")
    return files


def verify_selection_bytes(model: ModelIdentity, selection: ArtifactSelection) -> None:
    """Check complete loader inventory including companions and Git blob IDs."""
    if model.source_revision != selection.revision:
        raise ValueError("selection_revision_changed")
    root = Path(model.directory)
    initial = _inventory(root)
    prefix = selection.root + "/" if selection.root else ""
    expected = {item.path.removeprefix(prefix): item for item in selection.files}
    marker = ".skulk-source-revision"
    # Unlike the recency marker, these host sidecars must remain stable.
    sidecar = ".skulk/installed-card.json"
    if (
        marker in expected
        or LAST_USED_MARKER_FILENAME in expected
        or any(name.split("/")[0] == ".skulk" for name in expected)
    ):
        raise ValueError("selection_reserved_path")
    extras = initial.keys() - expected.keys() - {sidecar}
    if extras == {marker} and initial[marker][2] <= 64:
        if (root / marker).read_text(encoding="ascii").strip() != selection.revision:
            raise ValueError("selection_revision_changed")
        extras.clear()
    if extras or expected.keys() - initial.keys():
        raise ValueError("selection_inventory_changed")
    for relative, entry in expected.items():
        path = root / relative
        if initial[relative][2] != entry.size_bytes:
            raise ValueError("selection_size_changed")
        kind, _, digest = entry.object_id.partition(":")
        if kind == "git-sha1":
            hasher = hashlib.sha1(
                f"blob {entry.size_bytes}\0".encode("ascii"), usedforsecurity=False
            )
        else:
            hasher = hashlib.sha256()
        with path.open("rb") as stream:
            if _stamp(os.fstat(stream.fileno())) != initial[relative]:
                raise ValueError("selection_file_changed")
            while block := stream.read(1024 * 1024):
                hasher.update(block)
            if (
                hasher.hexdigest() != digest
                or _stamp(os.fstat(stream.fileno())) != initial[relative]
            ):
                raise ValueError("selection_file_changed")
    if _inventory(root) != initial:
        raise ValueError("selection_inventory_changed")


def write_selection_receipt(
    state_directory: Path,
    *,
    model: ModelIdentity,
    lane: EngineLane,
    build_digest: str,
    selection: ArtifactSelection,
) -> Path:
    """Atomically publish one verified private receipt before launching the adapter."""
    if not re.fullmatch("[0-9a-f]{64}", build_digest) or lane not in (
        "cuda",
        "metal",
        "rocm",
        "cpu",
        "vulkan",
    ):
        raise ValueError("invalid_build_identity")
    if state_directory.resolve().is_relative_to(Path(model.directory).resolve()):
        raise ValueError("receipt_inside_model")
    receipt = {
        "schema_version": 1,
        "model": model.model_dump(mode="json"),
        "lane": lane,
        "build_digest": build_digest,
        "selection": selection.model_dump(mode="json"),
        "selection_sha256": selection.selection_sha256(),
    }
    encoded = json.dumps(
        receipt,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded) > MAX_RECEIPT_BYTES:
        raise ValueError("receipt_too_large")
    verify_selection_bytes(model, selection)
    path = state_directory / RECEIPT_NAME
    write_private(path, encoded)
    return path
