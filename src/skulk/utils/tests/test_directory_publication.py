"""Real filesystem publication refuses every pre-existing destination."""

import ctypes
import errno
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from skulk.utils.directory_publication import publish_directory


@pytest.mark.parametrize("entry", ["absent", "empty", "populated", "file", "symlink"])
def test_publication_never_replaces_existing_entries(tmp_path: Path, entry: str) -> None:
    source = tmp_path / "stage"
    source.mkdir()
    (source / "complete").write_bytes(b"verified bytes")
    destination = tmp_path / "final"
    if entry in {"empty", "populated"}:
        destination.mkdir()
        if entry == "populated":
            (destination / "operator-file").write_bytes(b"retain me")
    elif entry == "file":
        destination.write_bytes(b"retain me")
    elif entry == "symlink":
        destination.symlink_to(source, target_is_directory=True)
    original = destination.lstat() if entry != "absent" else None
    parent = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if entry == "absent":
            inode = source.stat().st_ino
            publish_directory(source.name, parent, destination.name, parent)
            assert destination.stat().st_ino == inode
            assert not source.exists()
            assert (destination / "complete").read_bytes() == b"verified bytes"
        else:
            with pytest.raises(FileExistsError):
                publish_directory(source.name, parent, destination.name, parent)
            assert original and destination.lstat().st_ino == original.st_ino
            assert (source / "complete").read_bytes() == b"verified bytes"
            if entry == "populated":
                assert (destination / "operator-file").read_bytes() == b"retain me"
    finally:
        os.close(parent)


@pytest.mark.parametrize("private", [False, True])
def test_a_share_without_exclusive_rename_needs_a_private_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, private: bool
) -> None:
    import skulk.utils.directory_publication as publication

    if private:
        pytest.importorskip("foxlight_model_preservation")

    def refused(*_values: object) -> int:
        ctypes.set_errno(errno.ENOTSUP)
        return -1

    def rename(_kind: object, _function: object) -> Callable[..., int]:
        return refused

    # A real network share refuses the call itself, not the platform check.
    monkeypatch.setattr(publication, "cast", rename)
    source = tmp_path / "stage"
    source.mkdir()
    (source / "complete").write_bytes(b"verified bytes")
    (tmp_path / "taken").mkdir()
    parent = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if not private:
            with pytest.raises(OSError) as error:
                publish_directory("stage", parent, "final", parent)
            assert error.value.errno == errno.ENOTSUP and source.is_dir()
            return
        with pytest.raises(FileExistsError):
            publish_directory("stage", parent, "taken", parent, private_parent=True)
        publish_directory("stage", parent, "final", parent, private_parent=True)
        assert (tmp_path / "final" / "complete").read_bytes() == b"verified bytes"
        assert not source.exists() and not any((tmp_path / "taken").iterdir())
    finally:
        os.close(parent)


def test_unsupported_publication_retains_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import skulk.utils.directory_publication as publication

    source = tmp_path / "stage"
    source.mkdir()
    monkeypatch.setattr(publication.sys, "platform", "unsupported")
    parent = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError) as refused:
            publish_directory(source.name, parent, "final", parent)
        assert refused.value.errno == errno.ENOTSUP
        assert source.is_dir() and not (tmp_path / "final").exists()
    finally:
        os.close(parent)


def test_replaced_parent_path_cannot_substitute_the_verified_stage(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    stage = work / "stage"
    stage.mkdir()
    (stage / "weights").write_bytes(b"verified original")
    source_parent = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    parent = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        work.rename(tmp_path / "original-work")
        stage.mkdir(parents=True)
        (stage / "weights").write_bytes(b"unverified replacement")
        publish_directory("stage", source_parent, "final", parent)
        assert (tmp_path / "final" / "weights").read_bytes() == b"verified original"
        assert (stage / "weights").read_bytes() == b"unverified replacement"
    finally:
        os.close(parent)
        os.close(source_parent)
