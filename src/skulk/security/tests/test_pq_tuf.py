"""Tests for undoing a refused refresh's TUF metadata writes."""

import shutil
from pathlib import Path

import pytest

from skulk.security.pq_tuf import rollback_metadata_on_failure


def _metadata(tmp_path: Path) -> Path:
    metadata = tmp_path / "metadata"
    (metadata / "root_history").mkdir(parents=True)
    (metadata / "root_history" / "1.root.json").write_text("root 1")
    (metadata / "root.json").symlink_to(Path("root_history") / "1.root.json")
    (metadata / "targets.json").write_text("targets 1")
    return metadata


def test_a_failure_puts_the_metadata_back(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path)
    with pytest.raises(RuntimeError), rollback_metadata_on_failure(metadata):
        (metadata / "root_history" / "2.root.json").write_text("forged root 2")
        (metadata / "root.json").unlink()
        (metadata / "root.json").symlink_to(Path("root_history") / "2.root.json")
        (metadata / "targets.json").write_text("forged targets")
        raise RuntimeError("post-quantum check refused")
    assert (metadata / "targets.json").read_text() == "targets 1"
    assert (metadata / "root.json").read_text() == "root 1"
    assert not (metadata / "root_history" / "2.root.json").exists()
    assert not (tmp_path / ".metadata.before-refresh").exists()


def test_a_success_keeps_the_new_metadata(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path)
    with rollback_metadata_on_failure(metadata):
        (metadata / "targets.json").write_text("targets 2")
    assert (metadata / "targets.json").read_text() == "targets 2"
    assert not (tmp_path / ".metadata.before-refresh").exists()


def test_a_copy_left_by_an_unfinished_refresh_is_put_back_first(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path)
    backup = tmp_path / ".metadata.before-refresh"
    backup.mkdir()
    (backup / "targets.json").write_text("targets before the crash")
    with rollback_metadata_on_failure(metadata):
        assert (metadata / "targets.json").read_text() == "targets before the crash"
    assert not backup.exists()


def test_a_first_refresh_with_no_metadata_yet(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata"
    with pytest.raises(RuntimeError), rollback_metadata_on_failure(metadata):
        metadata.mkdir()
        (metadata / "targets.json").write_text("forged")
        raise RuntimeError("refused")
    # Nothing existed before, so what the refused refresh wrote is removed and
    # the next refresh starts from the embedded root again.
    assert not metadata.exists()


def test_a_partial_copy_never_replaces_intact_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = _metadata(tmp_path)

    def failing_copy(*_: object, **__: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copytree", failing_copy)
    with pytest.raises(OSError), rollback_metadata_on_failure(metadata):
        pass
    monkeypatch.undo()
    # The failed copy never took the recovery name, so the next refresh keeps
    # the intact metadata and clears the staging leftover.
    with rollback_metadata_on_failure(metadata):
        assert (metadata / "targets.json").read_text() == "targets 1"
    assert [entry.name for entry in tmp_path.iterdir()] == ["metadata"]


def test_an_interrupted_cleanup_never_restores_over_accepted_metadata(
    tmp_path: Path,
) -> None:
    metadata = _metadata(tmp_path)
    # A deletion that stopped partway leaves its tree under a discard name,
    # never under the recovery name.
    leftover = tmp_path / ".metadata.before-refresh.discard-0"
    leftover.mkdir()
    (leftover / "targets.json").write_text("half deleted")
    with rollback_metadata_on_failure(metadata):
        assert (metadata / "targets.json").read_text() == "targets 1"
    assert not leftover.exists()
