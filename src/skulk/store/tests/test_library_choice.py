"""One computer holds the Library, and every other one remembers which."""

import sys
from pathlib import Path

import pytest

from skulk.shared.types.library_host import LibraryRecord, NodeLibrary
from skulk.store import library_choice
from skulk.store.library_choice import LibraryChoice, LibraryMemory, resolve_library
from skulk.store.preservation_journal import PreservationHostError


def record(library: str, computer: str, revision: int) -> LibraryRecord:
    return LibraryRecord(
        library_id=library * 32,
        install_id=computer,
        name=computer.title(),
        revision=revision,
    )


def holder(item: LibraryRecord) -> NodeLibrary:
    return NodeLibrary(owned=item, known=item, can_hold=True)


FIRST = record("a", "one", 1)
SECOND = record("b", "two", 2)


def test_nothing_chosen_is_not_the_same_as_offline() -> None:
    assert resolve_library({}, LibraryMemory(), "me").state == "unconfigured"
    offline = resolve_library({}, LibraryMemory(known=FIRST), "me")
    assert (offline.state, offline.record, offline.revision) == (
        "unreachable",
        FIRST,
        1,
    )


def test_a_connected_holder_is_ready_and_another_node_can_pass_on_its_name() -> None:
    ready = resolve_library({"one": holder(FIRST)}, LibraryMemory(), "me")
    assert ready.state == "ready" and ready.held_by("one") and not ready.held_by("me")
    heard = resolve_library({"two": NodeLibrary(known=FIRST)}, LibraryMemory(), "me")
    assert heard.state == "unreachable" and heard.record == FIRST


def test_a_newer_choice_wins_and_the_older_library_is_only_listed() -> None:
    adverts = {"one": holder(FIRST), "two": holder(SECOND)}
    chosen = resolve_library(adverts, LibraryMemory(), "me")
    assert chosen.record == SECOND and chosen.unused == (FIRST,)
    # The older computer returning alone must not take over again.
    returned = resolve_library(
        {"one": holder(FIRST)}, LibraryMemory(known=SECOND), "me"
    )
    assert returned.state == "unreachable" and returned.record == SECOND


def test_joining_two_clusters_is_a_conflict_until_someone_chooses() -> None:
    other = record("c", "three", 1)
    adverts = {"one": holder(FIRST), "three": holder(other)}
    conflict = resolve_library(adverts, LibraryMemory(), "me")
    assert conflict.state == "conflict" and conflict.record is None
    assert conflict.unused == (FIRST, other)
    settled = record("a", "one", 2)
    assert (
        resolve_library(
            {"one": holder(settled), "three": holder(other)}, LibraryMemory(), "me"
        ).record
        == settled
    )


def test_a_claim_for_another_computer_is_ignored() -> None:
    assert (
        resolve_library({"two": NodeLibrary(owned=FIRST)}, LibraryMemory(), "me").state
        == "unconfigured"
    )


def test_the_choice_survives_a_restart_and_a_copied_folder_cannot_claim_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "library-host.json"
    choice = LibraryChoice(path, "me")
    claimed = choice.claim("My Mac", 4)
    assert claimed.revision == 5
    # Windows reports no such bits; its access lists come from the data folder.
    assert sys.platform == "win32" or path.stat().st_mode & 0o077 == 0
    assert LibraryChoice(path, "me").memory == LibraryMemory(
        owned=claimed, known=claimed
    )
    copied = LibraryChoice(path, "someone-else")
    assert copied.memory == LibraryMemory(known=claimed)
    # Choosing this computer again is the same Library, with a newer choice.
    again = choice.claim("My Mac", 9)
    assert again.library_id == claimed.library_id and again.revision == 10


def test_a_choice_counts_only_once_a_power_cut_cannot_undo_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "library-host.json"
    choice = LibraryChoice(path, "one")

    def failing(folder: Path) -> None:
        assert folder == tmp_path and path.exists()
        raise OSError("the drive refused")

    monkeypatch.setattr(library_choice, "sync_directory", failing)
    with pytest.raises(OSError, match="refused"):
        choice.claim("One", 0)
    assert choice.memory == LibraryMemory()

    monkeypatch.undo()
    claimed = choice.claim("One", 0)
    assert LibraryChoice(path, "one").memory.owned == claimed


def test_an_older_reading_of_the_same_library_never_replaces_a_newer_one(
    tmp_path: Path,
) -> None:
    choice = LibraryChoice(tmp_path / "library-host.json", "me")
    newer = FIRST.model_copy(update={"revision": 3})
    _ = choice.remember({"two": NodeLibrary(known=newer)})
    found = choice.remember({"one": holder(FIRST)})
    assert found.state == "ready" and found.record == newer
    assert choice.memory.known == newer
    # A Library replaced at revision 2 still cannot take over.
    replaced = record("c", "three", 2)
    later = choice.remember({"three": holder(replaced)})
    assert later.record == newer


def test_a_claim_on_an_outdated_choice_is_refused(tmp_path: Path) -> None:
    choice = LibraryChoice(tmp_path / "library-host.json", "me")
    first = choice.claim("My Mac", 0)
    with pytest.raises(PreservationHostError, match="library_host_changed"):
        _ = choice.claim("My Mac", 0)
    assert choice.memory.owned == first


def test_a_conflict_is_never_remembered(tmp_path: Path) -> None:
    choice = LibraryChoice(tmp_path / "library-host.json", "me")
    assert choice.remember({"one": holder(FIRST)}).state == "ready"
    other = record("c", "three", 1)
    assert (
        choice.remember({"one": holder(FIRST), "three": holder(other)}).state
        == "conflict"
    )
    assert choice.memory.known == FIRST


@pytest.mark.parametrize("content", [b"", b"{", b'{"schema_version": 9}'])
def test_an_unreadable_record_does_not_stop_the_node(
    tmp_path: Path, content: bytes
) -> None:
    path = tmp_path / "library-host.json"
    path.write_bytes(content)
    assert LibraryChoice(path, "me").memory == LibraryMemory()
