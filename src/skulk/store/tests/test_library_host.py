"""Create a Library on the chosen drive, with or without a Model Store here."""

import asyncio
import os
import sqlite3
from pathlib import Path

import pytest

from skulk.shared.types.library_host import LibraryRecord, NodeLibrary
from skulk.store import preservation_folders
from skulk.store.library_choice import LibraryChoice, LibraryResolution
from skulk.store.library_drives import DriveList, LibraryDrive, LocatedDrive
from skulk.store.library_host import LibraryHost, library_was_used
from skulk.store.model_store import ModelStore
from skulk.store.preservation_contracts import FolderConfirmation, FolderReviewRequest
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError

EMPTY = LibraryResolution(state="unconfigured")
DRIVE = "d" * 32


class OneDrive(DriveList):
    """A drive list with one external drive at a test folder."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.root = root

    async def read(self) -> tuple[LocatedDrive, ...]:
        drive = LibraryDrive(
            drive_id=DRIVE,
            name="My SSD",
            kind="external",
            free_bytes=10**12,
            total_bytes=10**12,
            can_hold=True,
        )
        return (LocatedDrive(drive, self.root / "Sovereign Library"),)


def service(
    tmp_path: Path, *, store: ModelStore | None = None, can_hold: bool = True
) -> LibraryHost:
    drive = tmp_path / "drive"
    drive.mkdir(exist_ok=True)
    return LibraryHost(
        tmp_path / "data" / "preservation",
        LibraryChoice(tmp_path / "data" / "library-host.json", "me"),
        lambda: store,
        drives=OneDrive(drive),
        can_hold=can_hold,
    )


@pytest.mark.asyncio
async def test_review_writes_nothing_and_create_uses_the_chosen_drive(
    tmp_path: Path,
) -> None:
    host = service(tmp_path)
    review = await host.review("My Mac", drive_id=DRIVE)
    assert (review.computer, review.drive, review.folder, review.creates_folder) == (
        "My Mac",
        "My SSD",
        "Sovereign Library",
        True,
    )
    assert (
        not host.root.exists() and not (tmp_path / "drive/Sovereign Library").exists()
    )
    record = await host.create(review.review_id, "My Mac", EMPTY)
    assert record.revision == 1 and record.install_id == "me"
    folder = tmp_path / "drive" / "Sovereign Library"
    assert folder.is_dir() and folder.stat().st_mode & 0o077 == 0
    owner = await host.owner()
    page = await owner.page()
    chosen = next(
        item for item in page.locations if item.location_id == page.default_location_id
    )
    assert chosen.label == "My SSD" and chosen.reachable
    assert page.models == ()
    with pytest.raises(PreservationHostError, match="storage_review_expired"):
        await host.create(review.review_id, "My Mac", host.choice.resolve({}))
    await host.stop()
    with pytest.raises(PreservationHostError, match="preservation_host_stopped"):
        await host.owner()


@pytest.mark.asyncio
async def test_choosing_the_same_drive_again_keeps_the_library(tmp_path: Path) -> None:
    host = service(tmp_path)
    first = await host.create(
        (await host.review("My Mac", drive_id=DRIVE)).review_id, "My Mac", EMPTY
    )
    held = host.choice.resolve({})
    review = await host.review("My Mac", drive_id=DRIVE)
    assert not review.creates_folder
    assert await host.create(review.review_id, "My Mac", held) == first
    await host.stop()


@pytest.mark.asyncio
async def test_a_folder_that_changed_after_review_is_refused(tmp_path: Path) -> None:
    host = service(tmp_path)
    review = await host.review("My Mac", drive_id=DRIVE)
    (tmp_path / "drive" / "Sovereign Library").mkdir(mode=0o700)
    with pytest.raises(PreservationHostError, match="storage_review_changed"):
        await host.create(review.review_id, "My Mac", EMPTY)
    assert host.choice.memory.owned is None
    await host.stop()


@pytest.mark.asyncio
async def test_a_picked_folder_gets_its_own_library_folder(tmp_path: Path) -> None:
    host = service(tmp_path)
    picked = tmp_path / "Pictures"
    picked.mkdir()
    (picked / "photo.jpg").touch()
    review = await host.review("My Mac", path=str(picked))
    assert (review.drive, review.folder) == ("Pictures", "Sovereign Library")
    await host.create(review.review_id, "My Mac", EMPTY)
    assert (picked / "Sovereign Library").is_dir()
    await host.stop()


@pytest.mark.asyncio
async def test_picking_a_folder_already_in_use_does_not_nest_another(
    tmp_path: Path,
) -> None:
    host = service(tmp_path)
    picked = tmp_path / "Models"
    picked.mkdir()
    review = await host.review("My Mac", path=str(picked))
    await host.create(review.review_id, "My Mac", EMPTY)
    # An earlier version enrolled whatever name the operator had typed.
    older = tmp_path / "Old Library"
    owner = await host.owner()
    folder = await owner.review_folder(
        FolderReviewRequest(path=str(older), label="Old drive")
    )
    _ = await owner.setup_folder(
        FolderConfirmation(review_id=folder.review_id, confirmed=True)
    )
    again = await host.review("My Mac", path=str(older))
    assert again.folder == "Old Library" and not again.creates_folder
    await host.create(again.review_id, "My Mac", host.choice.resolve({}))
    assert not (older / "Sovereign Library").exists()
    assert len((await owner.page()).locations) == 2
    await host.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(("revision", "state"), [(1, "conflict"), (2, "ready")])
async def test_work_stops_when_this_computer_loses_control_of_the_library(
    tmp_path: Path, revision: int, state: str
) -> None:
    host = service(tmp_path)
    review = await host.review("My Mac", drive_id=DRIVE)
    mine = await host.create(review.review_id, "My Mac", EMPTY)
    owner = await host.owner()
    assert (await host.follow({})).state == "ready"
    assert await host.owner() is owner
    other = LibraryRecord(
        library_id="e" * 32, install_id="other", name="Other", revision=revision
    )
    reading = NodeLibrary(owned=other, known=other, can_hold=True)
    assert (await host.follow({"other": reading})).state == state
    # Closing drained its jobs and released the journal for a later owner.
    reopened = await host.owner()
    assert reopened is not owner
    assert host.choice.memory.owned == mine
    await host.stop()


@pytest.mark.asyncio
async def test_choosing_this_computer_again_is_not_undone_by_older_news(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = service(tmp_path)
    review = await host.review("My Mac", drive_id=DRIVE)
    _ = await host.create(review.review_id, "My Mac", EMPTY)
    other = LibraryRecord(
        library_id="e" * 32, install_id="other", name="Other", revision=2
    )
    adverts = {"other": NodeLibrary(owned=other, known=other, can_hold=True)}
    opened: list[PreservationHost] = []

    async def chosen_again() -> None:
        # The operator moves the Library back while this news is being handled.
        again = await host.review("My Mac", drive_id=DRIVE)
        moved = await host.create(
            again.review_id, "My Mac", host.choice.resolve(adverts)
        )
        assert moved.revision == 3
        opened.append(await host.owner())

    monkeypatch.setattr(host.browse, "discard", chosen_again)
    followed = await host.follow(adverts)
    assert followed.held_by("me") and followed.revision == 3
    assert await host.owner() is opened[0]
    await host.stop()


@pytest.mark.asyncio
async def test_a_choice_made_while_another_waited_is_refused(tmp_path: Path) -> None:
    host = service(tmp_path)
    first = await host.review("My Mac", drive_id=DRIVE)
    picked = tmp_path / "Second"
    picked.mkdir()
    second = await host.review("My Mac", path=str(picked))
    done = await asyncio.gather(
        host.create(first.review_id, "My Mac", EMPTY),
        host.create(second.review_id, "My Mac", EMPTY),
        return_exceptions=True,
    )
    assert isinstance(done[0], LibraryRecord)
    assert isinstance(done[1], PreservationHostError)
    assert done[1].code == "library_host_changed"
    assert not (picked / "Sovereign Library").exists()
    await host.stop()


@pytest.mark.asyncio
async def test_windows_can_use_a_library_but_not_hold_one(tmp_path: Path) -> None:
    host = service(tmp_path, can_hold=False)
    assert await host.drives() == () and not host.advert().can_hold
    with pytest.raises(PreservationHostError, match="library_host_unsupported"):
        await host.review("PC", drive_id=DRIVE)


def used(root: Path) -> None:
    root.mkdir(parents=True)
    with sqlite3.connect(root / "journal.sqlite3") as journal:
        journal.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT)")
        journal.execute("CREATE TABLE copies (id TEXT)")
        journal.execute("INSERT INTO settings VALUES ('location:device', '{}')")


def test_an_update_keeps_the_library_on_the_store_computer(tmp_path: Path) -> None:
    store = ModelStore(tmp_path / "models")
    host = service(tmp_path, store=store)
    assert host.adopt_existing("Spark") is None
    used(host.root)
    record = host.adopt_existing("Spark")
    assert record is not None and record.revision == 1
    assert host.adopt_existing("Spark") is None


def test_leftovers_on_another_computer_are_not_adopted(tmp_path: Path) -> None:
    host = service(tmp_path)
    used(host.root)
    assert library_was_used(host.root)
    assert host.adopt_existing("Kite") is None


@pytest.mark.asyncio
async def test_a_refused_drive_is_left_without_an_empty_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = service(tmp_path)
    review = await host.review("My Mac", drive_id=DRIVE)
    assert review.creates_folder

    def refuse(descriptor: int) -> os.stat_result:
        raise PreservationHostError("storage_private_folder_required")

    monkeypatch.setattr(preservation_folders, "private_folder", refuse)
    with pytest.raises(PreservationHostError, match="storage_private_folder"):
        _ = await host.create(review.review_id, "My Mac", EMPTY)
    assert list((tmp_path / "drive").iterdir()) == []
    assert host.choice.memory.owned is None
    await host.stop()
