"""The drive list shows what a person would recognize, and never a path."""

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest

from skulk.store import library_drives
from skulk.store.library_drives import DriveList, Mount, select_mounts


def mount(device: str, path: str, kind: str, options: str = "rw") -> Mount:
    return Mount(device, path, kind, frozenset(options.split(",")))


def paths(mounts: tuple[Mount, ...]) -> list[str]:
    return [item.path for item in mounts]


def test_a_mac_shows_its_own_drive_external_drives_and_shares() -> None:
    mounts = (
        mount("/dev/disk3s1s1", "/", "apfs", "ro,local"),
        mount("/dev/disk3s6", "/System/Volumes/VM", "apfs"),
        mount("/dev/disk3s5", "/System/Volumes/Data", "apfs"),
        mount("/dev/disk7s1", "/Volumes/My SSD", "apfs"),
        mount("//me@nas/models", "/Volumes/models", "smbfs"),
        mount("/dev/disk9s1", "/Volumes/Hidden", "apfs", "rw,nobrowse"),
    )
    assert paths(select_mounts(mounts, Path("/Users/me"), "darwin")) == [
        "/",
        "/Volumes/My SSD",
        "/Volumes/models",
    ]


def test_linux_shows_real_drives_once_and_skips_system_mounts() -> None:
    mounts = (
        mount("/dev/nvme0n1p2", "/", "ext4"),
        mount("/dev/nvme0n1p1", "/boot/efi", "vfat"),
        mount("/dev/loop3", "/snap/core/1", "squashfs"),
        mount("tmpfs", "/run", "tmpfs"),
        mount("/dev/nvme0n1p2", "/var/lib/docker/x", "ext4"),
        mount("/dev/sdb1", "/media/me/Backup", "exfat"),
        mount("nas:/models", "/mnt/models", "nfs4"),
    )
    assert paths(select_mounts(mounts, Path("/home/me"), "linux")) == [
        "/",
        "/media/me/Backup",
        "/mnt/models",
    ]


def test_a_separate_home_drive_stands_in_for_the_system_drive() -> None:
    mounts = (
        mount("/dev/sda1", "/", "ext4"),
        mount("/dev/sdb1", "/home", "ext4"),
    )
    assert paths(select_mounts(mounts, Path("/home/me"), "linux")) == ["/home"]


def drives(monkeypatch: pytest.MonkeyPatch, *mounts: Mount) -> None:
    monkeypatch.setattr(library_drives, "_mounts", lambda: mounts)
    monkeypatch.setattr(library_drives.sys, "platform", "linux")


@pytest.mark.asyncio
async def test_reasons_are_given_and_paths_are_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, backup, stick = (tmp_path / name for name in ("home", "backup", "stick"))
    for folder in (home, backup, stick):
        folder.mkdir()
    drives(
        monkeypatch,
        mount("/dev/a", str(home), "ext4"),
        mount("/dev/b", str(backup), "ext4", "ro"),
        mount("/dev/c", str(stick), "vfat"),
    )
    found = await DriveList(home).read()
    assert [(item.drive.can_hold, item.drive.reason) for item in found] == [
        (True, None),
        (False, "read_only"),
        (False, "unsupported_format"),
    ]
    assert found[0].folder == home / "Sovereign Library"
    assert not any(str(tmp_path) in item.drive.model_dump_json() for item in found)
    assert not found[0].folder.exists()


@pytest.mark.asyncio
async def test_a_stalled_network_drive_does_not_hide_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drives(
        monkeypatch,
        mount("/dev/a", str(tmp_path), "ext4"),
        mount("nas:/x", "/mnt/stalled", "nfs4"),
    )
    locate = library_drives._locate  # pyright: ignore[reportPrivateUsage]
    calls: list[str] = []

    def slow(item: Mount, home: Path, own: bool) -> object:
        calls.append(item.path)
        if item.path == "/mnt/stalled":
            time.sleep(0.5)
            return None
        return locate(item, home, own)

    monkeypatch.setattr(library_drives, "_locate", slow)
    monkeypatch.setattr(library_drives, "PROBE_SECONDS", 0.1)
    listing = DriveList(tmp_path)
    assert len(await listing.read()) == 1
    assert len(await listing.read()) == 1
    # The stuck check is still the first one, not a new thread per refresh.
    assert calls.count("/mnt/stalled") == 1
    await asyncio.sleep(0.5)


@pytest.mark.asyncio
async def test_a_drive_never_stands_in_for_an_unlisted_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, share = tmp_path / "home", tmp_path / "share"
    home.mkdir()
    share.mkdir()
    # The home folder is on a container layer, which is not offered.
    drives(
        monkeypatch,
        mount("overlay", "/", "overlay"),
        mount("nas:/models", str(share), "nfs4"),
    )
    (only,) = await DriveList(home).read()
    assert only.drive.kind == "network"
    assert only.folder == share / "Sovereign Library"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "options", "mode", "reason"),
    [
        ("exfat", "rw", 0o755, "not_private"),
        ("fuseblk", "rw", 0o777, "not_private"),
        ("cifs", "rw,nounix,dir_mode=0755", 0o755, "not_private"),
        ("exfat", "rw,dmask=0077", 0o700, None),
        ("cifs", "rw,nounix,dir_mode=0700", 0o700, None),
        ("cifs", "rw,posix", 0o755, None),
        ("ext4", "rw", 0o755, None),
        ("nfs4", "rw", 0o755, None),
    ],
)
async def test_a_drive_that_cannot_keep_a_folder_private_is_not_offered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    options: str,
    mode: int,
    reason: str | None,
) -> None:
    home, other = tmp_path / "home", tmp_path / "other"
    home.mkdir()
    other.mkdir()
    other.chmod(mode)
    drives(
        monkeypatch,
        mount("/dev/a", str(home), "ext4"),
        mount("/dev/b", str(other), kind, options),
    )
    found = (await DriveList(home).read())[1].drive
    assert (found.can_hold, found.reason) == (reason is None, reason)


def test_quitting_does_not_wait_for_a_dead_network_drive(tmp_path: Path) -> None:
    script = """
import asyncio, sys, time
from pathlib import Path
from skulk.store import library_drives
from skulk.store.library_drives import DriveList, Mount
library_drives.PROBE_SECONDS = 0.1
library_drives._mounts = lambda: (Mount("nas:/x", "/", "nfs4", frozenset({"rw"})),)
library_drives.select_mounts = lambda mounts, home, platform: mounts
library_drives._locate = lambda *_: time.sleep(60)
assert asyncio.run(DriveList(Path(sys.argv[1])).read()) == ()
"""
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], timeout=30, check=False
    )
    assert done.returncode == 0
