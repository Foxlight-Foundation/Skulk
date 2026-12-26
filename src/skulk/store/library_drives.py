"""List the drives on this computer that could hold a Sovereign Library.

An operator picks a drive by name and free space, never by typing a path. Paths
stay on this computer: a drive's ID only means something to the node that
listed it, which looks the drive up again before using it.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import plistlib
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Final, Literal, NamedTuple, cast

import psutil
from pydantic import Field

from skulk.store.preservation_contracts import PreservationContract

LIBRARY_FOLDER: Final = "Sovereign Library"
PROBE_SECONDS: Final = 4.0
"""A stalled network drive must not hold up the list of healthy ones."""

DriveKind = Literal["internal", "external", "network"]
DriveReason = Literal["read_only", "no_permission", "not_private", "unsupported_format"]

NETWORK_FILESYSTEMS: Final = frozenset(
    {"smbfs", "cifs", "smb3", "nfs", "nfs4", "afpfs", "webdav", "fuse.sshfs"}
)
LINUX_FILESYSTEMS: Final = frozenset(
    {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "bcachefs"}
    | {"exfat", "vfat", "ntfs", "ntfs3", "fuseblk"}
)
UNSUPPORTED_FILESYSTEMS: Final = frozenset({"msdos", "vfat", "webdav"})
"""FAT32 cannot hold files of 4 GB, which most models have."""
MOUNT_MODE_FILESYSTEMS: Final = frozenset({"exfat", "ntfs", "ntfs3", "fuseblk"})
"""These give every folder the mount's own owner and mode."""


class Mount(NamedTuple):
    """One mounted filesystem as the operating system reports it."""

    device: str
    path: str
    filesystem: str
    options: frozenset[str]


class LibraryDrive(PreservationContract):
    """One drive an operator may choose, without its path."""

    drive_id: str = Field(
        pattern=r"^[0-9a-f]{32}$",
        description="Opaque handle, meaningful only to the computer that listed it.",
    )
    name: str = Field(max_length=80, description="Name shown by the operating system.")
    kind: DriveKind = Field(description="How the drive is connected.")
    free_bytes: int = Field(ge=0, description="Space available to this account.")
    total_bytes: int = Field(ge=0, description="Size of the drive.")
    can_hold: bool = Field(description="Whether a Library can be created here.")
    reason: DriveReason | None = Field(
        default=None, description="Why the drive cannot hold a Library."
    )


class LocatedDrive(NamedTuple):
    """A drive together with the private folder Sovereign would use on it."""

    drive: LibraryDrive
    folder: Path


def _mounts() -> tuple[Mount, ...]:
    return tuple(
        Mount(
            item.device,
            item.mountpoint,
            item.fstype.lower(),
            frozenset(item.opts.split(",")),
        )
        for item in psutil.disk_partitions(all=True)
    )


def _mac_volume(path: str) -> dict[str, object]:
    """Ask macOS how a volume is connected; an unknown volume returns nothing."""
    try:
        reply = subprocess.run(
            ["/usr/sbin/diskutil", "info", "-plist", path],
            capture_output=True,
            timeout=PROBE_SECONDS,
            check=False,
        )
        value = cast(object, plistlib.loads(reply.stdout))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _linux_external(device: str, root: Path = Path("/sys/class/block")) -> bool:
    """Return whether a block device is removable or attached over USB."""
    try:
        node = (root / Path(os.path.realpath(device)).name).resolve(strict=True)
    except OSError:
        return False
    if "/usb" in str(node):
        return True
    for parent in (node, node.parent):
        try:
            if (parent / "removable").read_text().strip() == "1":
                return True
        except OSError:
            continue
    return False


def select_mounts(
    mounts: Sequence[Mount], home: Path, platform: str
) -> tuple[Mount, ...]:
    """Keep the drives a person would recognize, with the home drive first.

    Args:
        mounts: Every mount the operating system reports.
        home: This account's home folder.
        platform: ``sys.platform`` value to interpret the mounts for.

    Returns:
        The drive that holds the home folder, then other real drives and
        connected network folders. System volumes, container layers and
        repeated mounts of one device are left out.
    """
    if platform == "darwin":
        usable = [
            mount
            for mount in mounts
            if mount.path == "/"
            or (
                Path(mount.path).parent == Path("/Volumes")
                and "nobrowse" not in mount.options
            )
        ]
        own = next((mount for mount in usable if mount.path == "/"), None)
    else:
        usable = [
            mount
            for mount in mounts
            if mount.filesystem in LINUX_FILESYSTEMS | NETWORK_FILESYSTEMS
            and not mount.path.startswith(("/boot", "/snap", "/var/lib", "/run/snapd"))
        ]
        own = max(
            (mount for mount in usable if home.is_relative_to(mount.path)),
            key=lambda mount: len(mount.path),
            default=None,
        )
        if own is not None and own.path != "/":
            usable = [mount for mount in usable if mount.path != "/"]
    chosen: list[Mount] = [] if own is None else [own]
    devices = {mount.device for mount in chosen}
    for mount in sorted(usable, key=lambda item: item.path):
        if mount.device in devices:
            continue
        devices.add(mount.device)
        chosen.append(mount)
    return tuple(chosen)


def _keeps_folders_private(mount: Mount) -> bool:
    """Return whether a folder made on this drive can be closed to others.

    A Library requires that. Where every folder looks like the mount itself, a
    drive open to others would be offered and then refuse the new Library.
    """
    shared = mount.filesystem in MOUNT_MODE_FILESYSTEMS or (
        mount.filesystem in {"cifs", "smb3"}
        and "nounix" in mount.options
        and not mount.options & {"cifsacl", "modefromsid"}
    )
    if not shared:
        return True
    info = os.stat(mount.path)
    return info.st_uid == os.getuid() and not info.st_mode & 0o077


def _reason(
    mount: Mount, folder: Path, writable: Callable[[Path], bool]
) -> DriveReason | None:
    if "ro" in mount.options or "read-only" in mount.options:
        return "read_only"
    if mount.filesystem in UNSUPPORTED_FILESYSTEMS:
        return "unsupported_format"
    if not writable(folder if folder.is_dir() else folder.parent):
        return "no_permission"
    if not _keeps_folders_private(mount):
        return "not_private"
    return None


def _locate(mount: Mount, home: Path, own: bool) -> LocatedDrive | None:
    base = home if own else Path(mount.path)
    folder = base / LIBRARY_FOLDER
    name = Path(mount.path).name
    kind: DriveKind = (
        "network" if mount.filesystem in NETWORK_FILESYSTEMS else "internal"
    )
    options = mount.options
    if sys.platform == "darwin" and kind != "network":
        details = _mac_volume(mount.path)
        if details.get("BusProtocol") == "Disk Image" and (
            details.get("WritableVolume") is not True
        ):
            # A mounted installer is not a drive anyone keeps models on.
            return None
        if details.get("WritableVolume") is False and not own:
            options = options | {"ro"}
        if not own and details.get("Internal") is not True:
            kind = "external"
        volume = details.get("VolumeName")
        name = volume if isinstance(volume, str) and volume else name
    elif kind != "network" and _linux_external(mount.device):
        kind = "external"
    try:
        usage = shutil.disk_usage(base)
        reason = _reason(
            # The sealed macOS system volume is read-only; the home folder is not.
            mount._replace(options=options - {"ro", "read-only"} if own else options),
            folder,
            lambda path: os.access(path, os.W_OK | os.X_OK),
        )
    except OSError:
        return None
    return LocatedDrive(
        LibraryDrive(
            drive_id=hashlib.sha256(
                "\0".join((mount.device, mount.path)).encode()
            ).hexdigest()[:32],
            name=(name or ("System" if own else "Drive"))[:80],
            kind=kind,
            free_bytes=usage.free,
            total_bytes=usage.total,
            can_hold=reason is None,
            reason=reason,
        ),
        folder,
    )


def _probe(mount: Mount, home: Path, own: bool) -> asyncio.Future[LocatedDrive | None]:
    """Check one drive on a thread of its own.

    A dead network mount can block its thread forever. Python waits for shared
    worker threads when it quits, so Skulk could then never stop.
    """
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[LocatedDrive | None] = loop.create_future()

    def deliver(located: LocatedDrive | None, error: Exception | None) -> None:
        if answer.done():
            return
        if error is not None:
            answer.set_exception(error)
        else:
            answer.set_result(located)

    def check() -> None:
        located, failure = None, None
        try:
            located = _locate(mount, home, own)
        except Exception as error:  # Reported to whoever reads the list.
            failure = error
        # The loop may be closed when a drive answers only after Skulk stopped.
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(deliver, located, failure)

    threading.Thread(target=check, name="library-drive", daemon=True).start()
    return answer


class DriveList:
    """Read this computer's drives without letting one bad mount block the rest."""

    def __init__(self, home: Path | None = None) -> None:
        """Create a reader.

        Args:
            home: Account home folder, replaceable for tests.
        """
        self._home = home or Path.home()
        self._pending: dict[Mount, asyncio.Future[LocatedDrive | None]] = {}

    async def read(self) -> tuple[LocatedDrive, ...]:
        """Return drives that answered in time, the home drive first."""
        mounts = select_mounts(
            await asyncio.to_thread(_mounts), self._home, sys.platform
        )
        # The home drive is listed first, unless its filesystem is not one a
        # Library can use. Another drive must never stand in for it: that would
        # put the Library in the home folder under the other drive's name.
        own = next(
            (
                mount
                for mount in mounts[:1]
                if (
                    mount.path == "/"
                    if sys.platform == "darwin"
                    else self._home.is_relative_to(mount.path)
                )
            ),
            None,
        )
        for mount in mounts:
            # A probe still stuck on a dead mount is reused, so repeated reads
            # cannot use up threads.
            if mount not in self._pending:
                self._pending[mount] = _probe(mount, self._home, mount == own)
        tasks = {mount: self._pending[mount] for mount in mounts}
        if tasks:
            await asyncio.wait(tasks.values(), timeout=PROBE_SECONDS)
        found: list[LocatedDrive] = []
        for mount, task in tasks.items():
            if not task.done():
                continue
            self._pending.pop(mount, None)
            located = task.result()
            if located is not None:
                found.append(located)
        return tuple(found)
