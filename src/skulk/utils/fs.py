import contextlib
import errno
import os
import pathlib
import tempfile
from typing import LiteralString

type StrPath = str | os.PathLike[str]
type BytesPath = bytes | os.PathLike[bytes]
type StrOrBytesPath = str | bytes | os.PathLike[str] | os.PathLike[bytes]


def delete_if_exists(filename: StrOrBytesPath) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.remove(filename)


def ensure_parent_directory_exists(filename: StrPath) -> None:
    """
    Ensure the directory containing the file exists (create it if necessary).
    """
    pathlib.Path(filename).parent.mkdir(parents=True, exist_ok=True)


def ensure_directory_exists(dirname: StrPath) -> None:
    """
    Ensure the directory exists (create it if necessary).
    """
    pathlib.Path(dirname).mkdir(parents=True, exist_ok=True)


def make_folders_below(root: pathlib.Path, relative: str) -> None:
    """Create the folders that hold ``root / relative``, but never ``root``.

    On a removable or network drive, ``root`` is missing only when the drive
    went away. Creating it again would write to the disk underneath.

    Args:
        root: Folder that must already exist.
        relative: File below it, with ``/`` between its parts.

    Raises:
        FileNotFoundError: When ``root`` or its drive is gone.
    """
    if not root.is_dir():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(root))
    folder = root
    for part in pathlib.PurePosixPath(relative).parts[:-1]:
        folder = folder / part
        folder.mkdir(mode=0o700, exist_ok=True)


def make_temp_path(name: LiteralString) -> str:
    return os.path.join(tempfile.mkdtemp(), name)
