import asyncio
import contextlib
import errno
import os
import pathlib
import tempfile
from collections.abc import Callable
from typing import LiteralString

import anyio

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


async def run_to_end[**P, T](
    work: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Run file work on a thread and wait for its end, even when cancelled.

    A thread cannot be stopped. Closing its file, deleting its folder or letting
    the next copy begin while it still works would corrupt either one, and
    closing a file under a stalled drive would block the event loop.

    Args:
        work: Blocking file work.
        args: Its positional arguments.
        kwargs: Its keyword arguments.

    Returns:
        What ``work`` returned.
    """
    task = asyncio.create_task(asyncio.to_thread(work, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Quitting right after a stop cancels again, which must not cut this short.
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                with anyio.CancelScope(shield=True):
                    _ = await asyncio.wait({task})
        if not task.cancelled():
            _ = task.exception()
        raise


def make_temp_path(name: LiteralString) -> str:
    return os.path.join(tempfile.mkdtemp(), name)
