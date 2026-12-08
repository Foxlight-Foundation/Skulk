"""Observe Core-created native directories before any model or output writes."""

from __future__ import annotations

import errno
import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path

from .contracts import (
    NativeMusicDirectoryIdentity,
    NativeMusicRequest,
    NativeMusicServeConfig,
)

_GENERIC_READ = 0x80000000
_READ_CONTROL = 0x00020000
_FILE_READ_ATTRIBUTES = 0x00000080
_FILE_SHARE_ALL = 0x00000007
_OPEN_EXISTING = 3
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt
    import msvcrt

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateFileW.argtypes = (
        wt.LPCWSTR,
        wt.DWORD,
        wt.DWORD,
        ctypes.c_void_p,
        wt.DWORD,
        wt.DWORD,
        wt.HANDLE,
    )
    _kernel32.CreateFileW.restype = wt.HANDLE
    _create_file: Callable[
        [str, int, int, object, int, int, object], int | None
    ] = _kernel32.CreateFileW
    _kernel32.CloseHandle.argtypes = (wt.HANDLE,)
    _kernel32.CloseHandle.restype = wt.BOOL
    _close_handle: Callable[[int], int] = _kernel32.CloseHandle
    _INVALID_HANDLE = ctypes.c_void_p(-1).value

    def _open_windows_handle_unfollowed(
        path: Path, *, desired_access: int, flags: int
    ) -> int:
        handle = _create_file(
            str(path),
            desired_access,
            _FILE_SHARE_ALL,
            None,
            _OPEN_EXISTING,
            flags,
            None,
        )
        if not handle or handle == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY)
        except BaseException:
            _ = _close_handle(handle)
            raise


def open_regular_unfollowed(path: Path) -> int:
    """Open a regular file for reading without following a final symlink or junction."""
    if sys.platform == "win32":
        descriptor = _open_windows_handle_unfollowed(
            path,
            desired_access=_GENERIC_READ,
            flags=_FILE_FLAG_OPEN_REPARSE_POINT,
        )
        try:
            facts = os.fstat(descriptor)
            if facts.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError(
                    errno.ELOOP, "Too many levels of symbolic links", str(path)
                )
            if not stat.S_ISREG(facts.st_mode):
                raise OSError(errno.EINVAL, "Not a regular file", str(path))
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise
    return os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)


def verify_directory(
    path: Path, identity: NativeMusicDirectoryIdentity, *, empty: bool = False
) -> None:
    """Require the exact private directory without following its final symlink.

    Core creates and journals this inode before the child receives its identity.
    The native process neither invents ownership from an existing pathname nor
    removes a mismatched directory. An ancestor alias, such as macOS temporary
    directory aliases, is valid when it still resolves to the admitted inode.
    """
    if sys.platform == "win32":
        descriptor = _open_windows_handle_unfollowed(
            path,
            desired_access=_READ_CONTROL | _FILE_READ_ATTRIBUTES,
            flags=_FILE_FLAG_OPEN_REPARSE_POINT | _FILE_FLAG_BACKUP_SEMANTICS,
        )
        try:
            facts = os.fstat(descriptor)
            if facts.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError(
                    errno.ELOOP, "Too many levels of symbolic links", str(path)
                )
            if (
                not stat.S_ISDIR(facts.st_mode)
                or (facts.st_dev, facts.st_ino) != (identity.device, identity.inode)
                or empty
                and os.listdir(path)
            ):
                raise ValueError(
                    "native music directory differs from Core-owned custody"
                )
        finally:
            os.close(descriptor)
        return
    descriptor = os.open(
        path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    )
    try:
        facts = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(facts.st_mode)
            or stat.S_IMODE(facts.st_mode) != 0o700
            or facts.st_uid != os.getuid()
            or (facts.st_dev, facts.st_ino) != (identity.device, identity.inode)
            or empty
            and os.listdir(descriptor)
        ):
            raise ValueError("native music directory differs from Core-owned custody")
    finally:
        os.close(descriptor)


def verify_lifetime(configuration: NativeMusicServeConfig, *, initial: bool) -> None:
    """Check owned inodes and require a fresh loader before initialization.

    Core may reserve result directories while the model loads. Their individual
    inode and emptiness checks belong immediately before each native admission.
    """
    root = Path(configuration.directory)
    verify_directory(root, configuration.directory_identity)
    verify_directory(root / "requests", configuration.requests_identity)
    verify_directory(root / "loader", configuration.loader_identity, empty=initial)
    if set(os.listdir(root)) != {"requests", "loader"}:
        raise ValueError("native music lifetime was not empty before initialization")


def verify_request_directory(
    configuration: NativeMusicServeConfig,
    request: NativeMusicRequest,
    *,
    empty: bool,
) -> Path:
    """Require an admitted result inode beneath the exact running lifetime.

    The parent must observe the result before submission so cancellation during
    conditioning or native inference still has independent cleanup authority.
    Native completion never grants ownership retroactively.
    """
    verify_lifetime(configuration, initial=False)
    expected = Path(configuration.directory) / "requests" / request.request_id
    if Path(request.output_directory) != expected:
        raise ValueError(
            "native music output must use its exclusive lifetime request directory"
        )
    verify_directory(expected, request.output_directory_identity, empty=empty)
    return expected
