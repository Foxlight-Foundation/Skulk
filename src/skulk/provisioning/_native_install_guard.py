"""Standard-library-only guardian for a single owned native installer command."""

from __future__ import annotations

import contextlib
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from types import FrameType


def _main_windows(arguments: list[str]) -> int:
    assert sys.platform == "win32"
    import ctypes
    import ctypes.wintypes as wt
    import msvcrt

    if len(arguments) < 4:
        return 2
    parent, completion_handle, lock_handle = (int(value) for value in arguments[:3])
    if parent <= 1:
        return 2
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    kernel32.OpenProcess.restype = wt.HANDLE
    kernel32.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    kernel32.WaitForSingleObject.restype = wt.DWORD
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wt.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wt.HANDLE
    kernel32.SetInformationJobObject.argtypes = (
        wt.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wt.DWORD,
    )
    kernel32.SetInformationJobObject.restype = wt.BOOL
    kernel32.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
    kernel32.AssignProcessToJobObject.restype = wt.BOOL
    kernel32.TerminateJobObject.argtypes = (wt.HANDLE, wt.UINT)
    kernel32.TerminateJobObject.restype = wt.BOOL
    kernel32.GetCurrentProcess.argtypes = ()
    kernel32.GetCurrentProcess.restype = wt.HANDLE

    class _JobBasicLimits(ctypes.Structure):
        _fields_ = (
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        )

    class _IoCounters(ctypes.Structure):
        _fields_ = (
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        )

    class _JobExtendedLimits(ctypes.Structure):
        _fields_ = (
            ("BasicLimitInformation", _JobBasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        )

    parent_handle = kernel32.OpenProcess(0x00100000, False, parent)
    if not parent_handle or kernel32.WaitForSingleObject(parent_handle, 0) != 0x00000102:
        return 2
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return 2
    limits = _JobExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x00002000  # KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(
        job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
    ) or not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        return 2

    def watch_parent() -> None:
        kernel32.WaitForSingleObject(parent_handle, 0xFFFFFFFF)
        kernel32.TerminateJobObject(job, 1)
        os._exit(1)

    threading.Thread(target=watch_parent, daemon=True).start()
    completion_fd = msvcrt.open_osfhandle(completion_handle, 0)
    try:
        startup = subprocess.STARTUPINFO()
        if lock_handle >= 0:
            startup.lpAttributeList = {"handle_list": [lock_handle]}
        command = subprocess.Popen(
            arguments[3:],
            startupinfo=startup,
            close_fds=True,
        )
        status = command.wait()
        os.write(completion_fd, struct.pack("!i", status))
        os.close(completion_fd)
        completion_fd = -1
        while True:
            time.sleep(0.05)
    finally:
        if completion_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(completion_fd)
        kernel32.TerminateJobObject(job, 1)


def main(arguments: list[str]) -> int:
    """Run one command in this private group until its controller drains it.

    Arguments contain the expected parent PID, completion pipe, optional build
    lock descriptor (-1 when absent), and command. Report its signed exit status
    through the dedicated pipe, then keep the leader and inherited lock alive.
    Parent loss kills the complete group, including installer descendants.
    """
    if sys.platform == "win32":
        return _main_windows(arguments)
    if len(arguments) < 4:
        return 2
    parent, completion, lock = (int(value) for value in arguments[:3])
    if parent <= 1 or os.getppid() != parent or os.getpgrp() != os.getpid():
        return 2

    def hold_during_drain(_signal_number: int, _frame: FrameType | None) -> None:
        """Keep the parent watcher and inherited lock alive through the TERM phase."""
        return None

    # The controller sends TERM to the complete group before KILL. Its guardian
    # must survive that interval in case the controller itself dies. Use a
    # caught handler: unlike SIG_IGN, it resets to default when the command execs.
    signal.signal(signal.SIGTERM, hold_during_drain)

    def watch_parent() -> None:
        while os.getppid() == parent:
            time.sleep(0.05)
        os.killpg(os.getpgrp(), signal.SIGKILL)

    threading.Thread(target=watch_parent, daemon=True).start()
    # A separate completion pipe keeps command output opaque. Keeping this
    # unreaped group leader alive also prevents lock release or PGID reuse in
    # the gap between command completion and the controller's descendant drain.
    try:
        command = subprocess.Popen(
            arguments[3:], pass_fds=(() if lock < 0 else (lock,))
        )
        status = command.wait()
        os.write(completion, struct.pack("!i", status))
        os.close(completion)
        while True:
            time.sleep(0.05)
    finally:
        # Parent loss can close the completion pipe just as the command exits.
        # A BrokenPipeError must not exit this leader before the parent watcher
        # has killed surviving descendants and released their inherited lock.
        os.killpg(os.getpgrp(), signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
