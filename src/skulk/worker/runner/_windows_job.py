# pyright: reportAny=false
# ruff: noqa: E402
"""Win32 Job Object and parent-synchronization guards for runner subprocesses.

Linux runners reap child inference servers via ``prctl(PR_SET_PDEATHSIG)`` and
detect supervisor death when ``os.getppid()`` changes to ``1``. Neither exists
on Windows: ``os.getppid()`` retains the dead parent's PID forever, and a child
``llama-server.exe`` outlives an abruptly terminated runner unless bound to a
Job Object.

This module provides both Windows equivalents:

- :class:`WindowsKillOnCloseJob`: binds a spawned server ``Popen`` to a Win32
  Job Object configured with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``. When the
  runner exits or crashes for any reason, the kernel closes the runner's job
  handle and terminates the server process immediately.
- :func:`open_parent_synchronization_handle` / :func:`wait_for_handle_signaled`:
  opens ``SYNCHRONIZE`` access on the supervisor PID at runner startup and
  blocks a daemon thread in ``WaitForSingleObject`` with zero polling overhead.
"""

import sys

assert sys.platform == "win32"

import ctypes
import ctypes.wintypes as wt
import subprocess
from typing import final

from loguru import logger

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_SYNCHRONIZE = 0x00100000
_PROCESS_SUSPEND_RESUME = 0x0800
_WAIT_OBJECT_0 = 0
_INFINITE = 0xFFFFFFFF
CREATE_SUSPENDED = 0x00000004


class _BasicLimitInformation(ctypes.Structure):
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


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = (
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    )


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_CreateJobObjectW = _kernel32.CreateJobObjectW
_CreateJobObjectW.argtypes = (ctypes.c_void_p, wt.LPCWSTR)
_CreateJobObjectW.restype = wt.HANDLE

_SetInformationJobObject = _kernel32.SetInformationJobObject
_SetInformationJobObject.argtypes = (
    wt.HANDLE,
    ctypes.c_int,
    ctypes.c_void_p,
    wt.DWORD,
)
_SetInformationJobObject.restype = wt.BOOL

_AssignProcessToJobObject = _kernel32.AssignProcessToJobObject
_AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
_AssignProcessToJobObject.restype = wt.BOOL

_TerminateJobObject = _kernel32.TerminateJobObject
_TerminateJobObject.argtypes = (wt.HANDLE, wt.UINT)
_TerminateJobObject.restype = wt.BOOL

_OpenProcess = _kernel32.OpenProcess
_OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
_OpenProcess.restype = wt.HANDLE

_WaitForSingleObject = _kernel32.WaitForSingleObject
_WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
_WaitForSingleObject.restype = wt.DWORD

_CloseHandle = _kernel32.CloseHandle
_CloseHandle.argtypes = (wt.HANDLE,)
_CloseHandle.restype = wt.BOOL

_ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
_NtResumeProcess = _ntdll.NtResumeProcess
_NtResumeProcess.argtypes = (wt.HANDLE,)
_NtResumeProcess.restype = ctypes.c_long


@final
class WindowsKillOnCloseJob:
    """Owns a Win32 Job Object that terminates assigned processes on close."""

    def __init__(self, handle: int) -> None:
        self._handle: int | None = handle

    def close(self) -> None:
        """Terminate any remaining members and close the job handle."""
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        _TerminateJobObject(handle, 1)
        _CloseHandle(handle)


def attach_kill_on_close_job(
    process: subprocess.Popen[bytes],
) -> WindowsKillOnCloseJob | None:
    """Assign ``process`` to a kill-on-close Win32 Job Object.

    ``process`` holds its own OS process handle open, so ``process.pid`` cannot
    be recycled by Windows while ``process`` is alive. Any failure logs a
    warning and returns ``None`` so graceful teardown still runs.
    """
    job = _CreateJobObjectW(None, None)
    if not job:
        logger.warning(
            f"CreateJobObjectW failed (winerr={ctypes.get_last_error()}); "
            "server child will rely on explicit teardown"
        )
        return None

    limits = _ExtendedLimitInformation()
    limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _SetInformationJobObject(
        job,
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(limits),
        ctypes.sizeof(limits),
    ):
        logger.warning(
            f"SetInformationJobObject failed (winerr={ctypes.get_last_error()})"
        )
        _CloseHandle(job)
        return None

    proc_handle = _OpenProcess(
        _PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, process.pid
    )
    if not proc_handle:
        if process.poll() is None:
            logger.warning(
                f"OpenProcess({process.pid}) for job assignment failed "
                f"(winerr={ctypes.get_last_error()})"
            )
        _CloseHandle(job)
        return None

    try:
        assigned = bool(_AssignProcessToJobObject(job, proc_handle))
        winerr = ctypes.get_last_error() if not assigned else 0
    finally:
        _CloseHandle(proc_handle)

    if not assigned:
        if process.poll() is None:
            logger.warning(
                f"AssignProcessToJobObject({process.pid}) failed (winerr={winerr})"
            )
        _CloseHandle(job)
        return None

    return WindowsKillOnCloseJob(int(job))


def open_parent_synchronization_handle(parent_pid: int) -> int | None:
    """Open a ``SYNCHRONIZE`` handle to ``parent_pid``, or ``None`` if already dead."""
    if parent_pid <= 0:
        return None
    handle = _OpenProcess(_SYNCHRONIZE, False, parent_pid)
    return int(handle) if handle else None


def wait_for_handle_signaled(handle: int) -> bool:
    """Block until ``handle`` signals process exit, then close ``handle``."""
    try:
        result = _WaitForSingleObject(handle, _INFINITE)
        return result == _WAIT_OBJECT_0
    finally:
        _CloseHandle(handle)


def resume_suspended_process(process: subprocess.Popen[bytes]) -> None:
    """Resume a process spawned with ``CREATE_SUSPENDED`` after job assignment."""
    proc_handle = _OpenProcess(_PROCESS_SUSPEND_RESUME, False, process.pid)
    if not proc_handle:
        raise OSError(
            ctypes.get_last_error(),
            f"OpenProcess({process.pid}) for NtResumeProcess failed",
        )
    try:
        status = int(_NtResumeProcess(proc_handle))
    finally:
        _CloseHandle(proc_handle)
    if status < 0:
        raise OSError(status, f"NtResumeProcess({process.pid}) failed")
