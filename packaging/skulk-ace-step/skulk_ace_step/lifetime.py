"""Owned process-group lifetime for native work that may outlive Python timeouts."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress

import psutil

_WIN_OWNED_JOB: int | None = None

_WINDOWS_GUARD_CODE = """
import ctypes, ctypes.wintypes as wt, os, sys, time
import psutil

parent_pid = int(sys.argv[1])
parent_created = float(sys.argv[2])
leader_pid = int(sys.argv[3])
leader_created = float(sys.argv[4])
job = int(sys.argv[5])
arm_handle = int(sys.argv[6])

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.WriteFile.argtypes = (wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p)
kernel32.WriteFile.restype = wt.BOOL
kernel32.CloseHandle.argtypes = (wt.HANDLE,)
kernel32.CloseHandle.restype = wt.BOOL
kernel32.SetInformationJobObject.argtypes = (wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD)
kernel32.SetInformationJobObject.restype = wt.BOOL
kernel32.QueryInformationJobObject.argtypes = (wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD))
kernel32.QueryInformationJobObject.restype = wt.BOOL
kernel32.TerminateJobObject.argtypes = (wt.HANDLE, wt.UINT)
kernel32.TerminateJobObject.restype = wt.BOOL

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

def same_process(pid: int, created: float) -> bool:
    try:
        proc = psutil.Process(pid)
        return abs(proc.create_time() - created) < 1e-3 and proc.is_running()
    except psutil.NoSuchProcess:
        return False

def job_has_members() -> bool:
    count = 64
    while True:
        class _PidList(ctypes.Structure):
            _fields_ = (
                ("NumberOfAssignedProcesses", wt.DWORD),
                ("NumberOfProcessIdsInList", wt.DWORD),
                ("ProcessIdList", ctypes.c_size_t * count),
            )
        info = _PidList()
        if kernel32.QueryInformationJobObject(job, 3, ctypes.byref(info), ctypes.sizeof(info), None):
            return info.NumberOfAssignedProcesses > 0 or info.NumberOfProcessIdsInList > 0
        if ctypes.get_last_error() != 234:
            return False
        count *= 2

written = wt.DWORD()
payload = ctypes.create_string_buffer(b"1", 1)
kernel32.WriteFile(arm_handle, payload, 1, ctypes.byref(written), None)
kernel32.CloseHandle(arm_handle)

while same_process(parent_pid, parent_created) and same_process(leader_pid, leader_created):
    time.sleep(0.05)

freeze = _JobBasicLimits()
freeze.LimitFlags = 0x00000008
freeze.ActiveProcessLimit = 1
kernel32.SetInformationJobObject(job, 2, ctypes.byref(freeze), ctypes.sizeof(freeze))
kernel32.TerminateJobObject(job, 9)
while job_has_members():
    kernel32.TerminateJobObject(job, 9)
    time.sleep(0.025)
os._exit(0)
"""


def terminate_owned_group() -> None:
    """Kill only this dedicated session, including lingering native threads/children."""
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wt

        if _WIN_OWNED_JOB is None:
            raise RuntimeError("native music cannot terminate an unarmed job")
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.TerminateJobObject.argtypes = (wt.HANDLE, wt.UINT)
        kernel32.TerminateJobObject.restype = wt.BOOL
        kernel32.TerminateJobObject(_WIN_OWNED_JOB, 9)
        os._exit(9)
    if os.getpid() != os.getpgrp():
        raise RuntimeError("native music cannot terminate a foreign process group")
    os.killpg(os.getpgrp(), signal.SIGKILL)


def _same_process(identifier: int, created: float) -> bool:
    try:
        process = psutil.Process(identifier)
        return (
            process.create_time() == created
            and process.status() != psutil.STATUS_ZOMBIE
        )
    except psutil.NoSuchProcess:
        return False


def _live_members(group: int, anchor: int) -> bool:
    assert sys.platform != "win32"
    for identifier in psutil.pids():
        try:
            if (
                identifier != anchor
                and os.getpgid(identifier) == group
                and psutil.Process(identifier).status() != psutil.STATUS_ZOMBIE
            ):
                return True
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue
    return False


def _signal(group: int, anchor: int, sent: signal.Signals) -> None:
    assert sys.platform != "win32"
    try:
        os.killpg(group, sent)
    except ProcessLookupError:
        return
    except PermissionError:
        # Darwin refuses a group containing only zombies. A live member must
        # preserve the real failure and every inherited ownership fence.
        if _live_members(group, anchor):
            raise


def _guard(
    parent: int, parent_created: float, leader: int, leader_created: float, anchor: int
) -> None:
    assert sys.platform != "win32"
    while _same_process(parent, parent_created) and _same_process(
        leader, leader_created
    ):
        time.sleep(0.1)
    _signal(leader, anchor, signal.SIGTERM)
    deadline = time.monotonic() + 0.5
    while _live_members(leader, anchor) and time.monotonic() < deadline:
        time.sleep(0.025)
    _signal(leader, anchor, signal.SIGKILL)
    while _live_members(leader, anchor):
        # An uninterruptible descendant can take arbitrarily long to drain.
        # Keep the actual inherited locks; elapsed time grants no file custody.
        time.sleep(0.1)
    os.waitpid(anchor, 0)


def _anchor(armed: int, drain: int | None) -> None:
    assert sys.platform != "win32"
    os.close(armed)
    if drain is not None:
        os.close(drain)
    for descriptor in (0, 1, 2):
        os.close(descriptor)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        signal.pause()


def _start_windows_guardian(parent_pid: int, drain_handle: int | None) -> None:
    global _WIN_OWNED_JOB
    assert sys.platform == "win32"
    import ctypes
    import ctypes.wintypes as wt
    import msvcrt

    if parent_pid <= 1:
        raise ValueError(
            "native music requires its actual supervisor and a private process session"
        )
    try:
        parent_proc = psutil.Process(parent_pid)
        if not parent_proc.is_running():
            raise ValueError(
                "native music requires its actual supervisor and a private process session"
            )
        parent_created = parent_proc.create_time()
    except psutil.NoSuchProcess:
        raise ValueError(
            "native music requires its actual supervisor and a private process session"
        ) from None

    leader = os.getpid()
    leader_created = psutil.Process().create_time()

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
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
    kernel32.GetCurrentProcess.argtypes = ()
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    kernel32.SetHandleInformation.argtypes = (wt.HANDLE, wt.DWORD, wt.DWORD)
    kernel32.SetHandleInformation.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = (wt.HANDLE,)
    kernel32.CloseHandle.restype = wt.BOOL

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

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error(), "CreateJobObject")
    limits = _JobExtendedLimits()
    # Allow ONLY the explicit detached guardian to break away from this job;
    # all ordinary descendants stay inside the job even with close_fds=True.
    limits.BasicLimitInformation.LimitFlags = 0x00000800  # JOB_OBJECT_LIMIT_BREAKAWAY_OK
    if not kernel32.SetInformationJobObject(
        job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
    ) or not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        kernel32.CloseHandle(job)
        raise ctypes.WinError(ctypes.get_last_error(), "AssignProcessToJobObject")
    if not kernel32.SetHandleInformation(job, 0x00000001, 0x00000001):
        kernel32.CloseHandle(job)
        raise ctypes.WinError(ctypes.get_last_error(), "SetHandleInformation")
    _WIN_OWNED_JOB = int(job)

    read_fd, write_fd = os.pipe()
    os.set_inheritable(write_fd, True)
    win_write = int(msvcrt.get_osfhandle(write_fd))
    try:
        # close_fds=False lets the detached guardian inherit the service/source
        # children-fence handles (plus drain_handle and job) just like fork().
        # Keep stdin/stdout/stderr isolated via DEVNULL so the leader's control
        # pipes are never held open by the guardian.
        _ = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                _WINDOWS_GUARD_CODE,
                str(parent_pid),
                repr(parent_created),
                str(leader),
                repr(leader_created),
                str(int(job)),
                str(win_write),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=False,
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP
                | 0x00000008  # DETACHED_PROCESS
                | 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
            ),
        )
    finally:
        os.close(write_fd)
        # Prevent non-guardian children from inheriting the job handle itself.
        _ = kernel32.SetHandleInformation(job, 0x00000001, 0)

    armed: list[bytes] = []

    def read_arm() -> None:
        with suppress(OSError):
            armed.append(os.read(read_fd, 1))

    try:
        reader = threading.Thread(target=read_arm, daemon=True)
        reader.start()
        reader.join(timeout=5.0)
        if reader.is_alive() or armed != [b"1"]:
            raise RuntimeError("native music custody guardian did not arm")
    finally:
        with suppress(OSError):
            os.close(read_fd)
        if drain_handle is not None:
            _ = kernel32.CloseHandle(drain_handle)


def start_parent_guardian(
    parent_pid: int,
    drain_descriptor: int | None = None,
    *,
    drain_handle: int | None = None,
) -> None:
    """Arm an independent custody owner before imports can create native children.

    The detached guardian inherits the service/source locks, outlives both Core
    and the native leader, and closes the drain pipe only after actual group
    exit. Its unreaped anchor remains in the original group, reserving that
    numeric group identity even when the leader is lost. Native/model processes
    never create this guardian after loading Torch or starting inference threads.
    """
    if sys.platform == "win32":
        _start_windows_guardian(parent_pid, drain_handle)
        return
    if parent_pid <= 1 or os.getppid() != parent_pid or os.getpid() != os.getpgrp():
        raise ValueError(
            "native music requires its actual supervisor and a private process session"
        )

    # Resolve both identities before the fork so their disappearance during
    # arming becomes a drain condition, not an unhandled setup exception.
    parent_created = psutil.Process(parent_pid).create_time()
    leader, leader_created = os.getpid(), psutil.Process().create_time()
    read, write = os.pipe()
    guardian = os.fork()
    if guardian:
        os.close(write)
        try:
            if not select.select([read], [], [], 5)[0] or os.read(read, 1) != b"1":
                raise RuntimeError("native music custody guardian did not arm")
        finally:
            os.close(read)
            if drain_descriptor is not None:
                os.close(drain_descriptor)
        return
    os.close(read)
    try:
        anchor = os.fork()
        if not anchor:
            _anchor(write, drain_descriptor)
            os._exit(0)
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        null = os.open(os.devnull, os.O_RDWR)
        os.dup2(null, 0)
        os.dup2(null, 1)
        if null > 2:
            os.close(null)
        try:
            os.write(write, b"1")
        except BrokenPipeError:
            # Losing the leader during arming still requires actual group
            # drain, including the anchor, before dropping inherited locks.
            pass
        finally:
            os.close(write)
        _guard(parent_pid, parent_created, leader, leader_created, anchor)
    except BaseException:
        # Unknown process state cannot authorize recovery. The parent reports
        # a bounded drain timeout while this independent owner retains locks.
        # Core loss can close diagnostics too; that is never permission to
        # release the remaining service/source ownership.
        with suppress(OSError):
            os.write(2, b"native music custody drain remains uncertain\n")
        while True:
            time.sleep(1)
    os._exit(0)
