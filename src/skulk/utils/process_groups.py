"""Stop owned subprocess sessions without releasing their leader PID early."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from weakref import WeakKeyDictionary

import psutil

WINDOWS_CREATE_SUSPENDED: int = 0x00000004 if sys.platform == "win32" else 0

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt
    from collections.abc import Callable, Sequence

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _WAIT_OBJECT_0 = 0
    _SYNCHRONIZE = 0x00100000
    _JOB_OBJECT_BASIC_LIMIT_INFORMATION = 2
    _JOB_OBJECT_BASIC_PROCESS_ID_LIST = 3
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    class _JobBasicLimits(ctypes.Structure):
        LimitFlags: int
        ActiveProcessLimit: int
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
        BasicLimitInformation: _JobBasicLimits
        _fields_ = (
            ("BasicLimitInformation", _JobBasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        )

    _kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wt.LPCWSTR)
    _kernel32.CreateJobObjectW.restype = wt.HANDLE
    _create_job: Callable[[object, str | None], int | None] = (
        _kernel32.CreateJobObjectW
    )

    _kernel32.SetInformationJobObject.argtypes = (
        wt.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wt.DWORD,
    )
    _kernel32.SetInformationJobObject.restype = wt.BOOL
    _set_job_info: Callable[[int, int, object, int], int] = (
        _kernel32.SetInformationJobObject
    )

    _kernel32.QueryInformationJobObject.argtypes = (
        wt.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.POINTER(wt.DWORD),
    )
    _kernel32.QueryInformationJobObject.restype = wt.BOOL
    _query_job_info: Callable[[int, int, object, int, object], int] = (
        _kernel32.QueryInformationJobObject
    )

    _kernel32.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
    _kernel32.AssignProcessToJobObject.restype = wt.BOOL
    _assign_job: Callable[[int, int], int] = _kernel32.AssignProcessToJobObject

    _kernel32.TerminateJobObject.argtypes = (wt.HANDLE, wt.UINT)
    _kernel32.TerminateJobObject.restype = wt.BOOL
    _terminate_job: Callable[[int, int], int] = _kernel32.TerminateJobObject

    _kernel32.TerminateProcess.argtypes = (wt.HANDLE, wt.UINT)
    _kernel32.TerminateProcess.restype = wt.BOOL
    _terminate_process: Callable[[int, int], int] = _kernel32.TerminateProcess

    _kernel32.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    _kernel32.WaitForSingleObject.restype = wt.DWORD
    _wait_single: Callable[[int, int], int] = _kernel32.WaitForSingleObject

    _kernel32.GetExitCodeProcess.argtypes = (wt.HANDLE, ctypes.POINTER(wt.DWORD))
    _kernel32.GetExitCodeProcess.restype = wt.BOOL
    _get_exit_code: Callable[[int, object], int] = _kernel32.GetExitCodeProcess

    _kernel32.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    _kernel32.OpenProcess.restype = wt.HANDLE
    _open_process: Callable[[int, bool, int], int | None] = _kernel32.OpenProcess

    _kernel32.CloseHandle.argtypes = (wt.HANDLE,)
    _kernel32.CloseHandle.restype = wt.BOOL
    _close_handle: Callable[[int], int] = _kernel32.CloseHandle

    _ntdll = ctypes.WinDLL("ntdll")
    _ntdll.NtResumeProcess.argtypes = (wt.HANDLE,)
    _ntdll.NtResumeProcess.restype = ctypes.c_long
    _nt_resume_process: Callable[[int], int] = _ntdll.NtResumeProcess

    _ATTACHED_JOBS: WeakKeyDictionary[subprocess.Popen[Any], int] = WeakKeyDictionary()

    def _process_handle[Output: (str, bytes)](
        process: subprocess.Popen[Output],
    ) -> int:
        raw_handle: object = getattr(process, "_handle", None)
        if not isinstance(raw_handle, int):
            raise RuntimeError("Windows subprocess lacks a Win32 process handle")
        return raw_handle

    def attach_windows_process_job[Output: (str, bytes)](
        process: subprocess.Popen[Output],
        *,
        kill_on_close: bool = False,
        resume: bool = False,
    ) -> None:
        """Bind ``process`` and its descendants to an owned Win32 Job Object."""
        if process in _ATTACHED_JOBS:
            if resume:
                process_handle = _process_handle(process)
                if _nt_resume_process(process_handle) < 0:
                    raise OSError("NtResumeProcess failed for Windows job child")
            return
        job = _create_job(None, None)
        if not job:
            if resume:
                _ = _terminate_process(_process_handle(process), 1)
            raise ctypes.WinError(ctypes.get_last_error(), "CreateJobObject")
        process_handle = _process_handle(process)
        try:
            if kill_on_close:
                limits = _JobExtendedLimits()
                limits.BasicLimitInformation.LimitFlags = (
                    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                )
                if not _set_job_info(
                    job,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    ctypes.byref(limits),
                    ctypes.sizeof(limits),
                ):
                    raise ctypes.WinError(
                        ctypes.get_last_error(), "SetInformationJobObject"
                    )
            if (
                not _assign_job(job, process_handle)
                and _wait_single(process_handle, 0) != _WAIT_OBJECT_0
            ):
                raise ctypes.WinError(
                    ctypes.get_last_error(), "AssignProcessToJobObject"
                )
            if resume and _nt_resume_process(process_handle) < 0:
                raise OSError("NtResumeProcess failed after job enrollment")
        except BaseException:
            if resume:
                _ = _terminate_process(process_handle, 1)
            _ = _close_handle(job)
            raise
        _ATTACHED_JOBS[process] = int(job)

    def resume_windows_process[Output: (str, bytes)](
        process: subprocess.Popen[Output],
    ) -> None:
        """Resume a ``WINDOWS_CREATE_SUSPENDED`` process after job enrollment."""
        if _nt_resume_process(_process_handle(process)) < 0:
            raise OSError("NtResumeProcess failed for Windows job child")

    def release_windows_process_job[Output: (str, bytes)](
        process: subprocess.Popen[Output], *, terminate: bool = False
    ) -> None:
        """Drain optional surviving job members and close the owned Job Object handle."""
        job = _ATTACHED_JOBS.get(process)
        if job is None:
            return
        member_handles: list[int] = []
        drained = True
        try:
            if terminate:
                freeze = _JobBasicLimits()
                freeze.LimitFlags = _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                freeze.ActiveProcessLimit = 1
                _ = _set_job_info(
                    job,
                    _JOB_OBJECT_BASIC_LIMIT_INFORMATION,
                    ctypes.byref(freeze),
                    ctypes.sizeof(freeze),
                )
                member_handles = _job_member_handles(job)
                _ = _terminate_job(job, 1)
                deadline = time.monotonic() + 3
                remaining: list[int] = list(member_handles)
                while remaining and time.monotonic() < deadline:
                    remaining = [
                        handle
                        for handle in remaining
                        if _wait_single(handle, 0) != _WAIT_OBJECT_0
                    ]
                    if remaining:
                        time.sleep(0.025)
                if remaining:
                    drained = False
                    raise subprocess.TimeoutExpired(process.args, 3)
        finally:
            for handle in member_handles:
                _ = _close_handle(handle)
            if drained:
                _ = _ATTACHED_JOBS.pop(process, None)
                _ = _close_handle(job)

    def _job_member_handles(job: int) -> list[int]:
        count = 64
        while True:
            class _PidList(ctypes.Structure):
                NumberOfProcessIdsInList: int
                ProcessIdList: Sequence[int]
                _fields_ = (
                    ("NumberOfAssignedProcesses", wt.DWORD),
                    ("NumberOfProcessIdsInList", wt.DWORD),
                    ("ProcessIdList", ctypes.c_size_t * count),
                )

            info = _PidList()
            if _query_job_info(
                job,
                _JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                ctypes.byref(info),
                ctypes.sizeof(info),
                None,
            ):
                handles: list[int] = []
                for idx in range(info.NumberOfProcessIdsInList):
                    pid = int(info.ProcessIdList[idx])
                    handle = _open_process(_SYNCHRONIZE, False, pid)
                    if handle:
                        handles.append(int(handle))
                return handles
            if ctypes.get_last_error() != 234:  # ERROR_MORE_DATA
                return []
            count *= 2
else:

    def attach_windows_process_job[Output: (str, bytes)](
        process: subprocess.Popen[Output],
        *,
        kill_on_close: bool = False,
        resume: bool = False,
    ) -> None:
        """No-op on POSIX where ``start_new_session=True`` isolates the group."""
        del process, kill_on_close, resume

    def resume_windows_process[Output: (str, bytes)](
        process: subprocess.Popen[Output],
    ) -> None:
        """No-op on POSIX."""
        del process

    def release_windows_process_job[Output: (str, bytes)](
        process: subprocess.Popen[Output], *, terminate: bool = False
    ) -> None:
        """No-op on POSIX."""
        del process, terminate


def resolve_windows_venv_child_pid(
    launcher_pid: int, interpreter: Path | None = None
) -> int | None:
    """Resolve the single base interpreter child spawned by a Windows venv launcher."""
    if sys.platform != "win32":
        return None
    expected_base: Path | None = None
    if interpreter is not None and len(interpreter.parents) >= 3:
        candidate = interpreter.parents[2] / "interpreter" / "python" / "python.exe"
        if candidate.is_file():
            expected_base = candidate.resolve()
    try:
        launcher = psutil.Process(launcher_pid)
        launcher_created = launcher.create_time()
        matches: list[int] = []
        for child in launcher.children(recursive=False):
            if child.create_time() + 1.0 < launcher_created:
                continue
            exe_path = Path(child.exe()).resolve()
            if expected_base is not None:
                if exe_path != expected_base:
                    continue
            elif exe_path.name.lower() != "python.exe":
                continue
            matches.append(child.pid)
        return matches[0] if len(matches) == 1 else None
    except (OSError, psutil.Error):
        return None
class ProcessExitObservation(Protocol):
    """Platform-neutral shape matching ``os.waitid_result`` fields."""

    @property
    def si_pid(self) -> int: ...
    @property
    def si_uid(self) -> int: ...
    @property
    def si_signo(self) -> int: ...
    @property
    def si_status(self) -> int: ...
    @property
    def si_code(self) -> int: ...


@dataclass(frozen=True, slots=True)
class _WindowsProcessExit:
    si_pid: int
    si_uid: int
    si_signo: int
    si_status: int
    si_code: int


def observe_process_exit[Output: (str, bytes)](
    process: subprocess.Popen[Output],
) -> ProcessExitObservation | None:
    """Observe an owned child's exit without reaping it or releasing its PID.

    Return None while running, otherwise its exit status. Callers must not
    poll or wait for the child before terminating its owned process group.
    """
    if sys.platform == "win32":
        process_handle = _process_handle(process)
        if _wait_single(process_handle, 0) != _WAIT_OBJECT_0:
            return None
        code = wt.DWORD()
        status = (
            int(code.value)
            if _get_exit_code(process_handle, ctypes.byref(code))
            else 1
        )
        return _WindowsProcessExit(
            si_pid=process.pid,
            si_uid=0,
            si_signo=0,
            si_status=status,
            si_code=1,
        )
    return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)


def _signal_group[Output: (str, bytes)](
    process: subprocess.Popen[Output], sent: signal.Signals
) -> None:
    assert sys.platform != "win32"
    try:
        os.killpg(process.pid, sent)
    except ProcessLookupError:
        return
    except PermissionError:
        # Darwin returns EPERM for an owned group containing only zombies.
        # A live member must still surface the real failure; never report
        # successful cancellation when an engine could not be stopped.
        for identifier in psutil.pids():
            try:
                if (
                    os.getpgid(identifier) == process.pid
                    and psutil.Process(identifier).status() != psutil.STATUS_ZOMBIE
                ):
                    raise
            except (ProcessLookupError, psutil.NoSuchProcess):
                continue


def _group_is_running(identity: int) -> bool:
    """Observe actual group members without reaping or releasing its leader."""
    assert sys.platform != "win32"
    for identifier in psutil.pids():
        try:
            if (
                os.getpgid(identifier) == identity
                and psutil.Process(identifier).status() != psutil.STATUS_ZOMBIE
            ):
                return True
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue
    return False


def terminate_process_group[Output: (str, bytes)](
    process: subprocess.Popen[Output],
    *,
    grace_seconds: float = 1.0,
    confirm_members: bool = False,
) -> None:
    """Terminate an owned session and reap its leader after signalling descendants.

    The child must have been started with start_new_session=True (or attached to
    an owned Win32 Job Object on Windows) and remain unreaped. Send TERM, allow
    the leader its grace interval, then send KILL before waiting. Real permission
    failures propagate to the supervisor. With confirm_members, retain the
    unreaped leader until every actual member is absent or a zombie. A timeout
    preserves ownership for an explicit retry.
    """
    # A caller that already reaped the leader no longer owns this numeric
    # group identity. Refuse before signalling a potentially reused PID.
    if process.returncode is not None:
        raise ValueError("cannot stop a process group after its leader was reaped")
    if sys.platform == "win32":
        del grace_seconds
        job = _ATTACHED_JOBS.get(process)
        member_handles: list[int] = []
        try:
            if job is not None:
                freeze = _JobBasicLimits()
                freeze.LimitFlags = _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                freeze.ActiveProcessLimit = 1
                _ = _set_job_info(
                    job,
                    _JOB_OBJECT_BASIC_LIMIT_INFORMATION,
                    ctypes.byref(freeze),
                    ctypes.sizeof(freeze),
                )
                member_handles = _job_member_handles(job)
                _ = _terminate_job(job, 1)
            process_handle = _process_handle(process)
            _ = _terminate_process(process_handle, 1)
            if confirm_members and member_handles:
                deadline = time.monotonic() + 3
                remaining: list[int] = list(member_handles)
                while remaining:
                    remaining = [
                        handle
                        for handle in remaining
                        if _wait_single(handle, 0) != _WAIT_OBJECT_0
                    ]
                    if not remaining:
                        break
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(process.args, 3)
                    time.sleep(0.025)
        finally:
            for handle in member_handles:
                _close_handle(handle)
        _ = process.wait(timeout=3)
        popped = _ATTACHED_JOBS.pop(process, None)
        if popped is not None:
            _close_handle(popped)
        return
    observe_process_exit(process)
    _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while observe_process_exit(process) is None and time.monotonic() < deadline:
        time.sleep(0.025)
    _signal_group(process, signal.SIGKILL)
    if confirm_members:
        deadline = time.monotonic() + 3
        while _group_is_running(process.pid):
            if time.monotonic() >= deadline:
                # Do not reap/release the group identity on an incomplete drain.
                raise subprocess.TimeoutExpired(process.args, 3)
            time.sleep(0.025)
    _ = process.wait(timeout=3)
