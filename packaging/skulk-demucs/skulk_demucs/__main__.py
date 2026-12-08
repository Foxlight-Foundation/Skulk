"""Private native CLI with bounded job/result JSON and parent-death cleanup."""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from .contracts import (
    NativeSeparationFrame,
    NativeSeparationJob,
    NativeSeparationProgress,
    NativeSeparationServeConfig,
)

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt

    class _JobBasicLimits(ctypes.Structure):
        LimitFlags: int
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

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    _kernel32.OpenProcess.restype = wt.HANDLE
    _open_process: Callable[[int, bool, int], int | None] = _kernel32.OpenProcess
    _kernel32.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    _kernel32.WaitForSingleObject.restype = wt.DWORD
    _wait_single: Callable[[int, int], int] = _kernel32.WaitForSingleObject
    _kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wt.LPCWSTR)
    _kernel32.CreateJobObjectW.restype = wt.HANDLE
    _create_job: Callable[[object, str | None], int | None] = _kernel32.CreateJobObjectW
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
    _kernel32.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
    _kernel32.AssignProcessToJobObject.restype = wt.BOOL
    _assign_job: Callable[[int, int], int] = _kernel32.AssignProcessToJobObject
    _kernel32.TerminateJobObject.argtypes = (wt.HANDLE, wt.UINT)
    _kernel32.TerminateJobObject.restype = wt.BOOL
    _terminate_job: Callable[[int, int], int] = _kernel32.TerminateJobObject
    _kernel32.GetCurrentProcess.argtypes = ()
    _kernel32.GetCurrentProcess.restype = wt.HANDLE
    _current_process: Callable[[], int] = _kernel32.GetCurrentProcess

    def _arm_windows_parent_job(parent_pid: int) -> None:
        if parent_pid <= 1:
            raise ValueError(
                "native separation requires a supervised private process session"
            )
        parent_handle = _open_process(0x00100000, False, parent_pid)
        if not parent_handle or _wait_single(parent_handle, 0) != 0x00000102:
            raise ValueError(
                "native separation requires a supervised private process session"
            )
        win_job = _create_job(None, None)
        if not win_job:
            raise OSError("failed to create native separation job object")
        limits = _JobExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x00002000
        if not _set_job_info(
            win_job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ) or not _assign_job(win_job, _current_process()):
            raise OSError("failed to bind native separation job object")

        def reap() -> None:
            _ = _wait_single(parent_handle, 0xFFFFFFFF)
            _ = _terminate_job(win_job, 1)
            os._exit(1)

        threading.Thread(target=reap, daemon=True).start()


class Arguments(argparse.Namespace):
    """Typed private local CLI arguments, never an exposed HTTP surface."""

    job: Path | None
    serve: Path | None
    parent_pid: int


def main() -> None:
    """Run a strict job or resident model; stop its group when the owner dies."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", type=Path)
    mode.add_argument("--serve", type=Path)
    parser.add_argument("--parent-pid", type=int, required=True)
    arguments = Arguments()
    parser.parse_args(namespace=arguments)
    if sys.platform == "win32":
        _arm_windows_parent_job(arguments.parent_pid)
    else:
        if arguments.parent_pid <= 1 or os.getpid() != os.getpgrp():
            raise ValueError(
                "native separation requires a supervised private process session"
            )

        def reap() -> None:
            while os.getppid() == arguments.parent_pid:
                time.sleep(0.25)
            os.killpg(os.getpgrp(), signal.SIGKILL)

        threading.Thread(target=reap, daemon=True).start()
    # Engine model management is never used. Force offline behavior as defense
    # in depth against an accidental future upstream download path.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    protocol: TextIO = sys.stdout

    def progress(record: NativeSeparationProgress) -> None:
        print(record.model_dump_json(), file=protocol, flush=True)

    selected = arguments.serve or arguments.job
    assert selected is not None
    with selected.open("rb") as source:
        data = source.read(16 * 1024 + 1)
    if len(data) > 16 * 1024:
        raise ValueError("native separation configuration exceeds its private bound")
    # Upstream diagnostics cannot become protocol messages. Owned output keeps
    # the original stdout, even while native imports print to redirected stderr.
    with contextlib.redirect_stdout(sys.stderr):
        if arguments.serve is not None:
            from .server import installed_payload_identity, serve

            def frame(record: NativeSeparationFrame) -> None:
                encoded = record.model_dump_json()
                if len(encoded.encode("utf-8")) + 1 > 16 * 1024:
                    raise ValueError("native resident response exceeds its bound")
                print(encoded, file=protocol, flush=True)

            serve(
                NativeSeparationServeConfig.model_validate_json(data),
                sys.stdin.buffer,
                frame,
                payload_sha256=installed_payload_identity(),
            )
        else:
            from .engine import separate

            job = NativeSeparationJob.model_validate_json(data)
            result = separate(job, progress)
            destination = Path(job.output_dir) / "result.json"
            with destination.open("x") as completed:
                completed.write(result.model_dump_json())


if __name__ == "__main__":
    main()
