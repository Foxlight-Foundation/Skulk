"""Cross-platform lifetime binding between a runner process and its child server.

Linux runners pass ``preexec_fn=_set_pdeathsig`` and macOS runners wrap the
server in ``parent_watchdog.py``. On Windows neither exists; instead
:func:`bind_server_to_runner_lifetime` assigns the spawned server ``Popen`` to
a Win32 Job Object configured with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` so
that abrupt runner death terminates the server inside the kernel.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Final, Protocol

if sys.platform == "win32":
    from skulk.worker.runner import _windows_job

WINDOWS_CREATE_SUSPENDED: Final = 0x00000004


class ServerJobGuard(Protocol):
    """Handle keeping a child inference server bound to this runner's lifetime."""

    def close(self) -> None:
        """Release and close the lifetime handle after graceful server teardown."""
        ...


def bind_server_to_runner_lifetime(
    process: subprocess.Popen[bytes],
) -> ServerJobGuard | None:
    """Bind ``process`` to exit if this runner dies, when the OS uses a job handle."""
    if sys.platform != "win32":
        return None
    return _windows_job.attach_kill_on_close_job(process)


def resume_server_process(process: subprocess.Popen[bytes]) -> None:
    """Resume a Windows server spawned suspended after job enrollment."""
    if sys.platform == "win32":
        _windows_job.resume_suspended_process(process)
