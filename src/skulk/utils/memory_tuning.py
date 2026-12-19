"""Process-level memory tuning helpers for Skulk nodes (stdlib-only)."""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Final

# glibc <malloc.h> constant for M_ARENA_MAX across Linux architectures.
_GLIBC_M_ARENA_MAX: Final[int] = -8
_DEFAULT_LINUX_MALLOC_ARENA_MAX: Final[int] = 2
SKULK_MALLOC_ARENA_MAX_ENV: Final[str] = "SKULK_MALLOC_ARENA_MAX"


def apply_linux_malloc_arena_cap() -> int | None:
    """Cap glibc per-thread malloc arenas on Linux for the current process.

    Linux glibc ``ptmalloc2`` defaults to up to ``8 * num_cpus`` independent
    64 MiB arenas across threads, inflating idle anonymous RSS by ~80–150 MB on
    multi-core Linux nodes. Calling ``mallopt(M_ARENA_MAX, N)`` before worker
    and Tokio threads spawn bounds arena growth in the ``skulk`` process
    without altering the environment inherited by external inference engines.

    Respects an operator-exported ``MALLOC_ARENA_MAX`` and can be configured or
    disabled (``0`` / ``off`` / ``false``) via ``SKULK_MALLOC_ARENA_MAX``.

    Returns:
        The applied arena cap on Linux glibc, or ``None`` if skipped/unsupported.
    """
    if sys.platform != "linux":
        return None
    if "MALLOC_ARENA_MAX" in os.environ:
        return None

    raw = os.environ.get(SKULK_MALLOC_ARENA_MAX_ENV)
    if raw is None or not raw.strip():
        arena_max = _DEFAULT_LINUX_MALLOC_ARENA_MAX
    else:
        normalized = raw.strip().lower()
        if normalized in ("0", "off", "false", "no", "disabled"):
            return None
        try:
            arena_max = int(normalized)
        except ValueError:
            return None
        if arena_max < 1:
            return None

    try:
        libc = ctypes.CDLL(None)
        mallopt = getattr(libc, "mallopt", None)
        if mallopt is None:
            return None
        mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        mallopt.restype = ctypes.c_int
        rc = int(mallopt(_GLIBC_M_ARENA_MAX, arena_max))
        return arena_max if rc == 1 else None
    except (OSError, AttributeError):
        return None
