"""Tests for process-level Linux malloc arena tuning."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from skulk.utils import memory_tuning


def test_apply_linux_malloc_arena_cap_skips_non_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(memory_tuning.sys, "platform", "darwin")
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.delenv("SKULK_MALLOC_ARENA_MAX", raising=False)
    assert memory_tuning.apply_linux_malloc_arena_cap() is None


def test_apply_linux_malloc_arena_cap_respects_operator_env_and_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class _FakeMallopt:
        argtypes: list[object] = []
        restype: object = None

        def __call__(self, param: int, value: int) -> int:
            calls.append((param, value))
            return 1

    fake_libc = SimpleNamespace(mallopt=_FakeMallopt())

    def _fake_cdll(_name: str | None) -> SimpleNamespace:
        return fake_libc

    monkeypatch.setattr(memory_tuning.sys, "platform", "linux")
    monkeypatch.setattr(memory_tuning.ctypes, "CDLL", _fake_cdll)

    # Operator MALLOC_ARENA_MAX takes precedence
    monkeypatch.setenv("MALLOC_ARENA_MAX", "8")
    monkeypatch.delenv("SKULK_MALLOC_ARENA_MAX", raising=False)
    assert memory_tuning.apply_linux_malloc_arena_cap() is None
    assert calls == []

    # Explicit disable via SKULK_MALLOC_ARENA_MAX=0
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.setenv("SKULK_MALLOC_ARENA_MAX", "0")
    assert memory_tuning.apply_linux_malloc_arena_cap() is None
    assert calls == []

    # Invalid value ignored safely
    monkeypatch.setenv("SKULK_MALLOC_ARENA_MAX", "bogus")
    assert memory_tuning.apply_linux_malloc_arena_cap() is None
    assert calls == []

    # Default cap = 2, without mutating child env MALLOC_ARENA_MAX
    monkeypatch.delenv("SKULK_MALLOC_ARENA_MAX", raising=False)
    assert memory_tuning.apply_linux_malloc_arena_cap() == 2
    assert calls == [(-8, 2)]
    assert "MALLOC_ARENA_MAX" not in os.environ

    # Custom cap via SKULK_MALLOC_ARENA_MAX=4
    monkeypatch.setenv("SKULK_MALLOC_ARENA_MAX", "4")
    assert memory_tuning.apply_linux_malloc_arena_cap() == 4
    assert calls == [(-8, 2), (-8, 4)]
