"""The retired offline switch still parses, changes nothing, and warns."""

import sys

import pytest
from loguru import logger

from skulk.main import DEPRECATED_OFFLINE_WARNING, Args, warn_about_deprecated_offline


def _warnings_from(args: Args) -> list[str]:
    """Run the startup check and return the warnings it logged."""
    messages: list[str] = []
    handler = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    try:
        warn_about_deprecated_offline(args)
    finally:
        logger.remove(handler)
    return messages


def test_the_offline_flag_still_parses_and_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch configuration that passes --offline keeps starting."""
    monkeypatch.delenv("SKULK_OFFLINE", raising=False)
    monkeypatch.setattr(sys, "argv", ["skulk", "--offline"])

    args = Args.parse()

    assert args.deprecated_offline
    assert _warnings_from(args) == [DEPRECATED_OFFLINE_WARNING]


def test_the_offline_environment_variable_still_parses_and_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch configuration that sets SKULK_OFFLINE keeps starting."""
    monkeypatch.setenv("SKULK_OFFLINE", "true")
    monkeypatch.setattr(sys, "argv", ["skulk"])

    args = Args.parse()

    assert args.deprecated_offline
    assert _warnings_from(args) == [DEPRECATED_OFFLINE_WARNING]


def test_no_warning_without_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ordinary launch logs nothing about the retired switch."""
    monkeypatch.delenv("SKULK_OFFLINE", raising=False)
    monkeypatch.setattr(sys, "argv", ["skulk"])

    args = Args.parse()

    assert not args.deprecated_offline
    assert _warnings_from(args) == []
