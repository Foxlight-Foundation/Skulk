import pytest

from skulk.shared.models.capabilities import ResolvedCapabilityProfile
from skulk.shared.types.text_generation import (
    REASONING_EFFORT_ORDER,
    ReasoningEffort,
    accepted_reasoning_effort,
    resolve_reasoning_params,
)


def test_both_none_returns_none_none() -> None:
    assert resolve_reasoning_params(None, None) == (None, None)


def test_both_set_passes_through_unchanged_except_explicit_none() -> None:
    assert resolve_reasoning_params("high", True) == ("high", True)
    assert resolve_reasoning_params("low", False) == ("none", False)


def test_explicit_none_disables_thinking_even_with_explicit_flag() -> None:
    assert resolve_reasoning_params("none", True) == ("none", False)
    assert resolve_reasoning_params("none", False) == ("none", False)


def test_non_toggleable_thinking_models_preserve_explicit_effort_only() -> None:
    profile = ResolvedCapabilityProfile(
        supports_thinking=True,
        supports_thinking_toggle=False,
        default_reasoning_effort="high",
        disabled_reasoning_effort="none",
    )

    assert resolve_reasoning_params(None, True, profile) == (None, None)
    assert resolve_reasoning_params("none", None, profile) == (None, None)
    assert resolve_reasoning_params("high", True, profile) == ("high", None)
    assert resolve_reasoning_params("low", False, profile) == ("low", None)


def test_models_without_thinking_support_drop_reasoning_controls() -> None:
    profile = ResolvedCapabilityProfile(
        supports_thinking=False,
        supports_thinking_toggle=False,
    )

    assert resolve_reasoning_params(None, True, profile) == (None, None)
    assert resolve_reasoning_params("high", None, profile) == (None, None)


def test_enable_thinking_true_derives_medium() -> None:
    assert resolve_reasoning_params(None, True) == ("medium", True)


def test_enable_thinking_false_derives_none() -> None:
    assert resolve_reasoning_params(None, False) == ("none", False)


def test_reasoning_effort_none_derives_thinking_false() -> None:
    assert resolve_reasoning_params("none", None) == ("none", False)


@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh"])
def test_non_none_effort_derives_thinking_true(effort: str) -> None:
    assert resolve_reasoning_params(effort, None) == (effort, True)  # pyright: ignore[reportArgumentType]


_QWEN4_LEVELS: tuple[ReasoningEffort, ...] = ("low", "high", "xhigh")


@pytest.mark.parametrize(
    ("requested", "served"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("none", "none"),
    ],
)
def test_effort_maps_to_the_lowest_accepted_level_at_or_above(
    requested: ReasoningEffort, served: ReasoningEffort
) -> None:
    assert accepted_reasoning_effort(requested, _QWEN4_LEVELS) == served


def test_effort_above_every_accepted_level_takes_the_highest() -> None:
    assert accepted_reasoning_effort("xhigh", ("low", "medium")) == "medium"
    assert accepted_reasoning_effort("high", ("medium", "low")) == "medium"


def test_effort_passes_through_when_the_model_accepts_every_level() -> None:
    for effort in REASONING_EFFORT_ORDER:
        assert accepted_reasoning_effort(effort, ()) == effort


def test_resolution_never_yields_a_level_the_template_refuses() -> None:
    """Every public effort, with or without the toggle, lands on an accepted level."""
    profile = ResolvedCapabilityProfile(
        supports_thinking=True,
        supports_thinking_toggle=True,
        default_reasoning_effort="high",
        disabled_reasoning_effort="none",
        reasoning_effort_levels=_QWEN4_LEVELS,
    )
    for effort in REASONING_EFFORT_ORDER:
        for toggle in (None, True, False):
            resolved_effort, thinking = resolve_reasoning_params(
                effort, toggle, profile
            )
            if thinking:
                assert resolved_effort in _QWEN4_LEVELS, (effort, toggle)
            else:
                # Off is sent as the toggle alone; the template refuses an
                # effort beside enable_thinking=False.
                assert resolved_effort == "none", (effort, toggle)
    assert resolve_reasoning_params("medium", None, profile) == ("high", True)
    assert resolve_reasoning_params("minimal", True, profile) == ("low", True)
    assert resolve_reasoning_params(None, True, profile) == ("high", True)
    assert resolve_reasoning_params(None, None, profile) == ("none", False)


def test_a_card_default_outside_the_accepted_levels_is_mapped_too() -> None:
    profile = ResolvedCapabilityProfile(
        supports_thinking=True,
        supports_thinking_toggle=True,
        default_reasoning_effort="medium",
        reasoning_effort_levels=_QWEN4_LEVELS,
    )
    assert resolve_reasoning_params(None, True, profile) == ("high", True)


def test_non_toggleable_models_get_an_accepted_level() -> None:
    profile = ResolvedCapabilityProfile(
        supports_thinking=True,
        supports_thinking_toggle=False,
        reasoning_effort_levels=_QWEN4_LEVELS,
    )
    assert resolve_reasoning_params("medium", None, profile) == ("high", None)
