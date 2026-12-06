# pyright: reportPrivateUsage=false
"""Tests for thinking-control forwarding to llama-server (#428/#420)."""

from __future__ import annotations

import pytest

from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    ReasoningCardConfig,
)
from skulk.shared.types.common import ModelId
from skulk.shared.types.memory import Memory
from skulk.shared.types.text_generation import (
    InputMessage,
    TextGenerationTaskParams,
)
from skulk.worker.runner.llama_server.runner import (
    _chat_template_server_args,
    model_declares_reasoning,
    reasoning_request_overrides,
)


def _params(**kwargs: object) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId("m"),
        input=[InputMessage(role="user", content="hi")],
        **kwargs,  # type: ignore[arg-type]
    )


def test_enable_thinking_false_forwards_chat_template_kwargs() -> None:
    # The throughput-cell case: enable_thinking=False must reach llama-server, or
    # the model reasons through the whole budget and returns empty content (#428).
    overrides = reasoning_request_overrides(_params(enable_thinking=False))
    assert overrides["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in overrides


def test_enable_thinking_true_forwards_toggle() -> None:
    overrides = reasoning_request_overrides(_params(enable_thinking=True))
    assert overrides["chat_template_kwargs"] == {"enable_thinking": True}


def test_reasoning_effort_forwarded_but_none_dropped() -> None:
    assert reasoning_request_overrides(_params(reasoning_effort="high")) == {
        "reasoning_effort": "high"
    }
    # "none" is not a valid server effort; disabling is expressed via
    # enable_thinking, so it must not be forwarded as reasoning_effort.
    assert reasoning_request_overrides(_params(reasoning_effort="none")) == {}


def test_no_controls_yields_no_overrides() -> None:
    # Neither set -> let the model's own default behavior stand.
    assert reasoning_request_overrides(_params()) == {}


def test_both_controls_combine() -> None:
    overrides = reasoning_request_overrides(
        _params(enable_thinking=True, reasoning_effort="medium")
    )
    assert overrides == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "medium",
    }


def _muse_card() -> ModelCard:
    return ModelCard(
        model_id=ModelId("unsloth/Muse-Glimmer-30B-GGUF"),
        storage_size=Memory.from_mb(100),
        n_layers=52,
        hidden_size=6656,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        family="muse-glimmer",
        capabilities=["text", "vision"],
    )


def test_muse_glimmer_effort_becomes_reasoning_strength() -> None:
    # Muse Glimmer's template reads reasoning_strength, not enable_thinking or
    # the harmony reasoning_effort field; both generic levers are dropped so a
    # toggle the template cannot honor is never sent as a false promise.
    overrides = reasoning_request_overrides(
        _params(reasoning_effort="xhigh", enable_thinking=True), _muse_card()
    )
    assert overrides == {"chat_template_kwargs": {"reasoning_strength": "xhigh"}}


def test_muse_glimmer_disable_request_maps_to_low() -> None:
    overrides = reasoning_request_overrides(
        _params(reasoning_effort="none"), _muse_card()
    )
    assert overrides == {"chat_template_kwargs": {"reasoning_strength": "low"}}


def test_muse_glimmer_without_effort_leaves_template_default() -> None:
    assert reasoning_request_overrides(_params(), _muse_card()) == {}


def test_other_families_keep_generic_levers_with_a_card() -> None:
    card = _muse_card().model_copy(
        update={"model_id": ModelId("Qwen/Qwen3.6-27B-FP8"), "family": "qwen"}
    )
    overrides = reasoning_request_overrides(
        _params(enable_thinking=False, reasoning_effort="low"), card
    )
    assert overrides == {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "low",
    }


def test_intrinsic_reasoning_family_keeps_the_server_reasoning_format() -> None:
    # The registry's Muse Glimmer card has no reasoning section and no thinking
    # capability; the family default still says the model reasons, so the
    # server must not be launched with --reasoning-format none (observed live:
    # the to=self channel streamed as content).
    assert model_declares_reasoning(_muse_card())
    plain = _muse_card().model_copy(
        update={"model_id": ModelId("example/plain-model"), "family": "custom"}
    )
    assert not model_declares_reasoning(plain)


def test_server_keeps_earlier_reasoning_out_of_rendered_prompts() -> None:
    """The server is told to drop earlier turns' reasoning when it renders.

    b11669 changed llama-server's default to preserve it, which would silently
    change multi-turn prompts and their token counts on an engine pin advance.
    """
    args = _chat_template_server_args()
    assert "--jinja" in args
    assert "--no-reasoning-preserve" in args
    assert "--reasoning-preserve" not in args


def _qwen4_card() -> ModelCard:
    return ModelCard(
        model_id=ModelId("ggml-org/Qwen4-35B-A3B-GGUF"),
        storage_size=Memory.from_mb(100),
        n_layers=40,
        hidden_size=2048,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        family="qwen",
        capabilities=["text", "vision", "thinking", "thinking_toggle"],
    )


@pytest.mark.parametrize(
    ("requested", "served"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ],
)
def test_qwen4_gets_an_effort_its_template_accepts(requested: str, served: str) -> None:
    # Qwen 4's template raises on any effort but low, high and xhigh, and
    # llama-server answers a refused level with an error.
    overrides = reasoning_request_overrides(
        _params(enable_thinking=True, reasoning_effort=requested), _qwen4_card()
    )
    assert overrides == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": served,
    }


def test_qwen4_thinking_off_sends_the_toggle_alone() -> None:
    # The template refuses an effort beside enable_thinking=False.
    overrides = reasoning_request_overrides(
        _params(enable_thinking=False, reasoning_effort="low"), _qwen4_card()
    )
    assert overrides == {"chat_template_kwargs": {"enable_thinking": False}}
    assert reasoning_request_overrides(
        _params(enable_thinking=False, reasoning_effort="none"), _qwen4_card()
    ) == {"chat_template_kwargs": {"enable_thinking": False}}


def test_qwen4_without_controls_leaves_the_template_default() -> None:
    assert reasoning_request_overrides(_params(), _qwen4_card()) == {}


def test_qwen4_server_keeps_earlier_reasoning_in_rendered_prompts() -> None:
    """Qwen 4 is trained with earlier thinking kept, so its server preserves it."""
    args = _chat_template_server_args(_qwen4_card())
    assert args == ["--jinja", "--reasoning-preserve"]


def test_preserved_reasoning_is_a_per_card_choice() -> None:
    """A card can ask for it or decline it; every other card keeps the drop."""
    other = _qwen4_card().model_copy(
        update={"model_id": ModelId("unsloth/Qwen3.6-35B-A3B-GGUF")}
    )
    assert _chat_template_server_args(other) == ["--jinja", "--no-reasoning-preserve"]
    opted_in = other.model_copy(
        update={"reasoning": ReasoningCardConfig(preserve_in_history=True)}
    )
    assert _chat_template_server_args(opted_in) == ["--jinja", "--reasoning-preserve"]
    opted_out = _qwen4_card().model_copy(
        update={"reasoning": ReasoningCardConfig(preserve_in_history=False)}
    )
    assert _chat_template_server_args(opted_out) == [
        "--jinja",
        "--no-reasoning-preserve",
    ]
    assert _chat_template_server_args(_muse_card()) == [
        "--jinja",
        "--no-reasoning-preserve",
    ]
