"""Canonical internal type for text generation task parameters.

All external API formats (Chat Completions, Claude Messages, OpenAI Responses)
are converted to TextGenerationTaskParams at the API boundary via adapters.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from skulk.shared.types.common import ModelId

if TYPE_CHECKING:
    from skulk.shared.models.capabilities import ResolvedCapabilityProfile

MessageRole = Literal["user", "assistant", "system", "developer"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
REASONING_EFFORT_ORDER: tuple[ReasoningEffort, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)
"""Every reasoning effort, lowest first."""


def accepted_reasoning_effort(
    effort: ReasoningEffort, levels: Sequence[ReasoningEffort]
) -> ReasoningEffort:
    """Map a requested effort onto the levels a model's chat template accepts.

    Some templates accept only part of the public scale and refuse the rest
    (Qwen 4 takes ``low``, ``high`` and ``xhigh``; llama-server answers any
    other level with an error). The request is served at the lowest accepted
    level at or above the one asked for, so it never gets less reasoning than
    requested, or at the highest accepted level when it asked for more than
    the model has.

    Args:
        effort: The requested effort.
        levels: The efforts the model accepts while thinking, in any order.
            Empty means the model accepts every effort.

    Returns:
        ``effort`` unchanged when ``levels`` is empty, when it is already
        accepted, or when it is ``"none"`` (turning reasoning off is a separate
        control); otherwise the accepted level chosen as described.
    """
    if not levels or effort == "none" or effort in levels:
        return effort
    requested = REASONING_EFFORT_ORDER.index(effort)
    for level in REASONING_EFFORT_ORDER[requested:]:
        if level in levels:
            return level
    for level in reversed(REASONING_EFFORT_ORDER):
        if level in levels:
            return level
    return effort


def resolve_reasoning_params(
    reasoning_effort: ReasoningEffort | None,
    enable_thinking: bool | None,
    capability_profile: "ResolvedCapabilityProfile | None" = None,
) -> tuple[ReasoningEffort | None, bool | None]:
    """
    Resolve public thinking controls into the canonical internal request form.

    The Phase 2 contract is:
    - models without thinking support ignore reasoning controls entirely
    - models without toggle support ignore explicit thinking/toggle overrides,
      but still preserve explicit non-disabled reasoning-effort hints
    - ``reasoning_effort="none"`` always normalizes to the profile's disabled effort
      and disables thinking for toggleable models
    - ``enable_thinking=False`` disables thinking for toggleable models
    - ``enable_thinking=True`` enables thinking using either the explicit
      non-disabled effort or the profile default effort
    - when only ``reasoning_effort`` is provided, it determines thinking on/off
      relative to the profile's disabled effort
    - an enabled effort the model's chat template does not accept is replaced
      by an accepted one (see ``accepted_reasoning_effort``)
    - when neither value is provided for a toggleable model with a known
      capability profile, use the profile's disabled effort so a missing UI/API
      control does not let tokenizer defaults route the whole answer into hidden
      reasoning
    """
    enabled_effort = (
        capability_profile.default_reasoning_effort
        if capability_profile is not None
        else "medium"
    )
    disabled_effort = (
        capability_profile.disabled_reasoning_effort
        if capability_profile is not None
        else "none"
    )
    supports_thinking = (
        capability_profile.supports_thinking
        if capability_profile is not None
        else True
    )
    supports_toggle = (
        capability_profile.supports_thinking_toggle
        if capability_profile is not None
        else True
    )
    levels = (
        capability_profile.reasoning_effort_levels
        if capability_profile is not None
        else ()
    )

    if not supports_thinking:
        return None, None

    if not supports_toggle:
        if reasoning_effort is not None and reasoning_effort != "none":
            return accepted_reasoning_effort(reasoning_effort, levels), None
        return None, None

    if reasoning_effort == "none" or enable_thinking is False:
        return disabled_effort, False

    if enable_thinking is True:
        if reasoning_effort is not None and reasoning_effort != disabled_effort:
            return accepted_reasoning_effort(reasoning_effort, levels), True
        return accepted_reasoning_effort(enabled_effort, levels), True

    if reasoning_effort is not None:
        if reasoning_effort == disabled_effort:
            return reasoning_effort, False
        return accepted_reasoning_effort(reasoning_effort, levels), True

    if capability_profile is not None:
        return disabled_effort, False

    return None, None


class InputMessage(BaseModel, frozen=True):
    """Internal message for text generation pipelines."""

    role: MessageRole
    content: str


class TextGenerationTaskParams(BaseModel, frozen=True):
    """Canonical internal task params for text generation.

    Every API adapter converts its wire type into this before handing
    off to the master/worker pipeline.
    """

    model: ModelId
    input: list[InputMessage]
    instructions: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    """OpenAI tool_choice passthrough ("auto"/"none"/"required" or a forced
    function selector). Previously accepted at the API boundary but dropped
    before dispatch, so served engines always saw None."""
    parallel_tool_calls: bool | None = None
    """Optional OpenAI parallel_tool_calls passthrough when tools are offered."""
    bench: bool = False
    top_k: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    chat_template_messages: list[dict[str, Any]] | None = None
    reasoning_effort: ReasoningEffort | None = None
    enable_thinking: bool | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    repetition_context_size: int | None = None
    images: list[str] = Field(default_factory=list)
    image_hashes: dict[int, str] = Field(default_factory=dict)
    total_input_chunks: int = 0
    image_count: int = 0
