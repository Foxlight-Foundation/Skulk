"""Card-aware translation of Skulk's thinking controls for the served engines.

The served runners (``llama_server``, ``vllm``) forward ``enable_thinking``
and ``reasoning_effort`` to their servers as generic levers. Families whose
templates read something else need a translation step that knows the card;
this module holds those translations so both runners share one behavior.
"""

from __future__ import annotations

from typing import Final, cast

from skulk.shared.models.capabilities import (
    ResolvedCapabilityProfile,
    muse_glimmer_template_kwargs,
    resolve_model_capability_profile,
    uses_muse_glimmer_protocol,
)
from skulk.shared.models.model_cards import ModelCard
from skulk.shared.types.text_generation import (
    ReasoningEffort,
    accepted_reasoning_effort,
)
from skulk.worker.runner.bootstrap import logger

_REASONING_EFFORTS: Final[frozenset[str]] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh"}
)


def _profile_or_none(card: ModelCard | None) -> ResolvedCapabilityProfile | None:
    """Resolve ``card``'s capability profile, or ``None`` when it cannot be read.

    A card the capability resolver cannot read is treated as having no family
    contract rather than raised, so an odd custom card degrades to the generic
    levers instead of failing the request or the server start.
    """
    if card is None:
        return None
    try:
        return resolve_model_capability_profile(card.model_id, model_card=card)
    except Exception as exc:  # noqa: BLE001 - an unreadable card has no contract
        logger.opt(exception=exc).warning(
            f"capability resolution failed for {card.model_id}; "
            "forwarding generic thinking controls"
        )
        return None


def served_reasoning_effort(
    card: ModelCard | None, effort: object, enable_thinking: object = None
) -> object:
    """The effort to send a served engine for ``card``, or ``None`` to send none.

    A model whose chat template accepts only some efforts (Qwen 4: ``low``,
    ``high``, ``xhigh``) raises on the others, and the server answers with an
    error. The API resolves requests onto an accepted level already; this
    repeats the mapping at the engine boundary so a task built without that
    resolution cannot reach the template with a level it refuses. The same
    templates refuse an effort beside ``enable_thinking=False``, so the effort
    is dropped when thinking is turned off. Every other card gets ``effort``
    back unchanged.
    """
    profile = _profile_or_none(card)
    if profile is None or not profile.reasoning_effort_levels:
        return effort
    if enable_thinking is False:
        return None
    if not isinstance(effort, str) or effort not in _REASONING_EFFORTS:
        return effort
    return accepted_reasoning_effort(
        cast("ReasoningEffort", effort), profile.reasoning_effort_levels
    )


def preserves_reasoning_history(card: ModelCard | None) -> bool:
    """Whether ``card``'s earlier assistant turns keep their reasoning in the prompt.

    False for a missing card and for one the capability resolver cannot read,
    which is the behavior every card had before the choice existed.
    """
    profile = _profile_or_none(card)
    return profile is not None and profile.preserve_reasoning_history


def muse_glimmer_strength_kwargs(
    card: ModelCard | None, effort: object
) -> dict[str, str]:
    """``reasoning_strength`` template kwargs when ``card`` is a Muse Glimmer model.

    Empty for every other family, for a missing card, and when no effort was
    requested (the template's own default, ``high``, then applies). A card the
    capability resolver cannot read is treated as not-Muse rather than raised,
    so an odd custom card degrades to the generic levers instead of failing
    the request.
    """
    profile = _profile_or_none(card)
    if profile is None:
        return {}
    if not uses_muse_glimmer_protocol(profile):
        return {}
    if not isinstance(effort, str) or effort not in _REASONING_EFFORTS:
        return {}
    return muse_glimmer_template_kwargs(profile, cast("ReasoningEffort", effort))
