"""The usage a served engine reports for a reply that held thinking.

llama.cpp gives one completion count, so the thinking part is counted from the
thinking text with the model's own tokenizer; vLLM's own usage is passed on.
"""

from __future__ import annotations

from skulk.api.types import GenerationStats
from skulk.shared.types.memory import Memory
from skulk.worker.runner.generation_stats import (
    ReasoningText,
    engine_usage,
    usage_with_reasoning,
)


def _stats(prompt: int, generation: int) -> GenerationStats:
    return GenerationStats(
        prompt_tps=1.0,
        generation_tps=1.0,
        prompt_tokens=prompt,
        generation_tokens=generation,
        peak_memory_usage=Memory.from_bytes(0),
    )


def _words(text: str) -> int:
    return len(text.split())


def test_thinking_text_is_counted_once_as_a_whole() -> None:
    seen: list[str] = []

    def count(text: str) -> int:
        seen.append(text)
        return _words(text)

    thinking = ReasoningText()
    for piece in ["first ", "", "second", " third"]:
        thinking.add(piece)

    assert thinking.count(count) == 3
    # One request for the joined text, not one per piece: pieces split tokens.
    assert seen == ["first second third"]


def test_a_reply_without_thinking_asks_the_tokenizer_nothing() -> None:
    def never(_text: str) -> int:
        raise AssertionError("the tokenizer must not be asked")

    assert ReasoningText().count(never) == 0


def test_a_tokenizer_that_fails_reports_zero_and_does_not_raise() -> None:
    def broken(_text: str) -> int:
        raise ValueError("tokenize reply has no token list")

    thinking = ReasoningText()
    thinking.add("some thinking")

    assert thinking.count(broken) == 0


def test_usage_carries_the_thinking_count() -> None:
    usage = usage_with_reasoning(_stats(25, 160), 120)

    assert usage is not None
    assert usage.prompt_tokens == 25
    assert usage.completion_tokens == 160
    assert usage.total_tokens == 185
    assert usage.completion_tokens_details.reasoning_tokens == 120


def test_a_thinking_count_above_the_reply_is_cut_to_the_reply() -> None:
    # Counting text again can give a token more than the engine generated.
    usage = usage_with_reasoning(_stats(25, 160), 161)

    assert usage is not None
    assert usage.completion_tokens_details.reasoning_tokens == 160


def test_no_usage_without_stats_or_a_measured_prompt() -> None:
    # The chat adapter's rule: a zero prompt count means "not measured".
    assert usage_with_reasoning(None, 5) is None
    assert usage_with_reasoning(_stats(0, 160), 5) is None


def test_an_engine_report_with_a_thinking_count_is_passed_on() -> None:
    usage = engine_usage(
        {
            "prompt_tokens": 30,
            "completion_tokens": 200,
            "total_tokens": 230,
            "prompt_tokens_details": {"cached_tokens": 12},
            "completion_tokens_details": {"reasoning_tokens": 150},
        }
    )

    assert usage is not None
    assert usage.completion_tokens_details.reasoning_tokens == 150
    assert usage.prompt_tokens_details.cached_tokens == 12
