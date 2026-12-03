"""The count of generated tokens inside a thinking block."""

from skulk.worker.engines.mlx.generator.reasoning_count import ReasoningTokenCount


def _count(texts: list[str], *, in_thinking: bool) -> ReasoningTokenCount:
    count = ReasoningTokenCount(
        think_start="<think>", think_end="</think>", in_thinking=in_thinking
    )
    for text in texts:
        count.add(text)
    return count


def test_a_prompt_that_opens_thinking_counts_from_the_first_token() -> None:
    """The watched case: the template opened the block, the model never does."""
    count = _count(["Let", " me", " think", "</think>", "Four", "."], in_thinking=True)

    assert count.tokens == 3
    assert not count.in_thinking


def test_a_reply_that_never_closes_its_thinking_is_all_reasoning() -> None:
    count = _count(["a", "b", "c", "d"], in_thinking=True)

    assert count.tokens == 4
    assert count.in_thinking


def test_a_marker_the_model_emits_opens_the_block() -> None:
    """The opening marker counts when the model emits it; the closing one does not."""
    count = _count(["<think>", "hm", "</think>", "Four"], in_thinking=False)

    assert count.tokens == 2


def test_a_block_opened_again_is_counted_again() -> None:
    count = _count(
        ["a", "</think>", "x", "<think>", "b", "</think>", "y"], in_thinking=True
    )

    assert count.tokens == 3


def test_a_reply_without_thinking_counts_nothing() -> None:
    count = _count(["Four", "."], in_thinking=False)

    assert count.tokens == 0


def test_marker_text_inside_a_longer_token_is_not_a_marker() -> None:
    """Only a token that is the marker itself changes the state."""
    count = _count(["see <think>", "Four"], in_thinking=False)

    assert count.tokens == 0


def test_a_tokenizer_without_markers_counts_nothing() -> None:
    count = ReasoningTokenCount(think_start=None, think_end=None)
    for text in ["<think>", "a", "</think>"]:
        count.add(text)

    assert count.tokens == 0
