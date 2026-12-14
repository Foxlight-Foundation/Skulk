"""The count of generated tokens inside a thinking block."""

from typing import cast

from mlx_lm.tokenizer_utils import TokenizerWrapper

from skulk.worker.engines.mlx.generator.reasoning_count import ReasoningTokenCount

OPEN, CLOSE = 7, 8
"""Token IDs of the opening and closing thinking markers in these tests."""


def _count(tokens: list[int], *, in_thinking: bool) -> ReasoningTokenCount:
    count = ReasoningTokenCount(
        think_start_id=OPEN, think_end_id=CLOSE, in_thinking=in_thinking
    )
    for token in tokens:
        count.add(token)
    return count


def test_a_prompt_that_opens_thinking_counts_from_the_first_token() -> None:
    """The watched case: the template opened the block, the model never does."""
    count = _count([1, 2, 3, CLOSE, 4, 5], in_thinking=True)

    assert count.tokens == 3
    assert not count.in_thinking


def test_a_reply_that_never_closes_its_thinking_is_all_reasoning() -> None:
    count = _count([1, 2, 3, 4], in_thinking=True)

    assert count.tokens == 4
    assert count.in_thinking


def test_a_marker_the_model_emits_opens_the_block() -> None:
    """The opening marker counts when the model emits it; the closing one does not."""
    count = _count([OPEN, 1, CLOSE, 2], in_thinking=False)

    assert count.tokens == 2


def test_a_block_opened_again_is_counted_again() -> None:
    count = _count([1, CLOSE, 2, OPEN, 3, CLOSE, 4], in_thinking=True)

    assert count.tokens == 3


def test_a_reply_without_thinking_counts_nothing() -> None:
    count = _count([1, 2], in_thinking=False)

    assert count.tokens == 0


def test_without_marker_ids_nothing_is_counted() -> None:
    count = ReasoningTokenCount(think_start_id=None, think_end_id=None)
    for token in [OPEN, 1, CLOSE]:
        count.add(token)

    assert count.tokens == 0


class _Tokenizer:
    """The four tokenizer members the count reads."""

    def __init__(
        self,
        *,
        has_thinking: bool = True,
        start: int | None = OPEN,
        end: int | None = CLOSE,
        multi_token: bool = False,
    ) -> None:
        self.has_thinking = has_thinking
        self._start = start
        self._end = end
        self._multi_token = multi_token

    @property
    def think_start_id(self) -> int | None:
        if self._multi_token:
            raise ValueError("The start thinking sequence is more than 1 token")
        return self._start

    @property
    def think_end_id(self) -> int | None:
        return self._end


def _for(tokenizer: _Tokenizer, *, starts_in_thinking: bool) -> ReasoningTokenCount:
    return ReasoningTokenCount.for_tokenizer(
        cast(TokenizerWrapper, cast(object, tokenizer)),
        starts_in_thinking=starts_in_thinking,
    )


def test_a_tokenizer_with_markers_starts_where_the_prompt_left() -> None:
    opened = _for(_Tokenizer(), starts_in_thinking=True)
    closed = _for(_Tokenizer(), starts_in_thinking=False)

    assert (opened.think_start_id, opened.think_end_id) == (OPEN, CLOSE)
    assert opened.in_thinking
    assert not closed.in_thinking


def test_a_tokenizer_that_cannot_show_the_end_of_a_block_counts_nothing() -> None:
    """An open block whose end cannot be seen would count the whole reply."""
    for tokenizer in (
        _Tokenizer(has_thinking=False),
        _Tokenizer(multi_token=True),
        _Tokenizer(end=None),
        _Tokenizer(start=None),
    ):
        count = _for(tokenizer, starts_in_thinking=True)
        for token in [1, 2, CLOSE, 3]:
            count.add(token)

        assert not count.in_thinking
        assert count.tokens == 0
