"""Counting the generated tokens that fall inside a thinking block."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    from mlx_lm.tokenizer_utils import TokenizerWrapper


@dataclass
class ReasoningTokenCount:
    """Running count of generated tokens inside a thinking block.

    A reasoning chat template can open the thinking block in the prompt
    itself, so the model never emits the opening marker and its first token is
    already reasoning. ``in_thinking`` therefore starts in the state the
    prompt left (``detect_thinking_prompt_suffix``), the same rule the output
    parser follows when it routes text to ``reasoning_content``. Starting
    closed, as this count once did, reported zero reasoning tokens for every
    such model.

    Markers are recognized by token ID, never by a token's streamed text: a
    streaming detokenizer holds some tokens back (a lone space, an incomplete
    multi-byte character) and delivers them joined to the next one, so the
    closing marker can arrive as ``" </think>"`` and a text comparison misses
    it.

    The opening marker counts when the model emits it; the closing marker does
    not. Without both marker IDs nothing is counted.

    Attributes:
        think_start_id: Token ID of the opening marker, or ``None``.
        think_end_id: Token ID of the closing marker, or ``None``.
        in_thinking: Whether the next token falls inside a thinking block.
        tokens: Reasoning tokens counted so far.
    """

    think_start_id: int | None
    think_end_id: int | None
    in_thinking: bool = False
    tokens: int = 0

    @classmethod
    def for_tokenizer(
        cls, tokenizer: "TokenizerWrapper", *, starts_in_thinking: bool
    ) -> Self:
        """Build the count for one generation.

        Args:
            tokenizer: The model's tokenizer.
            starts_in_thinking: Whether the prompt left a thinking block open.

        Returns:
            A count that follows the tokenizer's markers. A tokenizer without
            thinking markers, or whose markers span several tokens, gets a
            count that stays at zero: the end of a block could not be seen,
            so an open block would count the whole reply.
        """
        start_id: int | None = None
        end_id: int | None = None
        if tokenizer.has_thinking:
            try:
                start_id = cast("int | None", tokenizer.think_start_id)
                end_id = cast("int | None", tokenizer.think_end_id)
            except ValueError:
                # mlx-lm raises when a marker is more than one token.
                start_id = end_id = None
        if start_id is None or end_id is None:
            return cls(think_start_id=None, think_end_id=None)
        return cls(
            think_start_id=start_id,
            think_end_id=end_id,
            in_thinking=starts_in_thinking,
        )

    def add(self, token: int) -> None:
        """Account for one generated token.

        Args:
            token: The ID of the generated token.
        """
        if self.think_start_id is None or self.think_end_id is None:
            return
        if token == self.think_start_id:
            self.in_thinking = True
        elif token == self.think_end_id:
            self.in_thinking = False
        if self.in_thinking:
            self.tokens += 1
