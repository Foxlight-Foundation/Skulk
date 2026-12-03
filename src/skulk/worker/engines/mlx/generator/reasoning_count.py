"""Counting the generated tokens that fall inside a thinking block."""

from dataclasses import dataclass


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

    The opening marker counts when the model emits it; the closing marker does
    not. A tokenizer without markers never counts anything.

    Attributes:
        think_start: Text of the opening marker token, or ``None``.
        think_end: Text of the closing marker token, or ``None``.
        in_thinking: Whether the next token falls inside a thinking block.
        tokens: Reasoning tokens counted so far.
    """

    think_start: str | None
    think_end: str | None
    in_thinking: bool = False
    tokens: int = 0

    def add(self, text: str) -> None:
        """Account for one generated token.

        Args:
            text: The detokenized text of the token.
        """
        if self.think_start is not None and text == self.think_start:
            self.in_thinking = True
        elif self.think_end is not None and text == self.think_end:
            self.in_thinking = False
        if self.in_thinking:
            self.tokens += 1
