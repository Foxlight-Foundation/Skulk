"""Stop sequence detection shared by every MLX generation path."""

from collections.abc import Sequence
from typing import final

from skulk.shared.types.worker.runner_response import GenerationResponse


@final
class StopSequenceFilter:
    """Withhold text that may turn out to be the start of a stop sequence.

    A stop sequence usually spans several tokens. Its first tokens look like
    ordinary text when they arrive, so sending them at once leaks part of the
    sequence into the reply. Whole responses are held back only while their
    text could still begin a stop sequence, and are released unchanged and in
    order once it cannot: later parsers compare the text of single tokens, so
    responses are never merged.

    Use per request: call :meth:`matches` with the text of each new token, then
    :meth:`release` with the response built from it.
    """

    def __init__(self, stop: str | Sequence[str] | None) -> None:
        """Watch for ``stop``; an empty sequence can match nothing and is ignored."""
        given = [stop] if isinstance(stop, str) else (stop or [])
        self._stops = tuple(sequence for sequence in given if sequence)
        self._held: list[GenerationResponse] = []
        self._cut: int | None = None

    def matches(self, text: str) -> bool:
        """Whether ``text``, after the text held back, completes a stop sequence."""
        if not self._stops:
            return False
        pending = "".join(response.text for response in self._held) + text
        found = [
            index for stop in self._stops if (index := pending.find(stop)) >= 0
        ]
        self._cut = min(found, default=None)
        return self._cut is not None

    def release(self, response: GenerationResponse) -> list[GenerationResponse]:
        """Accept the response for the text just matched; return what may be sent.

        Args:
            response: The response carrying that text untrimmed.

        Returns:
            Responses in generation order. After a match, text from the stop
            sequence on is removed and responses left without any are dropped,
            except the last one, which carries the finish reason and usage. A
            response with a finish reason releases everything held back.
        """
        pending = [*self._held, response]
        self._held = []
        if self._cut is not None:
            cut, self._cut = self._cut, None
            return _trimmed(pending, cut)
        if response.finish_reason is not None or not self._stops:
            return pending
        text = "".join(item.text for item in pending)
        safe = len(text) - self._possible_start(text)
        released: list[GenerationResponse] = []
        position = 0
        for index, item in enumerate(pending):
            position += len(item.text)
            if position > safe:
                self._held = pending[index:]
                break
            released.append(item)
        return released

    def _possible_start(self, text: str) -> int:
        """Length of the longest end of ``text`` that begins a stop sequence."""
        return max(
            (
                length
                for stop in self._stops
                for length in range(1, min(len(stop) - 1, len(text)) + 1)
                if text.endswith(stop[:length])
            ),
            default=0,
        )


def _trimmed(pending: list[GenerationResponse], cut: int) -> list[GenerationResponse]:
    kept: list[GenerationResponse] = []
    start = 0
    for item in pending:
        end = start + len(item.text)
        if end <= cut:
            kept.append(item)
        elif start < cut or item is pending[-1]:
            kept.append(
                item.model_copy(
                    update={"text": item.text[: max(0, cut - start)], "text_cut": True}
                )
            )
        start = end
    return kept
