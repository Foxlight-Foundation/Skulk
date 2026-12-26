"""Stop sequences spanning tokens never leak their beginning into a reply."""

import itertools

import pytest

from skulk.shared.types.worker.runner_response import GenerationResponse
from skulk.worker.engines.mlx.generator.stop_sequences import StopSequenceFilter


def _run(
    stop: str | list[str] | None, texts: list[str]
) -> tuple[list[GenerationResponse], bool]:
    """Feed tokens as a generator does: end on a match or on the last token."""
    stop_filter = StopSequenceFilter(stop)
    sent: list[GenerationResponse] = []
    for index, text in enumerate(texts):
        matched = stop_filter.matches(text)
        finished = matched or index == len(texts) - 1
        sent.extend(
            stop_filter.release(
                GenerationResponse(
                    text=text,
                    token=index,
                    finish_reason="stop" if finished else None,
                    usage=None,
                )
            )
        )
        if matched:
            return sent, True
    return sent, False


@pytest.mark.parametrize(
    ("stop", "texts", "reply", "matched"),
    [
        ("dragonfruit", ["cherry", " dragon", "fruit", " fig"], "cherry ", True),
        ("dragonfruit", ["cherry", " dragon", "fly", " fig"], "cherry dragonfly fig", False),
        ("dragonfruit", ["cherry", " dragon"], "cherry dragon", False),
        # The start of one false match overlaps the start of the real one.
        ("aab", ["a", "a", "a", "b"], "a", True),
        # The earliest match wins, whatever the order the sequences came in.
        (["end", "th"], ["wi", "th the end"], "wi", True),
        (["\n\n", "User:"], ["Hi", "\n", "User", ":"], "Hi\n", True),
        ("", ["a", "b"], "ab", False),
        (None, ["a", "b"], "ab", False),
    ],
)
def test_the_reply_ends_where_the_stop_sequence_begins(
    stop: str | list[str] | None, texts: list[str], reply: str, matched: bool
) -> None:
    sent, stopped = _run(stop, texts)
    assert ("".join(response.text for response in sent), stopped) == (reply, matched)
    assert [response.finish_reason for response in sent[:-1]] == [None] * (
        len(sent) - 1
    )
    assert sent[-1].finish_reason == "stop"


def test_the_result_does_not_depend_on_how_text_splits_into_tokens() -> None:
    text = "one two STOP three"
    for cuts in itertools.combinations(range(1, len(text)), 3):
        edges = [0, *cuts, len(text)]
        parts = [text[a:b] for a, b in itertools.pairwise(edges)]
        sent, matched = _run("STOP", parts)
        assert matched
        assert "".join(response.text for response in sent) == "one two "


def test_responses_without_a_match_pass_unchanged_and_unmerged() -> None:
    """Later parsers compare the text of single tokens."""
    texts = ["<", "think", ">", "", "S", "T", "x"]
    sent, _ = _run("STOP", texts)
    assert [response.text for response in sent] == texts
    assert [response.token for response in sent] == list(range(len(texts)))


def test_ordinary_text_is_not_delayed() -> None:
    stop_filter = StopSequenceFilter("STOP")
    assert not stop_filter.matches("hello")
    response = GenerationResponse(text="hello", token=1, usage=None)
    assert stop_filter.release(response) == [response]
