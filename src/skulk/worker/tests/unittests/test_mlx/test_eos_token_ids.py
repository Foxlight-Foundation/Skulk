"""Pure-mapping tests for ``get_eos_token_ids_for_model``.

These assert the per-model EOS overrides without loading or downloading any
tokenizer, so they run in normal CI. They deliberately live in their own module
(no ``pytestmark = pytest.mark.slow``) because the tokenizer tests in
``test_tokenizers.py`` are marked slow and CI runs ``pytest -m "not slow"`` — a
regression test placed there would be silently deselected and protect nothing.
"""

import json
from pathlib import Path

import pytest

from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.memory import Memory
from skulk.worker.engines.mlx import utils_mlx
from skulk.worker.engines.mlx.utils_mlx import (
    get_eos_token_ids_for_model,
    publisher_eos_token_ids,
)


def test_moonlight_eos_includes_im_end() -> None:
    """Moonlight must stop on <|im_end|> (163586), not just its [EOS] (163585).

    Moonlight's tokenizer eos_token is [EOS] but its chat template ends assistant
    turns with <|im_end|>. Without 163586 in the eos set the turn token leaks into
    output and generation runs past the turn boundary (Skulk #304).
    """
    eos = get_eos_token_ids_for_model(
        ModelId("mlx-community/Moonlight-16B-A3B-Instruct-4-bit")
    )
    assert eos is not None, "Moonlight should have explicit eos token ids"
    assert 163586 in eos, "Moonlight eos must include <|im_end|> (163586)"
    assert 163585 in eos, "Moonlight eos should retain [EOS] (163585)"


def test_known_family_eos_overrides() -> None:
    """The other explicit-EOS families keep their documented token ids."""
    assert get_eos_token_ids_for_model(ModelId("moonshotai/Kimi-K2-Instruct")) == [
        163586
    ]
    assert get_eos_token_ids_for_model(ModelId("mlx-community/gpt-oss-20b-MXFP4-Q8")) == [
        200002,
        200012,
    ]
    assert get_eos_token_ids_for_model(ModelId("mlx-community/Qwen3.5-27B-4bit")) == [
        248046,
        248044,
    ]


def test_unknown_model_uses_tokenizer_config() -> None:
    """Models without an explicit override return None (use tokenizer config)."""
    assert (
        get_eos_token_ids_for_model(ModelId("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"))
        is None
    )


class _GemmaTokenizer:
    """Just enough of a tokenizer for the stop-set helper."""

    unk_token_id = 3

    def __init__(self, vocabulary: dict[str, int], eos: list[int]) -> None:
        self.vocabulary = vocabulary
        self.eos_token_ids = eos

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocabulary.get(token, self.unk_token_id)


def test_gemma4_stops_on_its_tool_hand_off() -> None:
    """Gemma 4 ends a tool-calling turn with <|tool_response>, not in content.

    Google's generation_config lists it as a stop token (eos [1, 106, 50]);
    without it the marker leaked into the reply after every tool call.
    """
    from typing import cast

    from mlx_lm.tokenizer_utils import TokenizerWrapper

    from skulk.worker.engines.mlx.utils_mlx import stop_on_gemma4_tool_handoff

    tokenizer = _GemmaTokenizer({"<|tool_response>": 50}, [1, 106])
    stop_on_gemma4_tool_handoff(cast(TokenizerWrapper, cast(object, tokenizer)))
    assert tokenizer.eos_token_ids == [1, 106, 50]
    # Applying it again changes nothing.
    stop_on_gemma4_tool_handoff(cast(TokenizerWrapper, cast(object, tokenizer)))
    assert tokenizer.eos_token_ids == [1, 106, 50]
    # A conversion without the token keeps its stop set.
    plain = _GemmaTokenizer({}, [1, 106])
    stop_on_gemma4_tool_handoff(cast(TokenizerWrapper, cast(object, plain)))
    assert plain.eos_token_ids == [1, 106]


@pytest.mark.parametrize(
    ("generation", "config", "expected"),
    [
        ({"eos_token_id": [1, 106, 50]}, {"eos_token_id": 1}, [1, 106, 50]),
        ({"eos_token_id": 7}, {}, [7]),
        ({"temperature": 1.0}, {"eos_token_id": [2, 11]}, [2, 11]),
        (None, {"text_config": {"eos_token_id": 9}}, [9]),
        ({"eos_token_id": None}, {"eos_token_id": [True, "x"]}, []),
        (None, None, []),
    ],
)
def test_publisher_stop_list_is_read_from_the_model_files(
    tmp_path: Path,
    generation: dict[str, object] | None,
    config: dict[str, object] | None,
    expected: list[int],
) -> None:
    """The generation settings win, then the model settings, then the text part."""
    if generation is not None:
        (tmp_path / "generation_config.json").write_text(json.dumps(generation))
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))

    assert publisher_eos_token_ids(tmp_path) == expected


def test_unreadable_settings_leave_the_tokenizer_alone(tmp_path: Path) -> None:
    """A damaged settings file never stops a model from loading here."""
    (tmp_path / "generation_config.json").write_text("{")
    (tmp_path / "config.json").write_text("[]")

    assert publisher_eos_token_ids(tmp_path) == []


@pytest.mark.parametrize(
    ("model_id", "listed", "expected"),
    [
        # A Gemma 4 model whose name does not say so.
        ("mlx-community/Bolt-E4B-4bit", [1, 106, 50], {1, 106, 50}),
        # The name table holds the ids of GLM-4.7-Flash, a different vocabulary.
        (
            "mlx-community/GLM-4.7-4bit",
            [151329, 151336, 151338],
            {151329, 151336, 151338, 154820, 154827, 154829},
        ),
        ("mlx-community/Plain-4bit", None, None),
    ],
)
def test_loading_a_tokenizer_passes_on_the_publisher_stop_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    listed: list[int] | None,
    expected: set[int] | None,
) -> None:
    """The stop list must reach the tokenizer, whatever the model is called."""

    class LoadedError(Exception):
        """Ends the load once the stop list has been seen."""

    seen: list[list[int] | None] = []

    def loader(
        _path: Path,
        *,
        tokenizer_config_extra: dict[str, object],
        eos_token_ids: list[int] | None,
    ) -> object:
        del tokenizer_config_extra
        seen.append(eos_token_ids)
        raise LoadedError

    if listed is not None:
        (tmp_path / "generation_config.json").write_text(
            json.dumps({"eos_token_id": listed})
        )
    monkeypatch.setattr(utils_mlx, "load_tokenizer", loader)
    card = ModelCard(
        model_id=ModelId(model_id),
        storage_size=Memory.from_bytes(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    with pytest.raises(LoadedError):
        utils_mlx.load_tokenizer_for_model_id(card.model_id, tmp_path, model_card=card)

    assert [None if ids is None else set(ids) for ids in seen] == [expected]
