"""Models published without a chat format still chat through vLLM."""

import json
from pathlib import Path

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from skulk.worker.runner.vllm.plain_chat import (
    PLAIN_CHAT_STOP,
    PLAIN_CHAT_TEMPLATE,
    needs_plain_chat,
    with_plain_chat_stop,
)


def _model(
    folder: Path,
    tokenizer: dict[str, object] | None = None,
    config: dict[str, object] | None = None,
) -> Path:
    (folder / "tokenizer_config.json").write_text(json.dumps(tokenizer or {}))
    (folder / "config.json").write_text(
        json.dumps(config or {"model_type": "mistral"})
    )
    return folder


def test_a_base_model_without_a_format_gets_the_plain_one(tmp_path: Path) -> None:
    assert needs_plain_chat(_model(tmp_path, {"bos_token": "<s>"}))


@pytest.mark.parametrize(
    "name",
    [
        "chat_template.jinja",
        "chat_template.json",
        "additional_chat_templates",
        "processor_config.json",
        "tekken.json",
        "tokenizer.model.v3",
    ],
)
def test_a_file_that_may_carry_a_format_is_left_to_vllm(
    tmp_path: Path, name: str
) -> None:
    (_model(tmp_path) / name).write_text("{}")
    assert not needs_plain_chat(tmp_path)


def test_a_model_with_its_own_format_is_unchanged(tmp_path: Path) -> None:
    formats: list[dict[str, object]] = [
        {"chat_template": "{{ messages }}"},
        {"chat_template": [{"name": "default", "template": "{{ messages }}"}]},
        {"auto_map": {"AutoTokenizer": ["tokenization.Custom", None]}},
    ]
    for tokenizer in formats:
        assert not needs_plain_chat(_model(tmp_path, tokenizer))
    assert not needs_plain_chat(_model(tmp_path, config={"vision_config": {}}))


def test_unreadable_settings_are_left_to_vllm(tmp_path: Path) -> None:
    assert not needs_plain_chat(tmp_path)
    _model(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text("[1, 2")
    assert not needs_plain_chat(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text("[]")
    assert not needs_plain_chat(tmp_path)


def test_the_plain_format_renders_a_conversation() -> None:
    template = ImmutableSandboxedEnvironment().from_string(PLAIN_CHAT_TEMPLATE)
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": "Capital of France?"},
    ]
    conversation = (
        "Be brief.\n\nUser: Hi\n\nAssistant: Hello.\n\nUser: Capital of France?\n\n"
    )
    assert (
        template.render(messages=messages, bos_token="<s>", add_generation_prompt=True)
        == "<s>" + conversation + "Assistant:"
    )
    assert template.render(messages=messages) == conversation


def test_the_end_marker_joins_the_requests_own_stops() -> None:
    assert with_plain_chat_stop(None) == [PLAIN_CHAT_STOP]
    assert with_plain_chat_stop("END") == ["END", PLAIN_CHAT_STOP]
    assert with_plain_chat_stop([PLAIN_CHAT_STOP]) == [PLAIN_CHAT_STOP]
