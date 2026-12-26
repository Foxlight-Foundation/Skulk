"""A plain conversation format for models that ship none.

Base models are published without a chat template, and vLLM refuses every chat
request to a model that has none. Skulk serves chat only, so such a model would
load and then never answer.
"""

import json
from pathlib import Path
from typing import Final, cast

PLAIN_CHAT_STOP: Final = "\nUser:"
"""Ends a reply before a base model goes on to write the user's next turn."""

PLAIN_CHAT_TEMPLATE: Final = (
    "{{ bos_token or '' }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}Assistant: "
    "{% elif message['role'] == 'user' %}User: {% endif %}"
    "{{ message['content'] }}{{ '\\n\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}Assistant:{% endif %}"
)

_MAXIMUM_CONFIG_BYTES: Final = 64 * 1024 * 1024
# vLLM reads a template, or a whole tokenizer with its own format, from these.
_FORMAT_FILES: Final = (
    "chat_template.jinja",
    "chat_template.json",
    "additional_chat_templates",
    "processor_config.json",
    "tekken.json",
)


def _settings(path: Path) -> dict[str, object] | None:
    try:
        if path.stat().st_size > _MAXIMUM_CONFIG_BYTES:
            return None
        parsed = cast(object, json.loads(path.read_bytes()))
    except (OSError, ValueError, RecursionError):
        return None
    return cast(dict[str, object], parsed) if isinstance(parsed, dict) else None


def needs_plain_chat(model_dir: Path) -> bool:
    """Whether a model's files clearly carry no conversation format.

    Anything that could supply one, or that cannot be read, answers ``False``
    and leaves the model exactly as vLLM would serve it.

    Args:
        model_dir: Folder vLLM loads the model from.

    Returns:
        ``True`` only for a text model whose tokenizer settings are readable and
        name no template, no custom tokenizer code and no other format file.
    """
    if any((model_dir / name).exists() for name in _FORMAT_FILES):
        return False
    # Mistral's own tokenizer files make vLLM apply Mistral's own chat format.
    if any(model_dir.glob("tokenizer.model.v*")):
        return False
    tokenizer = _settings(model_dir / "tokenizer_config.json")
    model = _settings(model_dir / "config.json")
    if tokenizer is None or model is None:
        return False
    if tokenizer.get("chat_template") or tokenizer.get("auto_map"):
        return False
    # vLLM keeps its own formats for several vision model families.
    return "vision_config" not in model


def with_plain_chat_stop(stop: str | list[str] | None) -> list[str]:
    """Add the plain format's end marker to a request's own stop strings."""
    own = [stop] if isinstance(stop, str) else list(stop or ())
    return own if PLAIN_CHAT_STOP in own else [*own, PLAIN_CHAT_STOP]
