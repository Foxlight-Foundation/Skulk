import os

from skulk.worker.engines.mlx.constants import (
    CONFIGURED_MAX_TOKENS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    MAX_TOKENS,
)


def test_default_max_output_tokens_uses_remaining_context_unless_overridden() -> None:
    """Omitted max_tokens defaults to remaining context (CONFIGURED_MAX_TOKENS is None)."""
    assert DEFAULT_MAX_OUTPUT_TOKENS == 32768

    if (
        "SKULK_MAX_OUTPUT_TOKENS" not in os.environ
        and "SKULK_MAX_TOKENS" not in os.environ
    ):
        assert CONFIGURED_MAX_TOKENS is None
        assert MAX_TOKENS == DEFAULT_MAX_OUTPUT_TOKENS
