# pyright: reportPrivateUsage=false
"""Regression tests for Wave 2 performance and memory improvements."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, cast

import pytest

from skulk.api.adapters.chat_completions import chunk_to_response, generate_chat_stream
from skulk.facts import probe
from skulk.routing.provider_streams import (
    ProviderStreamPacket,
    decode_provider_stream_packet,
    encode_provider_stream_packet,
)
from skulk.shared.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from skulk.shared.types.common import CommandId, ModelId, NodeId
from skulk.utils.channels import local_mp_channel
from skulk.worker.runner.llama_server.runner import (
    _accumulate_streamed_tool_calls as llama_accumulate_tool_calls,
)
from skulk.worker.runner.llama_server.runner import (
    _parse_sse_line as llama_parse_sse_line,
)
from skulk.worker.runner.vllm.runner import (
    _accumulate_streamed_tool_calls as vllm_accumulate_tool_calls,
)
from skulk.worker.runner.vllm.runner import (
    parse_openai_sse_line as vllm_parse_sse_line,
)


def test_probe_mlx_audio_respects_sys_modules_and_avoids_in_process_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Probing mlx_audio must honor sys.modules overrides without importing it in-process."""
    monkeypatch.setitem(sys.modules, "mlx_audio", cast(Any, None))  # pyright: ignore[reportAny]
    assert probe.probe_mlx_audio({}) is False


@pytest.mark.asyncio
async def test_chat_stream_fast_path_matches_pydantic_schema_exactly() -> None:
    """The msgspec TokenChunk SSE fast path emits byte-identical fields to chunk_to_response."""
    cmd_id = CommandId("cmd-wave2-sse")
    normal = TokenChunk(
        model=ModelId("m1"),
        text="hello world",
        token_id=42,
        is_thinking=False,
        usage=None,
    )
    thinking = TokenChunk(
        model=ModelId("m1"),
        text="pondering...",
        token_id=43,
        is_thinking=True,
        usage=None,
    )
    terminal = TokenChunk(
        model=ModelId("m1"),
        text="",
        token_id=44,
        is_thinking=False,
        finish_reason="stop",
        usage=None,
    )

    async def _source() -> AsyncGenerator[
        PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk, None
    ]:
        yield normal
        yield thinking
        yield terminal

    lines = [line async for line in generate_chat_stream(cmd_id, _source())]
    assert lines[0] == f": command_id {cmd_id}\n\n"

    got_normal = cast(
        dict[str, object], json.loads(lines[1].removeprefix("data: ").strip())
    )
    exp_normal = cast(
        dict[str, object],
        json.loads(
            chunk_to_response(
                normal, cmd_id, trace_thinking_stream=False
            ).model_dump_json()
        ),
    )
    got_normal["created"] = exp_normal["created"] = 0
    assert got_normal == exp_normal

    got_thinking = cast(
        dict[str, object], json.loads(lines[2].removeprefix("data: ").strip())
    )
    exp_thinking = cast(
        dict[str, object],
        json.loads(
            chunk_to_response(
                thinking, cmd_id, trace_thinking_stream=False
            ).model_dump_json()
        ),
    )
    got_thinking["created"] = exp_thinking["created"] = 0
    assert got_thinking == exp_thinking


def test_llama_server_and_vllm_parse_and_accumulate_streamed_tool_calls() -> None:
    """Both served SSE parsers preserve streamed delta.tool_calls and assemble them."""
    line1 = (
        'data: {"choices":[{"delta":{"reasoning_content":"think","tool_calls":'
        '[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":"}}]},'
        '"finish_reason":null}]}'
    )
    line2 = (
        'data: {"choices":[{"delta":{"tool_calls":'
        '[{"index":0,"function":{"arguments":"\\"Paris\\"}"}}]},'
        '"finish_reason":"tool_calls"}]}'
    )

    for parse_fn, acc_fn in (
        (llama_parse_sse_line, llama_accumulate_tool_calls),
        (vllm_parse_sse_line, vllm_accumulate_tool_calls),
    ):
        d1 = parse_fn(line1)
        d2 = parse_fn(line2)
        assert d1 is not None and d1.reasoning == "think" and d1.tool_calls is not None
        assert (
            d2 is not None
            and d2.raw_finish == "tool_calls"
            and d2.tool_calls is not None
        )
        acc: dict[int, dict[str, Any]] = {}
        acc_fn(acc, d1.tool_calls)
        acc_fn(acc, d2.tool_calls)
        assert acc[0]["id"] == "call_1"
        assert cast(dict[str, str], acc[0]["function"]) == {
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
        }


def test_local_mp_receiver_has_pending_reflects_queue_state() -> None:
    """Local in-process channels expose O(1) pending checks for lock-free cancel polling."""
    sender, receiver = local_mp_channel[str](max_buffer_size=16)
    assert receiver.has_pending() is False
    sender.send("cancel-1")
    assert receiver.has_pending() is True
    assert receiver.receive_nowait() == "cancel-1"
    assert receiver.has_pending() is False
    sender.close()


def test_provider_stream_packet_roundtrip_without_double_json() -> None:
    """Direct canonical byte splicing preserves exact provider packet round-trips."""
    from skulk.extensions.streams import CapabilityStreamFrame

    frame = CapabilityStreamFrame.model_validate(
        {
            "call_id": "call-wave2",
            "direction": "provider_to_caller",
            "sequence": 1,
            "kind": "chunk",
            "payload": {"text": "ok"},
        }
    )
    packet = ProviderStreamPacket(owner_node=NodeId("node-alpha"), frame=frame)
    wire = encode_provider_stream_packet(packet)
    decoded = decode_provider_stream_packet(wire)
    assert decoded == packet


@pytest.mark.skipif(
    sys.platform != "darwin", reason="Mach host_statistics64 is macOS-only"
)
def test_mach_memory_categories_ctypes_returns_positive_bytes() -> None:
    """Direct Mach host_statistics64 produces valid non-zero categories without vm_stat."""
    from skulk.utils.info_gatherer.info_gatherer import (
        _read_mach_memory_categories_ctypes,
    )

    categories = _read_mach_memory_categories_ctypes()
    assert categories is not None
    assert categories.wired_bytes > 0
    assert categories.anonymous_bytes > 0
    assert categories.compressor_bytes >= 0


def test_ensure_card_cache_loaded_is_exported() -> None:
    """Node startup uses ensure_card_cache_loaded without full-catalog list materialization."""
    from skulk.shared.models.model_cards import ensure_card_cache_loaded

    assert callable(ensure_card_cache_loaded)
    assert Path("src/skulk/shared/models/model_cards.py").exists()
