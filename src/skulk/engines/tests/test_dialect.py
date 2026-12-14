"""Engine-package chat dialect v1 and v2 rules, request building, and SSE/JSON parsing."""

from __future__ import annotations

import base64
import json
from typing import Any, cast

import pytest

from skulk.engines.descriptor import CHAT_OPERATION_FEATURES, parse_engine_descriptor
from skulk.engines.dialect import (
    V1_CHAT_OPERATION_FEATURES,
    DialectStreamError,
    DialectStreamParser,
    chat_request_body,
    dialect_usage,
    engine_package_refusal,
    image_data_uri,
    instance_supports_text_request,
    negotiated_chat_features,
    negotiated_chat_parallel_streams,
    parse_chat_completion_response,
    parse_sse_chunk,
    resolve_instance_chat_features,
    served_only_by_engine_packages,
    unsupported_request_reason,
)
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.provisioning.tests.engine_package_fixtures import engine_descriptor_v2
from skulk.shared.constants import CONTEXT_LENGTH_EXCEEDED_PREFIX
from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.types.chunks import TokenChunk, ToolCallChunk
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.engine_packages import NodeEnginePackage
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId, MlxRingInstance
from skulk.shared.types.worker.runners import RunnerId, ShardAssignments
from skulk.shared.types.worker.shards import PipelineShardMetadata

_MODEL = ModelId("org/chat")
_BUILD_V1 = "1" * 64
_BUILD_V2 = "2" * 64
_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {"name": "get_time", "parameters": {"type": "object"}},
}
_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode("ascii")
_JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 16).decode("ascii")


def _params(**fields: object) -> TextGenerationTaskParams:
    return TextGenerationTaskParams.model_validate(
        {
            "model": _MODEL,
            "input": [InputMessage(role="user", content="hello")],
            **fields,
        }
    )


def _instance(
    name: str,
    backend: str | None,
    *,
    build: str | None = None,
    chat_features: tuple[str, ...] | None = None,
) -> MlxRingInstance:
    """Build a single-rank instance whose shard is stamped with ``backend``."""
    card = ModelCard(
        model_id=_MODEL,
        storage_size=Memory.from_bytes(1024),
        n_layers=1,
        hidden_size=16,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    runner = RunnerId(name)
    return MlxRingInstance(
        instance_id=InstanceId(name),
        shard_assignments=ShardAssignments(
            model_id=_MODEL,
            node_to_runner={NodeId(name): runner},
            runner_to_shard={
                runner: PipelineShardMetadata(
                    model_card=card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend=backend,
                    resolved_engine_build=build,
                    engine_chat_features=chat_features,
                )
            },
        ),
        hosts_by_node={NodeId(name): []},
        ephemeral_port=52416,
    )


def _descriptor_doc(
    features: list[str],
    *,
    interface_version: int = 2,
    max_parallel_streams: int | None = 4,
    required_features: list[str] | None = None,
) -> dict[str, Any]:
    doc = engine_descriptor_v2()
    chat_op: dict[str, Any] = {
        "interface_version": interface_version,
        "features": features,
        "required_features": ["text"] if required_features is None else required_features,
    }
    if max_parallel_streams is not None:
        chat_op["max_parallel_streams"] = max_parallel_streams
    doc["operations"] = {"chat": chat_op}
    return doc


def _node_resources(
    node_name: str,
    *,
    backend: str = "tensorfold-rocm",
    build: str = _BUILD_V2,
    descriptor: dict[str, Any] | None = None,
) -> dict[NodeId, NodeResources]:
    return {
        NodeId(node_name): NodeResources(
            backends=frozenset([backend]),
            engine_packages=(
                NodeEnginePackage(
                    engine_id="foxlight.tensorfold",
                    lane="rocm",
                    backend_tag=backend,
                    status="active",
                    build=build,
                    descriptor=descriptor,
                ),
            ),
        )
    }


@pytest.mark.parametrize(
    ("fields", "word"),
    [
        ({"tools": [_TOOL]}, "tool calls"),
        ({"tool_choice": "required"}, "tool calls"),
        ({"images": ["aGVsbG8="]}, "images"),
        ({"image_count": 1}, "images"),
        ({"total_input_chunks": 2}, "images"),
        ({"image_hashes": {0: "abc"}}, "images"),
        (
            {
                "chat_template_messages": [
                    {"role": "user", "content": [{"type": "image"}]}
                ]
            },
            "images",
        ),
        ({"logprobs": True}, "logprobs"),
        ({"top_logprobs": 3}, "logprobs"),
    ],
)
def test_each_request_kind_outside_the_dialect_is_named(
    fields: dict[str, object], word: str
) -> None:
    reason = unsupported_request_reason(_params(**fields))
    assert reason is not None and word in reason


def test_a_plain_text_request_is_inside_the_dialect() -> None:
    assert unsupported_request_reason(_params()) is None
    # Pure text still works even if only 'text' is declared (EX1).
    assert unsupported_request_reason(_params(), declared_features={"text"}) is None
    # tool_choice='none' with no tools is plain text.
    assert (
        unsupported_request_reason(
            _params(tool_choice="none"), declared_features={"text"}
        )
        is None
    )


def test_declared_v2_features_admit_only_requested_capabilities() -> None:
    """EX1: each Protocol 2 chat feature is admitted iff declared by the build."""
    tools_only = frozenset({"text", "usage", "tools"})
    assert (
        unsupported_request_reason(
            _params(tools=[_TOOL]), declared_features=tools_only
        )
        is None
    )
    assert (
        unsupported_request_reason(
            _params(images=[_PNG_B64]), declared_features=tools_only
        )
        is not None
    )
    assert (
        unsupported_request_reason(
            _params(logprobs=True), declared_features=tools_only
        )
        is not None
    )

    all_v2 = CHAT_OPERATION_FEATURES
    assert (
        unsupported_request_reason(
            _params(
                tools=[_TOOL],
                tool_choice="auto",
                images=[_PNG_B64],
                logprobs=True,
                top_logprobs=3,
            ),
            declared_features=all_v2,
        )
        is None
    )


def test_negotiated_chat_features_and_parallel_streams_respect_schema_and_protocol() -> (
    None
):
    assert negotiated_chat_features(None) == V1_CHAT_OPERATION_FEATURES
    assert negotiated_chat_parallel_streams(None) == 1

    # Schema 2 without multi_stream stays at 1 stream even when max_parallel_streams=4.
    single_doc = _descriptor_doc(
        ["text", "usage", "reasoning", "tools"], max_parallel_streams=4
    )
    single = parse_engine_descriptor(canonical_json(single_doc))
    assert negotiated_chat_features(single) == frozenset(
        {"text", "usage", "reasoning", "tools"}
    )
    assert negotiated_chat_parallel_streams(single) == 1

    # Schema 2 with multi_stream and max_parallel_streams=8 negotiates 8 (bounded by max_limit).
    multi_doc = _descriptor_doc(
        ["text", "usage", "reasoning", "tools", "images", "logprobs", "multi_stream"],
        max_parallel_streams=8,
    )
    assert negotiated_chat_features(multi_doc) == CHAT_OPERATION_FEATURES
    assert negotiated_chat_parallel_streams(multi_doc) == 8
    assert negotiated_chat_parallel_streams(multi_doc, max_limit=3) == 3

    # Interface version 1 stays bounded to v1 features and 1 stream.
    v1_iface_doc = _descriptor_doc(
        ["text", "usage", "tools", "multi_stream"],
        interface_version=1,
        max_parallel_streams=4,
    )
    assert negotiated_chat_features(v1_iface_doc) == frozenset({"text", "usage"})
    assert negotiated_chat_parallel_streams(v1_iface_doc) == 1


@pytest.mark.parametrize(
    ("backends", "only_packages"),
    [
        ([], False),
        (["tensorfold-rocm"], True),
        (["tensorfold-rocm", "tensorfold-cuda"], True),
        (["mlx-metal"], False),
        (["llama_server-vulkan"], False),
        (["tensorfold-rocm", "mlx-metal"], False),
        ([None], False),
    ],
)
def test_only_instances_wholly_on_packages_count(
    backends: list[str | None], only_packages: bool
) -> None:
    instances = [_instance(f"i{n}", backend) for n, backend in enumerate(backends)]
    assert served_only_by_engine_packages(instances) is only_packages


def test_a_refusal_needs_both_an_unsupported_request_and_only_packages() -> None:
    package = [_instance("package", "tensorfold-rocm")]
    built_in = [_instance("built-in", "mlx-metal")]
    tools = _params(tools=[_TOOL])
    reason = engine_package_refusal(package, tools)
    assert reason is not None and "tool calls" in reason
    assert engine_package_refusal(package, _params()) is None
    assert engine_package_refusal(built_in, tools) is None
    assert engine_package_refusal(package + built_in, tools) is None
    assert engine_package_refusal([], tools) is None


def test_engine_package_refusal_reads_descriptor_features_from_node_resources() -> None:
    """EX1: API refusal checks each candidate package build's actual descriptor."""
    v2_inst = _instance("node-v2", "tensorfold-rocm", build=_BUILD_V2)
    v1_inst = _instance("node-v1", "tensorfold-rocm", build=_BUILD_V1)
    resources = {
        **_node_resources(
            "node-v2",
            build=_BUILD_V2,
            descriptor=_descriptor_doc(["text", "usage", "tools", "images"]),
        ),
        **_node_resources("node-v1", build=_BUILD_V1, descriptor=None),
    }

    tools_req = _params(tools=[_TOOL])
    images_req = _params(images=[_PNG_B64])
    logprobs_req = _params(logprobs=True, top_logprobs=2)

    assert engine_package_refusal([v2_inst], tools_req, node_resources=resources) is None
    assert (
        engine_package_refusal([v2_inst], images_req, node_resources=resources) is None
    )
    # Logprobs not declared on v2_inst -> refused early!
    lp_refusal = engine_package_refusal(
        [v2_inst], logprobs_req, node_resources=resources
    )
    assert lp_refusal is not None and "logprobs" in lp_refusal

    # Schema 1 instance refuses tools, images, and logprobs.
    assert (
        engine_package_refusal([v1_inst], tools_req, node_resources=resources)
        is not None
    )
    assert (
        engine_package_refusal([v1_inst], images_req, node_resources=resources)
        is not None
    )

    # If at least one candidate instance supports tools, do not refuse up front.
    assert (
        engine_package_refusal([v1_inst, v2_inst], tools_req, node_resources=resources)
        is None
    )

    # Build digest mismatch on the node falls back safely to v1 features.
    stale_inst = _instance("node-v2", "tensorfold-rocm", build="9" * 64)
    assert (
        engine_package_refusal([stale_inst], tools_req, node_resources=resources)
        is not None
    )

    # instance_supports_text_request matches the exact per-instance feature contract.
    built_in = _instance("built-in", "mlx-metal")
    assert instance_supports_text_request(built_in, tools_req, node_resources=resources)
    assert instance_supports_text_request(v2_inst, tools_req, node_resources=resources)
    assert not instance_supports_text_request(
        v1_inst, tools_req, node_resources=resources
    )
    assert not instance_supports_text_request(
        v2_inst, logprobs_req, node_resources=resources
    )


def test_stamped_engine_chat_features_survive_later_build_activation() -> None:
    """Running instance stamped for build A keeps build A's features after build B activates."""
    build_a = "a" * 64
    build_b = "b" * 64
    running_a = _instance(
        "node-lane",
        "tensorfold-rocm",
        build=build_a,
        chat_features=("images", "logprobs", "reasoning", "text", "tools", "usage"),
    )
    # Build B becomes active on the same lane with a text-only descriptor (or Schema 1 None).
    resources_after_activation = _node_resources(
        "node-lane",
        build=build_b,
        descriptor=_descriptor_doc(["text", "usage"]),
    )
    resolved = resolve_instance_chat_features(
        running_a, node_resources=resources_after_activation
    )
    assert resolved == frozenset(
        {"images", "logprobs", "reasoning", "text", "tools", "usage"}
    )
    assert (
        engine_package_refusal(
            [running_a],
            _params(tools=[_TOOL], images=[_PNG_B64], logprobs=True),
            node_resources=resources_after_activation,
        )
        is None
    )


def test_chat_request_body_omits_reasoning_effort_on_dialect_v1() -> None:
    """Protocol 1 / Dialect v1 payload stays frozen and omits top-level reasoning_effort."""
    params = _params(reasoning_effort="high", enable_thinking=True)

    v1_default = chat_request_body(params, _MODEL)
    v1_explicit = chat_request_body(
        params,
        _MODEL,
        declared_features=V1_CHAT_OPERATION_FEATURES,
        dialect_version=1,
    )
    assert "reasoning_effort" not in v1_default
    assert "reasoning_effort" not in v1_explicit
    assert v1_default["chat_template_kwargs"] == {"enable_thinking": True}

    v2_body = chat_request_body(
        params,
        _MODEL,
        declared_features=CHAT_OPERATION_FEATURES,
        dialect_version=2,
    )
    assert v2_body["reasoning_effort"] == "high"

    v2_no_reasoning = chat_request_body(
        params,
        _MODEL,
        declared_features=frozenset({"text", "usage"}),
        dialect_version=2,
    )
    assert "reasoning_effort" not in v2_no_reasoning


def test_chat_request_body_forwards_declared_v2_features_and_protects_v1() -> None:
    params = _params(
        tools=[_TOOL],
        tool_choice="required",
        parallel_tool_calls=False,
        logprobs=True,
        top_logprobs=4,
        enable_thinking=True,
        reasoning_effort="high",
        images=[_PNG_B64, _JPEG_B64],
        chat_template_messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these"},
                    {"type": "image"},
                    {"type": "image"},
                ],
            }
        ],
    )

    v2_body = chat_request_body(
        params,
        _MODEL,
        declared_features=CHAT_OPERATION_FEATURES,
        dialect_version=2,
    )
    assert v2_body["tools"] == [_TOOL]
    assert v2_body["tool_choice"] == "required"
    assert v2_body["parallel_tool_calls"] is False
    assert v2_body["logprobs"] is True
    assert v2_body["top_logprobs"] == 4
    assert v2_body["chat_template_kwargs"] == {"enable_thinking": True}
    assert v2_body["reasoning_effort"] == "high"
    messages = cast("list[dict[str, object]]", v2_body["messages"])
    content = cast("list[dict[str, object]]", messages[0]["content"])
    assert content[0] == {"type": "text", "text": "Compare these"}
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{_PNG_B64}"},
    }
    assert content[2] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{_JPEG_B64}"},
    }
    assert image_data_uri(_PNG_B64).startswith("data:image/png;base64,")
    assert image_data_uri(_JPEG_B64).startswith("data:image/jpeg;base64,")

    # Plain v1 declared_features omits tools, logprobs, and image splicing.
    v1_body = chat_request_body(_params(temperature=0.3), _MODEL)
    assert v1_body["temperature"] == 0.3
    assert "tools" not in v1_body
    assert "logprobs" not in v1_body
    assert "reasoning_effort" not in v1_body


def test_dialect_stream_parser_handles_tools_logprobs_reasoning_and_usage() -> None:
    parser = DialectStreamParser()
    lines = [
        "data: "
        + json.dumps(
            {
                "id": "chat-v2-1",
                "choices": [
                    {"index": 0, "delta": {"reasoning": "Check weather"}, "finish_reason": None}
                ],
            }
        ),
        "data: "
        + json.dumps(
            {
                "id": "chat-v2-1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_time", "arguments": '{"tz":'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        "data: "
        + json.dumps(
            {
                "id": "chat-v2-1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"UTC"}'}},
                                {
                                    "index": 1,
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": "{}"},
                                },
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        "data: "
        + json.dumps(
            {
                "id": "chat-v2-1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }
        ),
        "data: "
        + json.dumps(
            {
                "id": "chat-v2-1",
                "choices": [],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 14,
                    "total_tokens": 39,
                    "prompt_tokens_details": {"cached_tokens": 5},
                    "completion_tokens_details": {"reasoning_tokens": 4},
                },
            }
        ),
        "data: [DONE]",
    ]
    reasoning_parts: list[str] = []
    for line in lines:
        delta = parser.feed_line(line)
        assert delta is not None
        if delta.reasoning:
            reasoning_parts.append(delta.reasoning)

    assert parser.response_id == "chat-v2-1"
    assert reasoning_parts == ["Check weather"]
    usage = dialect_usage(parser.last_usage)
    assert usage is not None
    assert usage.prompt_tokens == 25
    assert usage.completion_tokens == 14
    assert usage.total_tokens == 39
    assert usage.prompt_tokens_details.cached_tokens == 5
    assert usage.completion_tokens_details.reasoning_tokens == 4

    terminal = parser.finalize(_MODEL, allow_tools=True, usage=usage)
    assert isinstance(terminal, ToolCallChunk)
    assert terminal.finish_reason == "tool_calls"
    assert [(tc.id, tc.name, tc.arguments) for tc in terminal.tool_calls] == [
        ("call_1", "get_time", '{"tz":"UTC"}'),
        ("call_2", "get_weather", "{}"),
    ]
    assert terminal.usage == usage


def test_dialect_stream_parser_extracts_logprobs_and_enforces_strict_termination() -> (
    None
):
    lp_line = "data: " + json.dumps(
        {
            "id": "chat-lp",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Yes"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "Yes",
                                "logprob": -0.05,
                                "bytes": [89, 101, 115],
                                "top_logprobs": [
                                    {"token": "Yes", "logprob": -0.05, "bytes": [89, 101, 115]},
                                    {"token": "No", "logprob": -3.1, "bytes": [78, 111]},
                                ],
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }
    )
    parsed = parse_sse_chunk(lp_line)
    assert parsed is not None
    assert parsed.content == "Yes"
    assert len(parsed.logprobs) == 1
    assert parsed.logprobs[0].logprob == pytest.approx(-0.05)
    assert parsed.logprobs[0].top_logprobs is not None
    assert [t.token for t in parsed.logprobs[0].top_logprobs] == ["Yes", "No"]

    # Missing [DONE] fails loudly.
    incomplete = DialectStreamParser()
    incomplete.feed_line(lp_line)
    incomplete.feed_line(
        'data: {"id": "chat-lp", "choices": [{"delta": {}, "finish_reason": "stop"}]}'
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        incomplete.finalize(_MODEL)

    # Stream error with context_length_exceeded raises DialectStreamError with sentinel.
    err_parser = DialectStreamParser()
    with pytest.raises(DialectStreamError) as exc_info:
        err_parser.feed_line(
            'data: {"id": "chat-err", "error": {"message": "too long", "code": "context_length_exceeded"}}'
        )
    assert exc_info.value.overflow is True
    assert CONTEXT_LENGTH_EXCEEDED_PREFIX in str(exc_info.value)

    # Truncated tool call (finish_reason='length') must NOT surface as ToolCallChunk.
    trunc = DialectStreamParser()
    trunc.feed_line(
        "data: "
        + json.dumps(
            {
                "id": "chat-trunc",
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_x",
                                    "function": {"name": "get_time", "arguments": '{"tz":'},
                                }
                            ]
                        },
                        "finish_reason": "length",
                    }
                ],
            }
        )
    )
    trunc.feed_line("data: [DONE]")
    terminal = trunc.finalize(_MODEL, allow_tools=True)
    assert isinstance(terminal, TokenChunk)
    assert terminal.finish_reason == "length"


def test_parse_chat_completion_response_handles_non_streamed_tools_and_reasoning() -> (
    None
):
    chunks, terminal, raw_usage = parse_chat_completion_response(
        {
            "id": "chat-json-1",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Need clock",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_9",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 6,
                "reasoning_tokens": 2,
            },
        },
        model_id=_MODEL,
        allow_tools=True,
    )
    assert raw_usage is not None
    assert len(chunks) == 1 and chunks[0].is_thinking and chunks[0].text == "Need clock"
    assert isinstance(terminal, ToolCallChunk)
    assert terminal.tool_calls[0].id == "call_9"
    assert terminal.tool_calls[0].name == "get_time"
    assert terminal.usage is not None
    assert terminal.usage.completion_tokens_details.reasoning_tokens == 2


def test_dialect_v2_gates_usage_and_reasoning_controls_by_declared_features() -> None:
    params = _params(enable_thinking=False, reasoning_effort="high")

    text_only_v2 = chat_request_body(
        params,
        _MODEL,
        declared_features=frozenset({"text"}),
        dialect_version=2,
    )
    assert "stream_options" not in text_only_v2
    assert "chat_template_kwargs" not in text_only_v2
    assert "reasoning_effort" not in text_only_v2

    usage_and_reasoning_v2 = chat_request_body(
        params,
        _MODEL,
        declared_features=frozenset({"text", "usage", "reasoning"}),
        dialect_version=2,
    )
    assert usage_and_reasoning_v2["stream_options"] == {"include_usage": True}
    assert usage_and_reasoning_v2["chat_template_kwargs"] == {"enable_thinking": False}
    assert usage_and_reasoning_v2["reasoning_effort"] == "high"

    frozen_v1 = chat_request_body(
        params,
        _MODEL,
        declared_features=V1_CHAT_OPERATION_FEATURES,
        dialect_version=1,
    )
    assert frozen_v1["stream_options"] == {"include_usage": True}
    assert frozen_v1["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in frozen_v1


def test_byte_fallback_logprobs_preserve_all_entries_and_bytes_through_chat_adapter() -> (
    None
):
    from skulk.api.adapters.chat_completions import chunk_to_response
    from skulk.shared.types.common import CommandId

    chunks, _, _ = parse_chat_completion_response(
        {
            "id": "chat-byte-lp",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "😀"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "<0xF0>",
                                "logprob": -0.1,
                                "bytes": [240],
                                "top_logprobs": [
                                    {"token": "<0xF0>", "logprob": -0.1, "bytes": [240]}
                                ],
                            },
                            {
                                "token": "<0x9F>",
                                "logprob": -0.2,
                                "bytes": [159],
                                "top_logprobs": [],
                            },
                            {
                                "token": "<0x98>",
                                "logprob": -0.3,
                                "bytes": [152],
                                "top_logprobs": [],
                            },
                            {
                                "token": "<0x80>",
                                "logprob": -0.4,
                                "bytes": [128],
                                "top_logprobs": [],
                            },
                        ]
                    },
                    "finish_reason": "stop",
                }
            ],
        },
        model_id=_MODEL,
        allow_logprobs=True,
    )
    assert len(chunks) == 1
    assert chunks[0].text == "😀"
    assert chunks[0].logprobs_content is not None
    assert [(item.token, item.logprob, item.bytes) for item in chunks[0].logprobs_content] == [
        ("<0xF0>", pytest.approx(-0.1), [240]),
        ("<0x9F>", pytest.approx(-0.2), [159]),
        ("<0x98>", pytest.approx(-0.3), [152]),
        ("<0x80>", pytest.approx(-0.4), [128]),
    ]
    wire = chunk_to_response(chunks[0], CommandId("cmd-byte-lp"))
    assert wire.choices[0].logprobs is not None
    assert wire.choices[0].logprobs.content is not None
    assert [item.token for item in wire.choices[0].logprobs.content] == [
        "<0xF0>",
        "<0x9F>",
        "<0x98>",
        "<0x80>",
    ]
    assert [item.bytes for item in wire.choices[0].logprobs.content] == [
        [240],
        [159],
        [152],
        [128],
    ]


def test_negotiate_operation_enforces_v1_chat_feature_vocabulary() -> None:
    from skulk.engines.descriptor import negotiate_operation, parse_engine_descriptor

    req_doc = _descriptor_doc(
        features=["text", "usage"],
        interface_version=1,
        required_features=["text", "tools"],
    )
    req_desc = parse_engine_descriptor(json.dumps(req_doc).encode("utf-8"))
    negotiated_req = negotiate_operation(req_desc, "chat")
    assert not negotiated_req.supported
    assert negotiated_req.refusal_code == "feature_unsupported"
    assert negotiated_req.missing_required_features == frozenset({"tools"})

    # Optional v2 features on interface_version=1 are ignored harmlessly.
    opt_doc = _descriptor_doc(features=["text", "usage", "tools"], interface_version=1)
    opt_desc = parse_engine_descriptor(json.dumps(opt_doc).encode("utf-8"))
    negotiated_opt = negotiate_operation(opt_desc, "chat")
    assert negotiated_opt.supported
    assert negotiated_opt.negotiated_features == frozenset({"text", "usage"})
    assert negotiated_opt.ignored_features == frozenset({"tools"})
