# pyright: reportAny=false
"""Engine-neutral chat dialect contract (v1 and v2) for engine packages.

Two places read the feature and refusal rules here:

- the API, which refuses an unsupported request before dispatch (while an
  HTTP 400 is still possible, before a streaming 200 status is committed);
- the generic package runner, which enforces the exact same feature set as the
  final guard, builds OpenAI-compatible chat request bodies, and parses SSE or
  non-streamed responses into Skulk's canonical chunk types.

Protocol 1 / Schema 1 packages keep their exact v1 text/reasoning/usage dialect
and single-stream cap. Protocol 2 / Schema 2 packages negotiate their actual
declared ``chat`` operation features (``text``, ``usage``, ``reasoning``,
``tools``, ``images``, ``logprobs``, ``multi_stream``) and ``max_parallel_streams``
from their signed ``descriptor.json``.

This module imports no runner code: the API must not load an engine to answer
feature negotiation or early refusal checks.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast, final

from pydantic import JsonValue

from skulk.api.types import (
    CompletionTokensDetails,
    GenerationStats,
    LogprobsContentItem,
    PromptTokensDetails,
    ToolCallItem,
    TopLogprobItem,
    Usage,
)
from skulk.engines.compatibility_profiles import negotiate_profiled_operation
from skulk.engines.descriptor import (
    EnginePackageDescriptor,
    parse_engine_descriptor,
)
from skulk.provisioning.engine_packages import EnginePackageRefusedError
from skulk.shared.backends import package_engine_of
from skulk.shared.constants import CONTEXT_LENGTH_EXCEEDED_PREFIX
from skulk.shared.types.chunks import TokenChunk, ToolCallChunk
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.worker.instances import Instance

V1_CHAT_OPERATION_FEATURES: Final[frozenset[str]] = frozenset(
    {"text", "usage", "reasoning"}
)
"""Features spoken by Protocol 1 / Schema 1 engine packages (no tools, images, logprobs, or multi-stream)."""

MAX_DIALECT_PARALLEL_STREAMS: Final = 256
"""Upper bound on concurrent streams negotiated for one packaged engine instance."""

_MAX_RESPONSE_ID_CHARS: Final = 128

DialectFinishReason = Literal["stop", "length", "content_filter", "tool_calls"]
TokenFinishReason = Literal["stop", "length", "content_filter"]


@final
class DialectStreamError(RuntimeError):
    """Stream-level error reported by the engine inside an open SSE or JSON response."""

    def __init__(self, message: str, *, overflow: bool = False) -> None:
        super().__init__(message)
        self.overflow: Final[bool] = overflow


def _coerce_descriptor(
    descriptor: EnginePackageDescriptor | Mapping[str, JsonValue] | None,
) -> EnginePackageDescriptor | None:
    if descriptor is None or isinstance(descriptor, EnginePackageDescriptor):
        return descriptor
    try:
        encoded = json.dumps(
            dict(descriptor), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return parse_engine_descriptor(encoded)
    except (EnginePackageRefusedError, TypeError, ValueError):
        return None


def negotiated_chat_features(
    descriptor: EnginePackageDescriptor | Mapping[str, JsonValue] | None,
) -> frozenset[str]:
    """Return the negotiated ``chat`` feature set for a package build.

    Schema 1 packages (``descriptor is None``) speak only the pinned v1 feature
    set (``text``, ``usage``, ``reasoning``). Schema 2 packages negotiate their
    declared ``chat`` operation against this host's supported vocabulary; an
    interface-version-1 declaration stays bounded to v1 features.
    """
    if descriptor is None:
        return V1_CHAT_OPERATION_FEATURES
    parsed = _coerce_descriptor(descriptor)
    if parsed is None:
        return frozenset()
    negotiated = negotiate_profiled_operation(parsed, "chat").negotiated
    if not negotiated.supported:
        return frozenset()
    if negotiated.interface_version < 2:
        return negotiated.negotiated_features & V1_CHAT_OPERATION_FEATURES
    return negotiated.negotiated_features


def negotiated_chat_parallel_streams(
    descriptor: EnginePackageDescriptor | Mapping[str, JsonValue] | None,
    *,
    max_limit: int = MAX_DIALECT_PARALLEL_STREAMS,
) -> int:
    """Return the admitted parallel stream count for a package build.

    Protocol 1 / Schema 1 builds and builds that do not declare both
    ``multi_stream`` and ``max_parallel_streams > 1`` stay strictly at ``1``.
    """
    if descriptor is None:
        return 1
    parsed = _coerce_descriptor(descriptor)
    if parsed is None:
        return 1
    negotiated = negotiate_profiled_operation(parsed, "chat").negotiated
    if (
        not negotiated.supported
        or negotiated.interface_version < 2
        or "multi_stream" not in negotiated.negotiated_features
    ):
        return 1
    if negotiated.max_parallel_streams is None or negotiated.max_parallel_streams <= 1:
        return 1
    cap = min(max(1, max_limit), MAX_DIALECT_PARALLEL_STREAMS)
    return min(negotiated.max_parallel_streams, cap)


def _has_request_images(params: TextGenerationTaskParams) -> bool:
    """Return whether ``params`` carries or references vision image inputs."""
    if (
        params.images
        or params.image_count
        or params.total_input_chunks
        or params.image_hashes
    ):
        return True
    for message in params.chat_template_messages or ():
        content = message.get("content")
        if isinstance(content, list):
            for part in cast("list[object]", content):
                if isinstance(part, dict) and cast("dict[str, object]", part).get(
                    "type"
                ) in (
                    "image",
                    "image_url",
                ):
                    return True
    return False


def unsupported_request_reason(
    params: TextGenerationTaskParams,
    *,
    declared_features: AbstractSet[str] = V1_CHAT_OPERATION_FEATURES,
) -> str | None:
    """Say why a request is outside ``declared_features``, or return ``None``.

    Defaults to ``V1_CHAT_OPERATION_FEATURES`` so Protocol 1 / Schema 1 callers
    and tests keep their exact text-only contract when no descriptor features
    are supplied.
    """
    if "text" not in declared_features:
        return (
            "This model is served by an engine package whose build does not "
            "declare support for chat text generation."
        )
    if (
        params.tools
        or (params.tool_choice is not None and params.tool_choice != "none")
    ) and "tools" not in declared_features:
        return (
            "This model is served by an engine package whose build does not "
            "declare support for tool calls. Retry without tools."
        )
    if _has_request_images(params) and "images" not in declared_features:
        return (
            "This model is served by an engine package whose build does not "
            "declare support for images. Retry with text only."
        )
    # OpenAI treats ``top_logprobs`` alone as a logprobs request, as the
    # built-in runners do.
    if (
        params.logprobs or params.top_logprobs is not None
    ) and "logprobs" not in declared_features:
        return (
            "Per-token logprobs are not supported by this engine package build: "
            "it does not declare support for logprobs. Retry without logprobs."
        )
    return None


def served_only_by_engine_packages(instances: Iterable[Instance]) -> bool:
    """Return whether every given instance runs wholly on an engine package.

    False for no instances at all, and false as soon as one shard runs on a
    built-in engine or has no engine stamped yet: the request may then be
    served by an engine that can carry it, so it must not be refused up front.
    """
    seen = False
    for instance in instances:
        shards = instance.shard_assignments.runner_to_shard.values()
        if not shards:
            return False
        for shard in shards:
            backend = shard.resolved_backend
            if backend is None or package_engine_of(backend) is None:
                return False
        seen = True
    return seen


def resolve_instance_chat_features(
    instance: Instance,
    *,
    node_resources: Mapping[NodeId, NodeResources] | None = None,
) -> frozenset[str] | None:
    """Return negotiated chat features for a wholly packaged instance, else ``None``.

    Returns ``None`` when the instance has no shards or any shard runs on a
    built-in (or unstamped) engine. When every shard runs on an engine package,
    prefers the shard's placement-stamped ``engine_chat_features`` (strictly
    bound to the running build across later lane activations or rollbacks),
    falling back to the matching build's Schema 2 descriptor from
    ``node_resources`` when absent, and to ``V1_CHAT_OPERATION_FEATURES`` for
    Schema 1 builds or when ``node_resources`` is omitted.
    """
    runner_to_shard = instance.shard_assignments.runner_to_shard
    if not runner_to_shard:
        return None
    runner_to_node = {
        runner_id: node_id
        for node_id, runner_id in instance.shard_assignments.node_to_runner.items()
    }
    effective: frozenset[str] | None = None
    for runner_id, shard in runner_to_shard.items():
        backend = shard.resolved_backend
        if backend is None or package_engine_of(backend) is None:
            return None
        if shard.engine_chat_features is not None:
            shard_features = frozenset(shard.engine_chat_features)
        else:
            shard_features = V1_CHAT_OPERATION_FEATURES
            if node_resources is not None:
                node_id = runner_to_node.get(runner_id)
                resources = node_resources.get(node_id) if node_id is not None else None
                if resources is not None:
                    for package in resources.engine_packages:
                        if package.backend_tag != backend:
                            continue
                        if (
                            shard.resolved_engine_build is not None
                            and package.build != shard.resolved_engine_build
                        ):
                            continue
                        if package.descriptor is not None:
                            shard_features = negotiated_chat_features(
                                package.descriptor
                            )
                        break
        effective = (
            shard_features if effective is None else (effective & shard_features)
        )
    return effective


def instance_supports_text_request(
    instance: Instance,
    params: TextGenerationTaskParams,
    *,
    node_resources: Mapping[NodeId, NodeResources] | None = None,
) -> bool:
    """Return whether ``instance`` can carry every chat feature requested by ``params``.

    Non-packaged (built-in or unstamped) instances always return ``True``.
    Wholly packaged instances return ``True`` only when their resolved chat
    features admit ``params``.
    """
    features = resolve_instance_chat_features(
        instance, node_resources=node_resources
    )
    if features is None:
        return True
    return unsupported_request_reason(params, declared_features=features) is None


def engine_package_refusal(
    instances: Iterable[Instance],
    params: TextGenerationTaskParams,
    *,
    node_resources: Mapping[NodeId, NodeResources] | None = None,
) -> str | None:
    """Say why ``params`` cannot be served when only engine packages could serve it.

    ``instances`` are the instances the request could be dispatched to. The
    answer is ``None`` when at least one candidate instance runs on a built-in
    engine or is a packaged build whose negotiated ``chat`` features support
    every feature requested in ``params``.
    """
    first_reason: str | None = None
    seen = False
    for instance in instances:
        seen = True
        features = resolve_instance_chat_features(
            instance, node_resources=node_resources
        )
        if features is None:
            return None
        reason = unsupported_request_reason(params, declared_features=features)
        if reason is None:
            return None
        if first_reason is None:
            first_reason = reason
    return first_reason if seen else None


# --- Request building (Dialect v1 & v2) ---------------------------------------


def image_data_uri(b64: str) -> str:
    """Wrap raw base64 image bytes as an OpenAI-compatible ``data:`` URI.

    Sniffs PNG, JPEG, GIF, and WEBP magic bytes; defaults to ``image/png``.
    """
    if b64.startswith("data:"):
        return b64
    mime = "image/png"
    try:
        head = base64.b64decode(b64[:24], validate=False)
        if head.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif head.startswith(b"GIF8"):
            mime = "image/gif"
        elif head[8:12] == b"WEBP":
            mime = "image/webp"
    except Exception:  # noqa: BLE001 - best-effort MIME sniff
        pass
    return f"data:{mime};base64,{b64}"


def _splice_images_into_messages(
    messages: list[dict[str, Any]], images: list[str]
) -> list[dict[str, Any]]:
    """Replace ``{"type": "image"}`` placeholders with OpenAI ``image_url`` parts."""
    if not images:
        return [dict(message) for message in messages]
    image_iter = iter(images)
    spliced: list[dict[str, Any]] = []
    placed = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            spliced.append(dict(message))
            continue
        new_parts: list[Any] = []
        for part in cast("list[object]", content):
            if (
                isinstance(part, dict)
                and cast("dict[str, object]", part).get("type") == "image"
            ):
                b64 = next(image_iter, None)
                if b64 is None:
                    continue
                placed += 1
                new_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_uri(b64)},
                    }
                )
            else:
                new_parts.append(
                    dict(cast("dict[str, Any]", part))
                    if isinstance(part, dict)
                    else part
                )
        spliced.append({**message, "content": new_parts})

    remaining = list(image_iter)
    if remaining:
        image_parts: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": image_data_uri(b64)}}
            for b64 in remaining
        ]
        target_idx = next(
            (
                idx
                for idx in range(len(spliced) - 1, -1, -1)
                if spliced[idx].get("role") == "user"
            ),
            None,
        )
        if target_idx is None:
            spliced.append({"role": "user", "content": image_parts})
        else:
            existing = spliced[target_idx].get("content")
            combined: list[Any]
            if isinstance(existing, list):
                combined = [*cast("list[object]", existing), *image_parts]
            elif isinstance(existing, str) and existing:
                combined = [{"type": "text", "text": existing}, *image_parts]
            else:
                combined = list(image_parts)
            spliced[target_idx] = {**spliced[target_idx], "content": combined}
    return spliced


def messages_for_dialect(
    params: TextGenerationTaskParams, *, allow_images: bool = False
) -> list[dict[str, Any]]:
    """Build OpenAI chat messages for an engine package request.

    Prefers ``chat_template_messages`` when populated by the API boundary,
    splicing verified local ``VISION_MEDIA`` base64 images into OpenAI
    ``image_url`` data URIs when ``allow_images`` is True.
    """
    images = params.images if allow_images else []
    if params.chat_template_messages:
        return _splice_images_into_messages(params.chat_template_messages, images)
    messages: list[dict[str, Any]] = []
    if params.instructions:
        messages.append({"role": "system", "content": params.instructions})
    for message in params.input:
        messages.append({"role": message.role, "content": message.content})
    if images:
        return _splice_images_into_messages(messages, images)
    return messages


def chat_request_body(
    params: TextGenerationTaskParams,
    model_id: ModelId,
    *,
    declared_features: AbstractSet[str] = V1_CHAT_OPERATION_FEATURES,
    dialect_version: int = 1,
) -> dict[str, Any]:
    """Build an OpenAI-compatible dialect v1/v2 chat request from task parameters.

    Only fields the caller set (and that ``declared_features`` permits) are
    sent, so an engine's own defaults apply to the rest and Protocol 1 packages
    receive the exact frozen v1 payload shape (including omitting top-level
    ``reasoning_effort``, which is a Dialect v2 field).
    """
    allow_images = "images" in declared_features
    body: dict[str, Any] = {
        "model": str(model_id),
        "messages": messages_for_dialect(params, allow_images=allow_images),
        "stream": True,
    }
    if dialect_version < 2 or "usage" in declared_features:
        body["stream_options"] = {"include_usage": True}
    optional: dict[str, Any] = {
        "max_tokens": params.max_output_tokens,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "top_k": params.top_k,
        "min_p": params.min_p,
        "repetition_penalty": params.repetition_penalty,
        "stop": params.stop,
        "seed": params.seed,
    }
    body.update({name: value for name, value in optional.items() if value is not None})
    if params.enable_thinking is not None and (
        dialect_version < 2 or "reasoning" in declared_features
    ):
        body["chat_template_kwargs"] = {"enable_thinking": params.enable_thinking}
    if (
        dialect_version >= 2
        and "reasoning" in declared_features
        and params.reasoning_effort is not None
        and params.reasoning_effort != "none"
    ):
        body["reasoning_effort"] = params.reasoning_effort
    if "tools" in declared_features and params.tools:
        body["tools"] = params.tools
        if params.tool_choice is not None:
            body["tool_choice"] = params.tool_choice
        if params.parallel_tool_calls is not None:
            body["parallel_tool_calls"] = params.parallel_tool_calls
    if "logprobs" in declared_features and (
        params.logprobs or params.top_logprobs is not None
    ):
        body["logprobs"] = True
        if params.top_logprobs is not None:
            body["top_logprobs"] = params.top_logprobs
    return body


# --- Usage, error, SSE & response parsing -------------------------------------


def _non_negative_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _finite_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def dialect_usage(raw_usage: Mapping[str, Any] | None) -> Usage | None:
    """Convert an engine's OpenAI ``usage`` object into Skulk's ``Usage`` model.

    Supports ``prompt_tokens_details.cached_tokens`` and
    ``completion_tokens_details.reasoning_tokens`` (with fallback to top-level
    ``reasoning_tokens``). Returns ``None`` when prompt tokens are unmeasured
    (absent or zero) or completion tokens are absent.
    """
    if raw_usage is None:
        return None
    prompt = _non_negative_int(raw_usage.get("prompt_tokens"))
    completion = _non_negative_int(raw_usage.get("completion_tokens"))
    if not prompt or completion is None:
        return None
    cached_tokens = 0
    prompt_details = raw_usage.get("prompt_tokens_details")
    if isinstance(prompt_details, Mapping):
        cached = _non_negative_int(
            cast("Mapping[str, object]", prompt_details).get("cached_tokens")
        )
        if cached is not None and cached <= prompt:
            cached_tokens = cached
    reasoning_tokens = 0
    completion_details = raw_usage.get("completion_tokens_details")
    if isinstance(completion_details, Mapping):
        reasoning = _non_negative_int(
            cast("Mapping[str, object]", completion_details).get("reasoning_tokens")
        )
        if reasoning is not None and reasoning <= completion:
            reasoning_tokens = reasoning
    if reasoning_tokens == 0:
        top_level_reasoning = _non_negative_int(raw_usage.get("reasoning_tokens"))
        if top_level_reasoning is not None and top_level_reasoning <= completion:
            reasoning_tokens = top_level_reasoning
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
        completion_tokens_details=CompletionTokensDetails(
            reasoning_tokens=reasoning_tokens
        ),
    )


def format_engine_error(detail: object, fallback: str) -> tuple[str, bool]:
    """Extract a bounded error reason and whether it indicates context overflow."""
    overflow = False
    if isinstance(detail, Mapping):
        fields = cast("Mapping[str, object]", detail)
        message = str(fields.get("message") or "")
        overflow = "context_length_exceeded" in (
            fields.get("code"),
            fields.get("type"),
        )
    else:
        message = detail if isinstance(detail, str) else fallback
    return " ".join(message.split())[:300] or fallback, overflow


def _map_dialect_finish_reason(raw: object) -> DialectFinishReason | None:
    if not isinstance(raw, str) or not raw:
        return None
    if raw == "length":
        return "length"
    if raw == "content_filter":
        return "content_filter"
    if raw in ("tool_calls", "function_call"):
        return "tool_calls"
    return "stop"


def _extract_response_id(payload: Mapping[str, object]) -> str | None:
    found = payload.get("id")
    if isinstance(found, str) and 0 < len(found) <= _MAX_RESPONSE_ID_CHARS:
        return found
    return None


@final
@dataclass(frozen=True)
class ToolCallDelta:
    """One streamed or complete OpenAI tool-call fragment."""

    index: int | None = None
    call_id: str | None = None
    name: str | None = None
    arguments: str | None = None


@final
@dataclass(frozen=True)
class TokenLogprob:
    """Per-token logprob entry extracted from OpenAI ``choice.logprobs.content``."""

    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[TopLogprobItem] | None = None


@final
@dataclass(frozen=True)
class ParsedSseChunk:
    """One parsed OpenAI-compatible SSE line from an engine package data plane."""

    response_id: str | None = None
    reasoning: str = ""
    content: str = ""
    tool_calls: tuple[ToolCallDelta, ...] = ()
    logprobs: tuple[TokenLogprob, ...] = ()
    finish_reason: DialectFinishReason | None = None
    done: bool = False
    usage: dict[str, Any] | None = None
    error: object | None = None


def _parse_int_bytes(raw: object) -> list[int] | None:
    if not isinstance(raw, list):
        return None
    out: list[int] = []
    for item in cast("list[object]", raw):
        if isinstance(item, int) and not isinstance(item, bool):
            out.append(item)
        else:
            return None
    return out


def _parse_choice_logprobs(choice: Mapping[str, Any]) -> tuple[TokenLogprob, ...]:
    raw_lp = choice.get("logprobs")
    if not isinstance(raw_lp, Mapping):
        return ()
    content = cast("Mapping[str, Any]", raw_lp).get("content")
    if not isinstance(content, list):
        return ()
    entries: list[TokenLogprob] = []
    for item in cast("list[object]", content):
        if not isinstance(item, Mapping):
            continue
        item_map = cast("Mapping[str, Any]", item)
        token = item_map.get("token")
        logprob = _finite_float(item_map.get("logprob"))
        if not isinstance(token, str) or logprob is None:
            continue
        raw_top = item_map.get("top_logprobs")
        top_items: list[TopLogprobItem] = []
        if isinstance(raw_top, list):
            for candidate in cast("list[object]", raw_top):
                if not isinstance(candidate, Mapping):
                    continue
                cand_map = cast("Mapping[str, Any]", candidate)
                cand_tok = cand_map.get("token")
                cand_lp = _finite_float(cand_map.get("logprob"))
                if not isinstance(cand_tok, str) or cand_lp is None:
                    continue
                top_items.append(
                    TopLogprobItem(
                        token=cand_tok,
                        logprob=cand_lp,
                        bytes=_parse_int_bytes(cand_map.get("bytes")),
                    )
                )
        entries.append(
            TokenLogprob(
                token=token,
                logprob=logprob,
                bytes=_parse_int_bytes(item_map.get("bytes")),
                top_logprobs=top_items or None,
            )
        )
    return tuple(entries)


def _parse_tool_call_deltas(raw_calls: object) -> tuple[ToolCallDelta, ...]:
    if not isinstance(raw_calls, list):
        return ()
    deltas: list[ToolCallDelta] = []
    for raw in cast("list[object]", raw_calls):
        if not isinstance(raw, Mapping):
            continue
        call = cast("Mapping[str, Any]", raw)
        idx = _non_negative_int(call.get("index"))
        raw_id = call.get("id")
        call_id = raw_id if isinstance(raw_id, str) and raw_id else None
        raw_fn = call.get("function")
        name: str | None = None
        arguments: str | None = None
        if isinstance(raw_fn, Mapping):
            fn = cast("Mapping[str, Any]", raw_fn)
            raw_name = fn.get("name")
            if isinstance(raw_name, str) and raw_name:
                name = raw_name
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                arguments = raw_args
        if call_id is None and name is None and arguments is None:
            continue
        deltas.append(
            ToolCallDelta(
                index=idx,
                call_id=call_id,
                name=name,
                arguments=arguments,
            )
        )
    return tuple(deltas)


def parse_sse_chunk(line: str) -> ParsedSseChunk | None:
    """Parse one OpenAI SSE line for Chat Dialect v1 or v2, or return ``None``."""
    if not line.startswith("data:"):
        return None
    data = line[len("data:") :].strip()
    if not data:
        return None
    if data == "[DONE]":
        return ParsedSseChunk(done=True)
    try:
        raw_obj = cast(object, json.loads(data))
    except json.JSONDecodeError:
        return None
    if not isinstance(raw_obj, dict):
        return None
    payload = cast("dict[str, Any]", raw_obj)
    resp_id = _extract_response_id(payload)
    raw_error = payload.get("error")
    choices = payload.get("choices")
    if raw_error and not choices:
        return ParsedSseChunk(response_id=resp_id, error=raw_error)

    raw_usage = payload.get("usage")
    usage = cast("dict[str, Any]", raw_usage) if isinstance(raw_usage, dict) else None

    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        if usage is not None and isinstance(choices, list) and not choices:
            return ParsedSseChunk(response_id=resp_id, usage=usage)
        if resp_id is not None and isinstance(choices, list) and not choices:
            return ParsedSseChunk(response_id=resp_id)
        return None

    choice = cast("dict[str, Any]", choices[0])
    raw_delta = choice.get("delta")
    delta = (
        cast("dict[str, Any]", raw_delta)
        if isinstance(raw_delta, dict)
        else cast("dict[str, Any]", choice.get("message"))
        if isinstance(choice.get("message"), dict)
        else {}
    )
    raw_reasoning = delta.get("reasoning_content")
    if not isinstance(raw_reasoning, str) or not raw_reasoning:
        alt_reasoning = delta.get("reasoning")
        raw_reasoning = alt_reasoning if isinstance(alt_reasoning, str) else ""
    raw_content = delta.get("content")
    content = raw_content if isinstance(raw_content, str) else ""
    tool_calls = _parse_tool_call_deltas(delta.get("tool_calls"))
    logprobs = _parse_choice_logprobs(choice)
    finish_reason = _map_dialect_finish_reason(choice.get("finish_reason"))
    return ParsedSseChunk(
        response_id=resp_id,
        reasoning=raw_reasoning,
        content=content,
        tool_calls=tool_calls,
        logprobs=logprobs,
        finish_reason=finish_reason,
        done=False,
        usage=usage,
    )


@dataclass
class _ToolCallAccumulator:
    call_id: str | None = None
    name_parts: list[str] = field(default_factory=list)
    argument_parts: list[str] = field(default_factory=list)


@final
class DialectStreamParser:
    """Stateful SSE stream accumulator for Chat Dialect v1 and v2.

    Tracks the response ID, final usage, finish reason, ``[DONE]`` sentinel,
    and streamed ``tool_calls`` fragments. Enforces strict termination: a
    missing finish reason, missing ``[DONE]``, or stream error event fails
    loudly and never completes successfully.
    """

    def __init__(self) -> None:
        self.response_id: str | None = None
        self.finish_reason: DialectFinishReason | None = None
        self.done: bool = False
        self.last_usage: dict[str, Any] | None = None
        self._tool_calls: dict[int, _ToolCallAccumulator] = {}

    def feed_line(self, line: str) -> ParsedSseChunk | None:
        """Feed one raw SSE line; raise ``DialectStreamError`` on an error frame."""
        parsed = parse_sse_chunk(line)
        if parsed is None:
            return None
        if self.response_id is None and parsed.response_id is not None:
            self.response_id = parsed.response_id
        if parsed.error is not None:
            reason, overflow = format_engine_error(parsed.error, "no reason given")
            explanation = f"the engine ended the reply with an error: {reason}"
            if overflow:
                explanation = f"{CONTEXT_LENGTH_EXCEEDED_PREFIX} {explanation}"
            raise DialectStreamError(explanation, overflow=overflow)
        if parsed.done:
            self.done = True
            return parsed
        if parsed.usage is not None:
            self.last_usage = parsed.usage
        for tc in parsed.tool_calls:
            self.add_tool_call_delta(tc)
        if parsed.finish_reason is not None:
            self.finish_reason = parsed.finish_reason
        return parsed

    def add_tool_call_delta(self, delta: ToolCallDelta) -> None:
        """Accumulate one streamed or complete tool-call fragment."""
        if delta.index is not None:
            slot_index = delta.index
        elif delta.call_id is not None:
            existing = next(
                (
                    idx
                    for idx, acc in self._tool_calls.items()
                    if acc.call_id == delta.call_id
                ),
                None,
            )
            slot_index = existing if existing is not None else len(self._tool_calls)
        elif delta.name is not None or not self._tool_calls:
            slot_index = len(self._tool_calls)
        else:
            slot_index = max(self._tool_calls)
        acc = self._tool_calls.setdefault(slot_index, _ToolCallAccumulator())
        if delta.call_id is not None:
            acc.call_id = delta.call_id
        if delta.name is not None:
            acc.name_parts.append(delta.name)
        if delta.arguments is not None:
            acc.argument_parts.append(delta.arguments)

    @property
    def has_tool_calls(self) -> bool:
        """Whether at least one tool-call delta has been observed."""
        return bool(self._tool_calls)

    def tool_calls(self) -> list[ToolCallItem]:
        """Materialize accumulated tool calls in index order."""
        items: list[ToolCallItem] = []
        for idx in sorted(self._tool_calls):
            acc = self._tool_calls[idx]
            name = "".join(acc.name_parts).strip()
            if not name:
                continue
            arguments = "".join(acc.argument_parts)
            if acc.call_id:
                items.append(
                    ToolCallItem(id=acc.call_id, name=name, arguments=arguments)
                )
            else:
                items.append(ToolCallItem(name=name, arguments=arguments))
        return items

    def finalize(
        self,
        model_id: ModelId,
        *,
        allow_tools: bool = False,
        usage: Usage | None = None,
        stats: GenerationStats | None = None,
    ) -> TokenChunk | ToolCallChunk:
        """Validate strict stream completion and produce the terminal chunk."""
        if not self.done or self.finish_reason is None:
            raise RuntimeError(
                "the engine closed an incomplete response before its finish and [DONE] events"
            )
        if allow_tools and self.finish_reason in ("tool_calls", "stop"):
            calls = self.tool_calls()
            if calls:
                return ToolCallChunk(
                    model=model_id,
                    tool_calls=calls,
                    usage=usage,
                    finish_reason="tool_calls",
                    stats=stats,
                )
            if self.finish_reason == "tool_calls":
                raise RuntimeError(
                    "the engine finished with tool_calls but emitted no valid tool calls"
                )
        if self.finish_reason == "tool_calls":
            raise RuntimeError(
                "the engine returned tool calls for a request without declared tool support"
            )
        token_finish: TokenFinishReason = self.finish_reason
        return TokenChunk(
            model=model_id,
            text="",
            token_id=-1,
            usage=usage,
            finish_reason=token_finish,
            stats=stats,
        )


def logprob_content_items(
    entries: Sequence[TokenLogprob],
) -> list[LogprobsContentItem]:
    """Convert parsed dialect token logprob entries into OpenAI ``LogprobsContentItem`` objects."""
    return [
        LogprobsContentItem(
            token=lp.token,
            logprob=lp.logprob,
            bytes=lp.bytes,
            top_logprobs=lp.top_logprobs or [],
        )
        for lp in entries
    ]


def parse_chat_completion_response(
    payload: Mapping[str, Any],
    *,
    model_id: ModelId,
    allow_tools: bool = False,
    allow_logprobs: bool = False,
    stats: GenerationStats | None = None,
) -> tuple[list[TokenChunk], TokenChunk | ToolCallChunk, dict[str, Any] | None]:
    """Parse a non-streamed OpenAI chat-completion JSON object into Skulk chunks.

    Returns ``(content_chunks, terminal_chunk, raw_usage)``. Raises
    ``DialectStreamError`` for error envelopes and ``RuntimeError`` when the
    response lacks a valid choice or finish reason.
    """
    raw_error = payload.get("error")
    choices = payload.get("choices")
    if raw_error and not choices:
        reason, overflow = format_engine_error(raw_error, "no reason given")
        explanation = f"the engine ended the reply with an error: {reason}"
        if overflow:
            explanation = f"{CONTEXT_LENGTH_EXCEEDED_PREFIX} {explanation}"
        raise DialectStreamError(explanation, overflow=overflow)

    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("the engine returned a chat response with no choices")
    choice = cast("dict[str, Any]", choices[0])
    finish_reason = _map_dialect_finish_reason(choice.get("finish_reason"))
    if finish_reason is None:
        raise RuntimeError("the engine returned a chat response without finish_reason")

    raw_usage = payload.get("usage")
    usage_dict = (
        cast("dict[str, Any]", raw_usage) if isinstance(raw_usage, dict) else None
    )
    usage = dialect_usage(usage_dict)

    raw_message = choice.get("message")
    message = (
        cast("dict[str, Any]", raw_message) if isinstance(raw_message, dict) else {}
    )
    chunks: list[TokenChunk] = []
    raw_reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(raw_reasoning, str) and raw_reasoning:
        chunks.append(
            TokenChunk(
                model=model_id,
                text=raw_reasoning,
                token_id=-1,
                usage=None,
                is_thinking=True,
            )
        )

    parser = DialectStreamParser()
    parser.finish_reason = finish_reason
    parser.done = True
    parser.last_usage = usage_dict
    for tc in _parse_tool_call_deltas(message.get("tool_calls")):
        parser.add_tool_call_delta(tc)

    content = message.get("content")
    logprobs = _parse_choice_logprobs(choice) if allow_logprobs else ()
    if isinstance(content, str) and content:
        if logprobs and "".join(lp.token for lp in logprobs) == content:
            for lp in logprobs:
                chunks.append(
                    TokenChunk(
                        model=model_id,
                        text=lp.token,
                        token_id=-1,
                        usage=None,
                        logprob=lp.logprob,
                        top_logprobs=lp.top_logprobs,
                        logprobs_content=(
                            logprob_content_items((lp,))
                            if lp.bytes is not None
                            else None
                        ),
                    )
                )
        elif logprobs:
            chunks.append(
                TokenChunk(
                    model=model_id,
                    text=content,
                    token_id=-1,
                    usage=None,
                    logprobs_content=logprob_content_items(logprobs),
                )
            )
        else:
            chunks.append(
                TokenChunk(
                    model=model_id,
                    text=content,
                    token_id=-1,
                    usage=None,
                )
            )

    terminal = parser.finalize(
        model_id,
        allow_tools=allow_tools,
        usage=usage,
        stats=stats,
    )
    return chunks, terminal, usage_dict
