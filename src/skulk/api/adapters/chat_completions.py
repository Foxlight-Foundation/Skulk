"""OpenAI Chat Completions API adapter for converting requests/responses."""

import base64
import os
import re
import socket
import ssl
import time
from collections.abc import AsyncGenerator
from typing import Any, Final, cast
from urllib.parse import urljoin, urlsplit

import aiohttp
import certifi
import msgspec
from aiohttp.abc import AbstractResolver, ResolveResult
from fastapi import HTTPException
from loguru import logger

from skulk.api.types import (
    ChatCompletionChoice,
    ChatCompletionChunkResponse,
    ChatCompletionMessage,
    ChatCompletionMessageFile,
    ChatCompletionMessageImageUrl,
    ChatCompletionMessageText,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionTokensDetails,
    ErrorInfo,
    ErrorResponse,
    FinishReason,
    GenerationStats,
    Logprobs,
    LogprobsContentItem,
    PromptTokensDetails,
    StreamingChoiceResponse,
    ToolCall,
    Usage,
)
from skulk.shared.constants import (
    CONTEXT_LENGTH_EXCEEDED_PREFIX,
    preferred_env_value,
)
from skulk.shared.models.capabilities import resolve_model_capability_profile
from skulk.shared.models.model_cards import ModelCard
from skulk.shared.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from skulk.shared.types.common import CommandId
from skulk.shared.types.text_generation import (
    InputMessage,
    TextGenerationTaskParams,
    resolve_reasoning_params,
)


def _thinking_stream_debug_enabled() -> bool:
    """Return whether opt-in thinking stream tracing is enabled."""
    value = preferred_env_value(
        "SKULK_TRACE_THINKING_STREAM",
    )
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def error_chunk_response(error_message: str | None) -> ErrorResponse:
    """Map a runner ``ErrorChunk`` message to an OpenAI-style error envelope.

    Context-admission rejections (#145) arrive as plain strings carrying the
    ``CONTEXT_LENGTH_EXCEEDED_PREFIX`` sentinel (the chunk types are shared
    across mixed-version clusters, so a structured field is not wire-safe);
    they map to an ``invalid_request_error`` with code 400. Everything else
    keeps the historical 500 internal-error shape.
    """
    message = error_message or "Internal server error"
    if message.startswith(CONTEXT_LENGTH_EXCEEDED_PREFIX):
        return ErrorResponse(
            error=ErrorInfo(
                message=message,
                type="invalid_request_error",
                code=400,
            )
        )
    return ErrorResponse(
        error=ErrorInfo(
            message=message,
            type="InternalServerError",
            code=500,
        )
    )


def extract_base64_from_data_url(data_url: str) -> str:
    match = re.match(r"data:[^;]+;base64,(.+)", data_url)
    if match:
        return match.group(1)
    return data_url


_MAX_REMOTE_IMAGE_BYTES: Final[int] = 20 * 1024 * 1024
_MAX_IMAGE_REDIRECTS: Final[int] = 5


def _normalize_pinned_hostname(host: str) -> str:
    """Normalize a hostname or IP literal using yarl's IDNA2008 encoding.

    ``urllib.parse.urlsplit`` preserves Unicode hostnames and Python's stdlib
    ``idna`` codec uses IDNA2003 (mapping ``ß`` to ``ss``), whereas ``aiohttp``
    uses ``yarl``'s IDNA2008 ``raw_host`` (mapping ``faß.example`` to
    ``xn--fa-hia.example``). Using ``yarl`` keeps DNS validation and pinned
    resolution byte-for-byte identical to ``aiohttp``.
    """
    import yarl

    stripped = host.strip().rstrip(".")
    if not stripped:
        return ""
    try:
        encoded = yarl.URL.build(scheme="http", host=stripped).raw_host
        if encoded is not None:
            return encoded.rstrip(".").lower()
    except ValueError:
        pass
    return stripped.lower()


class _PinnedHostResolver(AbstractResolver):
    """Resolver pinned to pre-validated endpoints for a single HTTP hop."""

    def __init__(
        self,
        expected_host: str,
        endpoints: tuple[tuple[int, int, str, int], ...],
    ) -> None:
        self._expected_host = _normalize_pinned_hostname(expected_host)
        self._endpoints = endpoints

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: socket.AddressFamily = socket.AF_INET,
    ) -> list[ResolveResult]:
        normalized = _normalize_pinned_hostname(host)
        if normalized != self._expected_host:
            raise OSError(f"Unexpected host during pinned fetch: {host}")
        results: list[ResolveResult] = []
        for ep_family, proto, ip_str, ep_port in self._endpoints:
            if family not in (0, socket.AF_UNSPEC) and ep_family != family:
                continue
            results.append(
                ResolveResult(
                    hostname=host,
                    host=ip_str,
                    port=port or ep_port,
                    family=ep_family,
                    proto=proto,
                    flags=socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
                )
            )
        if not results:
            raise OSError(f"No validated address matched family {family} for {host}")
        return results

    async def close(self) -> None:
        return None


def _create_pinned_image_session(
    expected_host: str,
    endpoints: tuple[tuple[int, int, str, int], ...],
) -> aiohttp.ClientSession:
    """Create a short-timeout aiohttp session pinned to validated endpoints.

    Disables environment proxies (``trust_env=False``) and DNS caching so
    outbound connections can neither re-resolve via DNS rebinding nor bypass
    validation through proxy-side resolution, while preserving original
    ``Host`` headers and TLS SNI/certificate hostname verification.
    """
    ssl_context = ssl.create_default_context(
        cafile=os.getenv("SSL_CERT_FILE") or certifi.where()
    )
    connector = aiohttp.TCPConnector(
        ssl=ssl_context,
        resolver=_PinnedHostResolver(expected_host, endpoints),
        use_dns_cache=False,
    )
    return aiohttp.ClientSession(
        connector=connector,
        trust_env=False,
        timeout=aiohttp.ClientTimeout(
            total=30,
            connect=10,
            sock_read=30,
            sock_connect=10,
        ),
    )


async def fetch_image_url(url: str) -> str:
    """Fetch a remote HTTP(S) image with SSRF validation and bounded size.

    Validates the initial URL and every redirect hop against public-network
    restrictions, pins each outbound connection to the verified IP addresses
    without proxy bypass (preserving ``Host`` and TLS SNI verification), and
    streams the response with a 20 MiB cap to prevent memory exhaustion.

    Args:
        url: Remote HTTP or HTTPS image URL.

    Returns:
        Base64-encoded image bytes.

    Raises:
        HTTPException: 400 if the URL or a redirect target is rejected, or 413
            if the remote image exceeds the size cap.
    """
    from skulk.tools.web_search import resolve_public_http_target

    headers = {"User-Agent": "skulk/1.0"}
    current_url = url
    for _ in range(_MAX_IMAGE_REDIRECTS + 1):
        try:
            validated_url, endpoints = await resolve_public_http_target(current_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        hostname = urlsplit(validated_url).hostname
        if hostname is None:
            raise HTTPException(
                status_code=400,
                detail="Only absolute http:// and https:// URLs are supported.",
            )
        async with (
            _create_pinned_image_session(hostname, endpoints) as session,
            session.get(validated_url, headers=headers, allow_redirects=False) as resp,
        ):
            if 300 <= resp.status < 400:
                location = resp.headers.get("Location")
                if not location:
                    raise HTTPException(
                        status_code=400,
                        detail="Image redirect response missing Location header.",
                    )
                current_url = urljoin(validated_url, location)
                continue
            resp.raise_for_status()
            content_length = resp.headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) > _MAX_REMOTE_IMAGE_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                "Remote image exceeds maximum allowed size "
                                f"of {_MAX_REMOTE_IMAGE_BYTES} bytes."
                            ),
                        )
                except ValueError:
                    pass
            chunks: list[bytes] = []
            total_bytes = 0
            async for chunk in resp.content.iter_chunked(65_536):
                total_bytes += len(chunk)
                if total_bytes > _MAX_REMOTE_IMAGE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Remote image exceeds maximum allowed size "
                            f"of {_MAX_REMOTE_IMAGE_BYTES} bytes."
                        ),
                    )
                chunks.append(chunk)
            return base64.b64encode(b"".join(chunks)).decode("ascii")
    raise HTTPException(
        status_code=400,
        detail="Image URL exceeded maximum redirect limit.",
    )


def _forced_function_name(
    tool_choice: str | dict[str, Any] | None,
) -> str | None:
    """The function name a ``tool_choice`` object forces, or ``None``.

    Only the well-formed OpenAI shape ``{"type": "function", "function":
    {"name": ...}}`` forces a name; a malformed object forces nothing and is
    passed through for the engine to interpret.
    """

    if not isinstance(tool_choice, dict):
        return None
    if tool_choice.get("type") != "function":
        return None
    function = tool_choice.get("function")
    if not isinstance(function, dict):
        return None
    name = cast("object", function.get("name"))  # pyright: ignore[reportUnknownMemberType]
    return name if isinstance(name, str) else None


def resolve_tool_choice(
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None,
) -> tuple[list[dict[str, Any]] | None, str | dict[str, Any] | None]:
    """Apply ``tool_choice`` to the offered tools before dispatch.

    Only the served engines forward ``tool_choice`` to a server that acts on
    it. The in-process engines render whatever tools they are given and parse
    whatever the model writes, so applying the caller's choice here is what
    makes the option mean the same thing on every engine.

    ``"none"`` removes the tools entirely, which is the only way to guarantee
    the documented behavior that the model does not call one; a model handed a
    tool and asked for it will call it whatever the request said. Naming a
    single function narrows the offered tools to that one, so the model cannot
    call a different tool than the caller asked for; a name matching none of
    the offered tools rejects the request with a 400, on every engine, because
    the caller's forced choice cannot be honored and any answer would be a
    guess at what they meant. ``"auto"``, ``"required"`` and an unrecognized
    value pass through untouched: ``required`` is a best-effort instruction to
    the model in-process, since forcing a call would need constrained decoding.

    Returns the tools and the tool_choice to dispatch with.

    Raises:
        HTTPException: 400 when the choice forces a function name that is not
            among the offered tools (or when no tools were offered at all).
    """

    forced_name = _forced_function_name(tool_choice)
    if tool_choice is None or not tools:
        if forced_name is not None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"tool_choice forces function {forced_name!r}, "
                    "but the request offers no tools"
                ),
            )
        return tools, tool_choice

    if isinstance(tool_choice, str):
        if tool_choice == "none":
            # Dropping the choice with the tools keeps a served engine from
            # being handed a tool_choice with nothing to choose from.
            return None, None
        return tools, tool_choice

    if forced_name is None:
        return tools, tool_choice

    named = [
        tool
        for tool in tools
        if isinstance(tool.get("function"), dict)
        and cast("dict[str, Any]", tool["function"]).get("name") == forced_name
    ]
    if not named:
        # The caller's forced choice cannot be honored. The in-process engines
        # never see tool_choice, so passing the request through answered from
        # the full list with no report of the mismatch; rejecting here is what
        # makes the outcome the same on every engine.
        raise HTTPException(
            status_code=400,
            detail=(
                f"tool_choice forces function {forced_name!r}, "
                "which is not among the offered tools"
            ),
        )
    return named, tool_choice


def reject_native_document_attachments(request: ChatCompletionRequest) -> None:
    """Reject document parts before native history normalization or other I/O.

    Args:
        request: A native chat or Steward request, with any supported history shape.

    Raises:
        HTTPException: A document attachment requires a supporting capability.
    """
    for message in request.messages:
        if isinstance(message.content, ChatCompletionMessageFile) or (
            isinstance(message.content, list)
            and any(
                isinstance(part, ChatCompletionMessageFile) for part in message.content
            )
        ):
            raise HTTPException(
                400, "This native inference path does not accept document attachments"
            )


async def chat_request_to_text_generation(
    request: ChatCompletionRequest,
    *,
    model_card: ModelCard | None = None,
) -> TextGenerationTaskParams:
    """Normalize native chat history, tools and images into task parameters.

    Args:
        request: The chat request; document attachments are refused.
        model_card: Optional model truth used to resolve reasoning controls.

    Returns:
        Text/vision task parameters preserving message and tool history.

    Raises:
        HTTPException: Documents or invalid tool choices cannot be served.

    Remote image URLs may be fetched after unsupported input is rejected.
    """
    # Reject files before normalization can fetch an earlier remote image.
    reject_native_document_attachments(request)
    # Resolved before message normalization on purpose: normalization may
    # fetch HTTP images, and a request whose forced tool choice is invalid
    # must get its documented 400 without first paying (or failing on) that
    # outbound I/O.
    resolved_tools, resolved_tool_choice = resolve_tool_choice(
        request.tools, request.tool_choice
    )

    instructions: str | None = None
    input_messages: list[InputMessage] = []
    chat_template_messages: list[dict[str, Any]] = []
    images: list[str] = []

    for msg in request.messages:
        # Normalize content to string
        content: str
        has_images = False
        if msg.content is None:
            content = ""
        elif isinstance(msg.content, str):
            content = msg.content
        elif isinstance(msg.content, ChatCompletionMessageText):
            content = msg.content.text
        elif isinstance(msg.content, ChatCompletionMessageImageUrl):
            url = msg.content.image_url.get("url", "")
            if url:
                if url.startswith(("http://", "https://")):
                    images.append(await fetch_image_url(url))
                else:
                    images.append(extract_base64_from_data_url(url))
                has_images = True
            content = ""
        elif isinstance(msg.content, ChatCompletionMessageFile):
            raise HTTPException(
                400, "This native inference path does not accept document attachments"
            )
        else:
            text_parts: list[str] = []
            for part in msg.content:
                if isinstance(part, ChatCompletionMessageText):
                    text_parts.append(part.text)
                elif isinstance(part, ChatCompletionMessageImageUrl):
                    url = part.image_url.get("url", "")
                    if url:
                        if url.startswith(("http://", "https://")):
                            images.append(await fetch_image_url(url))
                        else:
                            images.append(extract_base64_from_data_url(url))
                        has_images = True
                else:
                    raise HTTPException(
                        400,
                        "This native inference path does not accept document attachments",
                    )
            content = "\n".join(text_parts)

        # Extract system message as instructions
        if msg.role == "system":
            if instructions is None:
                instructions = content
            else:
                # Append additional system messages
                instructions = f"{instructions}\n{content}"
            chat_template_messages.append({"role": "system", "content": content})
        else:
            # Skip messages with no meaningful content
            if (
                msg.content is None
                and msg.reasoning_content is None
                and msg.tool_calls is None
            ):
                continue

            if msg.role in ("user", "assistant", "developer"):
                input_messages.append(InputMessage(role=msg.role, content=content))

            # Build full message dict for chat template (preserves tool_calls etc.)
            # Normalize content for model_dump
            if has_images:
                multimodal_content: list[dict[str, Any]] = []
                if isinstance(msg.content, list):
                    for part in msg.content:
                        if isinstance(part, ChatCompletionMessageText):
                            multimodal_content.append(
                                {"type": "text", "text": part.text}
                            )
                        else:
                            multimodal_content.append({"type": "image"})
                else:
                    if content:
                        multimodal_content.append({"type": "text", "text": content})
                    multimodal_content.append({"type": "image"})
                chat_template_messages.append(
                    {"role": msg.role, "content": multimodal_content}
                )
                continue
            msg_copy = msg.model_copy(update={"content": content})

            dumped: dict[str, Any] = msg_copy.model_dump(exclude_none=True)
            chat_template_messages.append(dumped)

    capability_profile = resolve_model_capability_profile(
        request.model,
        model_card=model_card,
    )
    resolved_effort, resolved_thinking = resolve_reasoning_params(
        request.reasoning_effort,
        request.enable_thinking,
        capability_profile,
    )

    # Resolve the logprobs request at the boundary so every engine sees one
    # consistent flag (#385). An explicit `logprobs` (true or false) is honored
    # as-is; only when it is unset is it inferred from `top_logprobs` (which
    # OpenAI treats as a logprobs request). When logprobs ends up off, drop
    # `top_logprobs` too so a downstream completeness check cannot re-infer it.
    logprobs_on = (
        request.logprobs
        if request.logprobs is not None
        else request.top_logprobs is not None
    )

    # tool_choice is resolved at the boundary for the same reason as logprobs:
    # only the served engines forward it to a server that understands it, so
    # an in-process engine would otherwise ignore it entirely and answer a
    # "none" request with a tool call. The resolution itself runs at the top
    # of this function, before any image I/O.
    return TextGenerationTaskParams(
        model=request.model,
        input=input_messages
        if input_messages
        else [InputMessage(role="user", content="")],
        instructions=instructions,
        max_output_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stop=request.stop,
        seed=request.seed,
        stream=request.stream,
        tools=resolved_tools,
        tool_choice=resolved_tool_choice,
        parallel_tool_calls=(request.parallel_tool_calls if resolved_tools else None),
        reasoning_effort=resolved_effort,
        enable_thinking=resolved_thinking,
        chat_template_messages=chat_template_messages
        if chat_template_messages
        else None,
        logprobs=logprobs_on,
        top_logprobs=request.top_logprobs if logprobs_on else None,
        min_p=request.min_p,
        repetition_penalty=request.repetition_penalty,
        repetition_context_size=request.repetition_context_size,
        images=images,
    )


def usage_from_stats(stats: GenerationStats | None) -> Usage | None:
    """Synthesize the OpenAI ``usage`` object from Skulk's generation stats.

    Runners report token accounting through ``GenerationStats`` on the
    terminal chunk rather than per-chunk OpenAI usage envelopes, so standard
    OpenAI clients saw ``usage: null`` on every chat response (#644). The
    adapter derives the standard object here from the same engine-exact
    counts the bench surface already exposes. A zero prompt count means the
    prompt side was unmeasured (every known runner fallback shape) and
    yields ``None`` rather than a fabricated zero claim in cost accounting;
    a zero completion count with a measured prompt is a real outcome and
    keeps its usage object.
    """
    if stats is None:
        return None
    prompt = max(stats.prompt_tokens, 0)
    completion = max(stats.generation_tokens, 0)
    # A zero PROMPT count means the prompt side was unmeasured: every known
    # runner fallback (a vLLM stream without its include_usage terminal,
    # served wall stats without timings) produces prompt 0 with real decode
    # counts, and OpenAI's usage shape cannot express "unknown", so those
    # stay null rather than fabricating a zero into cost accounting. A zero
    # COMPLETION count with a measured prompt is a legitimate outcome (an
    # immediately-stopped generation) and keeps its usage object.
    if prompt == 0:
        return None
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=PromptTokensDetails(),
        completion_tokens_details=CompletionTokensDetails(),
    )


def chunk_to_response(
    chunk: TokenChunk,
    command_id: CommandId,
    *,
    trace_thinking_stream: bool | None = None,
) -> ChatCompletionChunkResponse:
    """Convert a TokenChunk to one streaming chat-completion chunk."""
    # Build logprobs if available
    logprobs: Logprobs | None = None
    if chunk.logprobs_content:
        logprobs = Logprobs(content=list(chunk.logprobs_content))
    elif chunk.logprob is not None:
        logprobs = Logprobs(
            content=[
                LogprobsContentItem(
                    token=chunk.text,
                    logprob=chunk.logprob,
                    top_logprobs=chunk.top_logprobs or [],
                )
            ]
        )

    if chunk.is_thinking:
        delta = ChatCompletionMessage(role="assistant", reasoning_content=chunk.text)
    else:
        delta = ChatCompletionMessage(role="assistant", content=chunk.text)

    if (
        trace_thinking_stream
        if trace_thinking_stream is not None
        else _thinking_stream_debug_enabled()
    ):
        logger.info(
            "[thinking-stream] stage=chat-completions "
            f"model={chunk.model} text={chunk.text!r} is_thinking={chunk.is_thinking} "
            f"mapped_field={'reasoning_content' if chunk.is_thinking else 'content'} "
            f"finish_reason={chunk.finish_reason!r}"
        )

    return ChatCompletionChunkResponse(
        id=command_id,
        created=int(time.time()),
        model=chunk.model,
        choices=[
            StreamingChoiceResponse(
                index=0,
                delta=delta,
                logprobs=logprobs,
                finish_reason=chunk.finish_reason,
            )
        ],
    )


async def generate_chat_stream(
    command_id: CommandId,
    chunk_stream: AsyncGenerator[
        PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk, None
    ],
) -> AsyncGenerator[str, None]:
    """Generate Chat Completions API streaming events from chunks."""
    last_usage: Usage | None = None
    trace_thinking_stream = _thinking_stream_debug_enabled()

    # Emit the command id immediately so first-party clients can cancel during
    # long prefill/model-load phases before the first visible token arrives.
    yield f": command_id {command_id}\n\n"

    async for chunk in chunk_stream:
        match chunk:
            case PrefillProgressChunk():
                # Use SSE comment so third-party clients ignore it
                yield f": prefill_progress {chunk.model_dump_json()}\n\n"

            case ErrorChunk():
                error_response = error_chunk_response(chunk.error_message)
                yield f"data: {error_response.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
                return

            case ToolCallChunk():
                last_usage = chunk.usage or last_usage

                tool_call_deltas = [
                    ToolCall(
                        id=tool.id,
                        index=i,
                        function=tool,
                    )
                    for i, tool in enumerate(chunk.tool_calls)
                ]
                tool_response = ChatCompletionChunkResponse(
                    id=command_id,
                    created=int(time.time()),
                    model=chunk.model,
                    choices=[
                        StreamingChoiceResponse(
                            index=0,
                            delta=ChatCompletionMessage(
                                role="assistant",
                                tool_calls=tool_call_deltas,
                            ),
                            finish_reason="tool_calls",
                        )
                    ],
                    usage=last_usage or usage_from_stats(chunk.stats),
                )
                yield f"data: {tool_response.model_dump_json()}\n\n"
                if chunk.stats is not None:
                    # Redact internal runner attribution (#596) before it reaches
                    # the client: node id / backend / live in-flight are for the
                    # API's envelope tap only.
                    yield (
                        ": generation_stats "
                        f"{chunk.stats.redacted_for_client().model_dump_json()}\n\n"
                    )
                yield "data: [DONE]\n\n"
                return

            case TokenChunk():
                last_usage = chunk.usage or last_usage

                if (
                    chunk.finish_reason is None
                    and not chunk.logprobs_content
                    and chunk.logprob is None
                    and not trace_thinking_stream
                ):
                    # Fast path for ordinary streaming tokens (~99.9% of chunks):
                    # emit the exact ChatCompletionChunkResponse JSON schema via
                    # msgspec without allocating 3 Pydantic models per token.
                    delta: dict[str, object] = {
                        "role": "assistant",
                        "content": None if chunk.is_thinking else chunk.text,
                        "reasoning_content": chunk.text if chunk.is_thinking else None,
                        "name": None,
                        "tool_calls": None,
                        "tool_call_id": None,
                        "function_call": None,
                    }
                    payload_json = msgspec.json.encode(
                        {
                            "id": str(command_id),
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": str(chunk.model),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "logprobs": None,
                                    "finish_reason": None,
                                    "usage": None,
                                }
                            ],
                            "usage": None,
                            "service_tier": None,
                        }
                    ).decode("utf-8")
                    yield f"data: {payload_json}\n\n"
                    continue

                chunk_response = chunk_to_response(
                    chunk,
                    command_id,
                    trace_thinking_stream=trace_thinking_stream,
                )
                if chunk.finish_reason is not None:
                    chunk_response = chunk_response.model_copy(
                        update={"usage": last_usage or usage_from_stats(chunk.stats)}
                    )
                yield f"data: {chunk_response.model_dump_json()}\n\n"

                if chunk.finish_reason is not None:
                    if chunk.stats is not None:
                        # Redact internal runner attribution (#596) before the
                        # client sees it (envelope-tap-only fields).
                        yield (
                            ": generation_stats "
                            f"{chunk.stats.redacted_for_client().model_dump_json()}\n\n"
                        )
                    yield "data: [DONE]\n\n"
                    return

    # Falling out of the loop means the producer stopped without a finish
    # reason and without an error: a cancelled or timed-out task that never
    # reached a terminal chunk. Returning here would close the connection with
    # no `data: [DONE]`, which a client reads as a truncated stream rather than
    # as a failure, so say what happened and terminate properly (#872).
    yield (
        "data: "
        + error_chunk_response(
            "Generation ended without completing before the task finished"
        ).model_dump_json()
        + "\n\n"
    )
    yield "data: [DONE]\n\n"


async def collect_chat_response(
    command_id: CommandId,
    chunk_stream: AsyncGenerator[
        ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk, None
    ],
) -> AsyncGenerator[str]:
    # This is an AsyncGenerator[str] rather than returning a ChatCompletionReponse because
    # FastAPI handles the cancellation better but wouldn't auto-serialize for some reason
    """Collect all token chunks and return a single ChatCompletionResponse."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    logprobs_content: list[LogprobsContentItem] = []
    model: str | None = None
    finish_reason: FinishReason | None = None
    error_message: str | None = None
    last_usage: Usage | None = None
    last_stats: GenerationStats | None = None

    async for chunk in chunk_stream:
        match chunk:
            case PrefillProgressChunk():
                continue

            case ErrorChunk():
                error_message = chunk.error_message or "Internal server error"
                break

            case TokenChunk():
                if model is None:
                    model = chunk.model
                last_usage = chunk.usage or last_usage
                last_stats = chunk.stats or last_stats
                if chunk.is_thinking:
                    thinking_parts.append(chunk.text)
                else:
                    text_parts.append(chunk.text)
                if chunk.logprobs_content:
                    logprobs_content.extend(chunk.logprobs_content)
                elif chunk.logprob is not None:
                    logprobs_content.append(
                        LogprobsContentItem(
                            token=chunk.text,
                            logprob=chunk.logprob,
                            top_logprobs=chunk.top_logprobs or [],
                        )
                    )
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason

            case ToolCallChunk():
                if model is None:
                    model = chunk.model
                last_usage = chunk.usage or last_usage
                last_stats = chunk.stats or last_stats
                tool_calls.extend(
                    ToolCall(
                        id=tool.id,
                        index=i,
                        function=tool,
                    )
                    for i, tool in enumerate(chunk.tool_calls)
                )
                finish_reason = chunk.finish_reason

    if error_message is not None:
        # The HTTP status is already committed (the body itself streams), so a
        # runner-side error surfaces as a structured OpenAI error envelope in the
        # body rather than a broken stream or a bogus empty success.
        # error_chunk_response maps the context sentinel to a 400 and everything
        # else to the historical 500 internal-error shape.
        yield error_chunk_response(error_message).model_dump_json()
        return

    combined_text = "".join(text_parts)
    combined_thinking = "".join(thinking_parts) if thinking_parts else None

    if model is None or finish_reason is None:
        # The producer stopped without reaching a terminal chunk. Two shapes
        # land here and both must be failures rather than successes:
        #
        # - Nothing at all was produced (`model is None`). This used to assert,
        #   and because the status is committed before the body streams the
        #   assertion reached callers as HTTP 200 with zero bytes, which every
        #   client treats as success and then fails to parse (#872).
        # - Some text arrived but no finish reason did, which is what
        #   cancellation mid-generation looks like. Returning that as a normal
        #   completion would hand the caller a silently truncated answer, which
        #   is worse than an empty body because nothing marks it as incomplete.
        #
        # A finish reason is the producer's only signal that a turn ended; the
        # streaming path already refuses to send `[DONE]` without one.
        produced = len(combined_text)
        detail = (
            "Generation produced no output before the task ended"
            if model is None
            else (
                "Generation ended without a finish reason after "
                f"{produced} characters, so the response is incomplete"
            )
        )
        yield error_chunk_response(detail).model_dump_json()
        return

    yield ChatCompletionResponse(
        id=command_id,
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionMessage(
                    role="assistant",
                    content=combined_text,
                    reasoning_content=combined_thinking,
                    tool_calls=tool_calls if tool_calls else None,
                ),
                logprobs=Logprobs(content=logprobs_content)
                if logprobs_content
                else None,
                finish_reason=finish_reason,
            )
        ],
        usage=last_usage or usage_from_stats(last_stats),
    ).model_dump_json()
    return
