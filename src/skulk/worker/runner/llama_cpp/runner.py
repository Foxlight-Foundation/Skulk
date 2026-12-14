# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingImports=false
"""In-process text-generation runner backed by llama.cpp (``llama-cpp-python``).

This is the first non-MLX inference engine: it serves GGUF models on GPU nodes
that ``mlx-lm`` cannot target (e.g. an AMD Strix Halo box via the Vulkan or ROCm
llama.cpp backend). It is selected by the model card's backend tags resolving to
the ``llama_cpp`` engine on this node (``bootstrap._resolve_text_engine``).

llama.cpp is autoregressive token-by-token, so it maps directly onto Skulk's
existing per-token data plane: the runner emits one ``TokenChunk`` per decoded
token via ``ChunkGenerated`` (exactly like the MLX runner), so no new chunk
contract is needed. It is **single-node only** (no ring / ``ConnectToGroup`` /
warmup), mirroring the embeddings runner's group-less lifecycle.

``llama_cpp`` is imported lazily inside ``LoadModel`` so this module imports
cleanly on nodes (e.g. Macs) where the binding is not installed.
"""

import inspect
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final, Literal, cast, final

from skulk.api.types import GenerationStats, ToolCallItem, TopLogprobItem, Usage
from skulk.shared.models.capabilities import resolve_model_capability_profile
from skulk.shared.models.memory_estimate import (
    KV_CONTEXT_BUDGET_TOKENS,
    LLAMA_CPP_FULL_SWA_CACHE,
)
from skulk.shared.models.model_cards import OutputParserType, ReasoningFormat
from skulk.shared.types.chunks import ErrorChunk, TokenChunk, ToolCallChunk
from skulk.shared.types.common import CommandId, ModelId
from skulk.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from skulk.shared.types.tasks import (
    LoadModel,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.worker.instances import BoundInstance
from skulk.shared.types.worker.runners import (
    RunnerIdle,
    RunnerLoading,
    RunnerReady,
    RunnerStatus,
)
from skulk.utils.channels import MpReceiver, MpSender
from skulk.worker.runner.bootstrap import logger
from skulk.worker.runner.diagnostics import record_runner_phase, runner_phase
from skulk.worker.runner.generation_stats import (
    ReasoningText,
    StreamStatsClock,
    blocking_call_stats,
    resolve_stream_token_counts,
    usage_with_reasoning,
)
from skulk.worker.runner.llama_server.channel_text_parser import (
    GemmaChannelTextParser,
)
from skulk.worker.runner.llm_inference.harmony_text_parser import HarmonyTextParser
from skulk.worker.runner.llm_inference.scaffolding_scrub import (
    StreamingScaffoldingScrub,
)
from skulk.worker.runner.llm_inference.think_text_parser import ThinkTextParser
from skulk.worker.runner.llm_inference.tool_parsers import declared_tool_calls
from skulk.worker.runner.llm_inference.tool_text_parser import (
    GenericDialect,
    generic_dialects_from_template,
    parse_tool_calls_with_remainder,
)
from skulk.worker.runner.served_concurrency import ServedConcurrentDispatch


def select_gguf_file(model_dir: Path) -> Path:
    """Pick the GGUF weights file to load from a staged model directory.

    Fallback for when the card does not pin a file (``gguf_file``): scans
    recursively, skips ``mmproj*`` projectors, and ranks by the same
    quant preference the card uses (``gguf_quant_rank``: a real quant over BF16),
    then basename, so this fallback agrees with the card's sizing
    (``gguf_shard_group_size``) and selection (``select_preferred_gguf``) and
    never silently loads the full-precision BF16. Raises ``FileNotFoundError``
    when the directory has no usable GGUF.
    """
    from skulk.shared.models.model_cards import gguf_quant_rank

    candidates = sorted(
        (
            path
            for path in model_dir.glob("**/*.gguf")
            if "mmproj" not in path.name.lower()
        ),
        key=lambda path: (gguf_quant_rank(path.name), path.name),
    )
    if not candidates:
        raise FileNotFoundError(f"no .gguf weights file found in {model_dir}")
    return candidates[0]


# Map a model card's vision family (``VisionCardConfig.model_type``) to the
# llama-cpp-python chat handler that knows how to splice that family's image
# features. ``MTMDChatHandler`` is the modern unified multimodal handler in
# current llama.cpp and the safe default for any family without a bespoke entry.
# Handler classes are resolved lazily (by name) so importing this module never
# requires the vision symbols, which only exist on a vision-capable build.
_VISION_HANDLER_BY_MODEL_TYPE: dict[str, str] = {
    "gemma4": "Gemma4ChatHandler",
    "gemma3": "Gemma4ChatHandler",
    "qwen-vl": "Qwen25VLChatHandler",
    "qwen2.5-vl": "Qwen25VLChatHandler",
    "qwen2_vl": "Qwen25VLChatHandler",
    "minicpm": "MiniCPMv26ChatHandler",
    "minicpmv": "MiniCPMv26ChatHandler",
    "llava": "Llava16ChatHandler",
    "llava-1.6": "Llava16ChatHandler",
    "llava-1.5": "Llava15ChatHandler",
    "moondream": "MoondreamChatHandler",
    "nanollava": "NanoLlavaChatHandler",
}


def _require_bounded_swa_support(llama_class: Callable[..., object]) -> None:
    """Fail closed when the installed binding cannot apply ``swa_full``.

    Older llama-cpp-python releases accept arbitrary keyword arguments and
    silently ignore ``swa_full``. Continuing on those builds would restore the
    runtime/admission mismatch this runner is required to prevent.
    """
    try:
        parameters = inspect.signature(llama_class).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "cannot verify llama-cpp-python bounded SWA support; install a "
            "build whose Llama constructor explicitly declares swa_full"
        ) from exc
    if "swa_full" not in parameters:
        raise RuntimeError(
            "installed llama-cpp-python does not explicitly support swa_full; "
            "refusing to load because full SWA cache can exceed admission"
        )


_DEFAULT_VISION_HANDLER: Final = "MTMDChatHandler"


def find_mmproj_file(model_dir: "Path") -> "Path | None":
    """Return the multimodal projector GGUF in a staged model dir, or ``None``.

    A vision GGUF repo ships its projector as a separate ``*mmproj*.gguf`` (kept
    by the download allow-list since #346). ``select_gguf_file`` deliberately
    skips it when picking the LM weights, so the runner locates it here to hand
    to the vision chat handler. Returns the first match (repos ship one), or
    ``None`` for a text-only model.
    """
    candidates = sorted(model_dir.glob("**/*.gguf"))
    for path in candidates:
        if "mmproj" in path.name.lower():
            return path
    return None


def _build_vision_chat_handler(model_type: str, mmproj_path: "Path") -> object | None:
    """Construct the llama-cpp-python vision chat handler for a model family.

    Resolves the handler class named by ``_VISION_HANDLER_BY_MODEL_TYPE`` (or the
    ``MTMDChatHandler`` default) from ``llama_cpp.llama_chat_format`` and builds
    it with the projector path. Returns ``None`` if the installed binding lacks
    the chosen handler (an older / non-vision build), so the caller can fail with
    a clear message rather than crash on import.
    """
    handler_name = _VISION_HANDLER_BY_MODEL_TYPE.get(
        model_type.lower(), _DEFAULT_VISION_HANDLER
    )
    import llama_cpp.llama_chat_format as chat_format

    handler_cls = getattr(chat_format, handler_name, None)
    if handler_cls is None:
        handler_cls = getattr(chat_format, _DEFAULT_VISION_HANDLER, None)
    if handler_cls is None:
        return None
    logger.info(
        f"vision: {handler_cls.__name__} clip_model_path={mmproj_path.name}"
    )
    return handler_cls(clip_model_path=str(mmproj_path), verbose=False)


def _image_data_uri(b64: str) -> str:
    """Wrap a raw base64 image as a ``data:`` URI llama.cpp's vision handler reads.

    Sniffs the format from the decoded magic bytes (PNG vs JPEG vs GIF vs WEBP)
    so the MIME label is accurate; defaults to ``image/png`` when unrecognized.
    The handler base64-decodes and re-sniffs anyway, so the label is advisory,
    but an accurate one avoids surprising a stricter decoder.
    """
    import base64

    mime = "image/png"
    try:
        head = base64.b64decode(b64[:24], validate=False)
        if head.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif head.startswith(b"GIF8"):
            mime = "image/gif"
        elif head[8:12] == b"WEBP":
            mime = "image/webp"
    except Exception:  # noqa: BLE001 - format sniff is best-effort, default png
        pass
    return f"data:{mime};base64,{b64}"


def _splice_images_into_messages(
    messages: list[dict[str, Any]], images: list[str]
) -> list[dict[str, Any]]:
    """Turn the MLX-shaped ``{"type": "image"}`` placeholders into llama.cpp's
    OpenAI ``image_url`` parts, pulling base64 data from ``images`` in order.

    The API renders ``chat_template_messages`` for the MLX path: image parts are
    bare ``{"type": "image"}`` placeholders and the actual base64 lives in the
    ordered ``task_params.images`` list (embedding fusion happens later for MLX).
    llama.cpp instead wants the image bytes inline in the message content as
    ``{"type": "image_url", "image_url": {"url": "data:..."}}``, which its vision
    chat handler decodes. Walk the messages and replace each placeholder with the
    next image (by position), leaving text parts untouched. Returns the messages
    unchanged when there are no images.
    """
    if not images:
        return messages
    image_iter = iter(images)
    spliced: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            spliced.append(message)
            continue
        new_parts: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                b64 = next(image_iter, None)
                if b64 is None:
                    # More placeholders than images: drop the stray placeholder
                    # rather than emit a malformed part.
                    continue
                new_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _image_data_uri(b64)},
                    }
                )
            else:
                new_parts.append(part)
        spliced.append({**message, "content": new_parts})
    return spliced


def messages_for_llama(task_params: TextGenerationTaskParams) -> list[dict[str, Any]]:
    """Build the chat-completion messages llama.cpp's chat template expects.

    Prefers ``chat_template_messages`` (already-rendered OpenAI-style dicts that
    the API populates on the chat path). When the request carries images, the
    MLX-shaped ``{"type": "image"}`` placeholders are rewritten into llama.cpp's
    inline ``image_url`` data-URI parts (see ``_splice_images_into_messages``) so
    a vision GGUF's chat handler receives the image bytes. Falls back to
    reconstructing a minimal message list from ``instructions`` + ``input`` when
    no rendered messages are present.
    """
    if task_params.chat_template_messages:
        return _splice_images_into_messages(
            task_params.chat_template_messages, task_params.images
        )
    messages: list[dict[str, Any]] = []
    if task_params.instructions:
        messages.append({"role": "system", "content": task_params.instructions})
    for message in task_params.input:
        role = getattr(message, "role", "user")
        content = getattr(message, "content", "")
        messages.append(
            {
                "role": role,
                "content": content if isinstance(content, str) else str(content),
            }
        )
    return messages


_HARMONY_CONTROL_TOKENS: Final = (
    "<|start|>",
    "<|end|>",
    "<|return|>",
    "<|message|>",
    "<|channel|>",
    "<|call|>",
    "<|constrain|>",
)


def _harmony_final_channel_text(content: str) -> str | None:
    """Return the concatenated text of the harmony ``final`` channel(s), or None.

    Walks the harmony control markers and collects only the body of the ``final``
    channel, so analysis (reasoning) and commentary/tool-call channels are
    dropped. Returns ``None`` when no ``final`` channel body is present (e.g. a
    truncated or commentary-only turn), letting the caller fall back rather than
    invent an answer.
    """
    final_parts: list[str] = []
    found_final = False
    in_body = False
    channel: str | None = None
    header_parts: list[str] = []
    index = 0
    length = len(content)
    while index < length:
        marker: str | None = None
        for token in _HARMONY_CONTROL_TOKENS:
            if content.startswith(token, index):
                marker = token
                break
        if marker is not None:
            if marker == "<|channel|>":
                in_body = False
                header_parts = []
            elif marker == "<|message|>":
                stripped = "".join(header_parts).strip()
                channel = stripped.split()[0] if stripped else None
                header_parts = []
                in_body = True
                if channel == "final":
                    found_final = True
            elif marker != "<|constrain|>":
                in_body = False
                channel = None
                header_parts = []
            index += len(marker)
            continue
        if in_body:
            if channel == "final":
                final_parts.append(content[index])
        else:
            header_parts.append(content[index])
        index += 1
    return "".join(final_parts) if found_final else None


def _harmony_history_text(content: str) -> str:
    """Reduce a raw harmony assistant turn to its replayable final-channel text.

    Only the ``final`` channel carries the user-facing answer, so analysis
    (reasoning) and commentary (tool-call plumbing) channels are dropped rather
    than replayed as assistant prose. A turn with a ``<|message|>`` body but no
    ``final`` channel is analysis-only or commentary/tool-call, so it reduces to
    an empty string instead of echoing reasoning or tool-call JSON into the next
    prompt. A turn with a stray/partial control marker and NO ``<|message|>`` at
    all carries no channel body (e.g. generation truncated right at a
    ``<|channel|>`` header): that is plain prose that happens to include a
    marker, so the control tokens are stripped and the surviving text kept rather
    than erasing genuine history. Either way no ``<|channel|>`` marker survives,
    which the gpt-oss template rejects.
    """
    final_text = _harmony_final_channel_text(content)
    if final_text is not None:
        return final_text
    if "<|message|>" in content:
        # A real (analysis/commentary/tool-call) channel body with no final:
        # drop it so reasoning/JSON is never replayed as assistant prose.
        return ""
    stripped = content
    for token in _HARMONY_CONTROL_TOKENS:
        stripped = stripped.replace(token, "")
    return stripped.strip()


def _sanitize_harmony_assistant_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Strip gpt-oss harmony channel markers from assistant history content.

    Apply ONLY when serving a gpt-oss (harmony) model: its llama.cpp chat
    template raises when an assistant message's ``content`` contains
    ``<|channel|>`` markers (it expects the analysis channel in a separate
    ``thinking`` field), which wedges every follow-up turn of a conversation that
    stored a raw, pre-parse assistant response. A client must never be able to
    break inference by echoing the model's own output format, so any marker-laden
    assistant content is reduced to safe, marker-free replay text (the final
    channel, see ``_harmony_history_text``). Content without markers (and
    non-string content, e.g. vision parts) is passed through untouched. Gating to
    harmony models keeps a normal llama.cpp model's literal ``<|channel|>`` text
    intact.
    """
    sanitized: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if (
            message.get("role") == "assistant"
            and isinstance(content, str)
            and "<|channel|>" in content
        ):
            message = {**message, "content": _harmony_history_text(content)}
        sanitized.append(message)
    return sanitized


@final
class TemplateKwargFormatter:
    """Inject chat-template kwargs into llama-cpp-python's Jinja render.

    ``create_chat_completion`` offers no channel for template kwargs (the
    served engines forward ``chat_template_kwargs`` to their servers; the
    in-process binding has no equivalent parameter), but the library's
    ``Jinja2ChatFormatter.__call__`` forwards its own ``**kwargs`` into the
    template render. Wrapping the formatter therefore gives the runner a
    per-request slot for controls the template itself defines, such as
    ``enable_thinking``. The runner's dispatch is strictly serial (width 1),
    so mutating the slot between requests is race-free.

    A kwarg the template never reads is inert in the render, so injecting
    into a template that ignores it changes nothing; the installer still
    gates on the template actually mentioning the control, to keep the
    handler swap off every model that cannot use it.
    """

    def __init__(self, inner: Callable[..., Any]) -> None:
        self._inner = inner
        self.template_kwargs: dict[str, Any] = {}

    def __call__(self, **kwargs: Any) -> Any:
        # The handler's own arguments (messages, tools, ...) must win over
        # the injected slot on any collision.
        return self._inner(**{**self.template_kwargs, **kwargs})


def gguf_chat_template(model: object) -> str | None:
    """The chat template a loaded GGUF carries, or None when it has none."""
    metadata = getattr(model, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    template = cast("dict[str, Any]", metadata).get("tokenizer.chat_template")
    return template if isinstance(template, str) else None


def install_template_kwarg_formatter(model: Any) -> TemplateKwargFormatter | None:
    """Install a kwarg-injecting default chat handler on a loaded ``Llama``.

    Rebuilds the model's default GGUF-template formatter exactly the way
    llama-cpp-python's own ``__init__`` does (same template, eos/bos token
    text, and stop token id), wrapped with the injection slot, and installs
    it as the ``chat_template.default`` handler. Only the default Jinja path
    is touched: a guessed family chat format or an explicit chat handler
    (vision) is never overridden, and a template that does not mention
    ``enable_thinking`` is left alone. Returns the wrapper whose
    ``template_kwargs`` the runner sets per request, or ``None`` when the
    model takes none of this (or the library's internals do not match, in
    which case the runner degrades loudly to the previous behavior).
    """

    try:
        import llama_cpp.llama_chat_format as llama_chat_format

        if getattr(model, "chat_format", None) != "chat_template.default":
            return None
        metadata = getattr(model, "metadata", None)
        if not isinstance(metadata, dict):
            # An internals mismatch, not a not-applicable model: the default
            # Jinja path was chosen, so metadata must exist. Raising routes
            # it through the loud degradation below.
            raise RuntimeError("Llama.metadata is not a dict")
        template = cast("dict[str, Any]", metadata).get("tokenizer.chat_template")
        if not isinstance(template, str):
            raise RuntimeError("tokenizer.chat_template missing from metadata")
        if "enable_thinking" not in template:
            return None
        eos_token_id = int(model.token_eos())
        bos_token_id = int(model.token_bos())
        eos_token = (
            model._model.token_get_text(eos_token_id)  # noqa: SLF001 - mirrors upstream __init__
            if eos_token_id != -1
            else ""
        )
        bos_token = (
            model._model.token_get_text(bos_token_id)  # noqa: SLF001 - mirrors upstream __init__
            if bos_token_id != -1
            else ""
        )
        formatter = llama_chat_format.Jinja2ChatFormatter(
            template=template,
            eos_token=eos_token,
            bos_token=bos_token,
            stop_token_ids=[eos_token_id],
        )
        wrapper = TemplateKwargFormatter(formatter)
        handlers = getattr(model, "_chat_handlers", None)
        if not isinstance(handlers, dict):
            raise RuntimeError("Llama._chat_handlers is not a dict")
        cast("dict[str, Any]", handlers)["chat_template.default"] = (
            llama_chat_format.chat_formatter_to_chat_completion_handler(wrapper)
        )
        return wrapper
    except Exception as error:  # noqa: BLE001 - degrade to the previous behavior
        logger.warning(
            "Thinking control unavailable on this llama.cpp build; "
            f"enable_thinking will be ignored in-process ({error})"
        )
        return None


def generation_kwargs(task_params: TextGenerationTaskParams) -> dict[str, Any]:
    """Translate Skulk task params into llama.cpp ``create_chat_completion`` kwargs."""
    kwargs: dict[str, Any] = {}
    if task_params.max_output_tokens is not None:
        kwargs["max_tokens"] = task_params.max_output_tokens
    if task_params.temperature is not None:
        kwargs["temperature"] = task_params.temperature
    if task_params.top_p is not None:
        kwargs["top_p"] = task_params.top_p
    if task_params.top_k is not None:
        kwargs["top_k"] = task_params.top_k
    if task_params.min_p is not None:
        kwargs["min_p"] = task_params.min_p
    if task_params.repetition_penalty is not None:
        kwargs["repeat_penalty"] = task_params.repetition_penalty
    if task_params.stop is not None:
        kwargs["stop"] = task_params.stop
    if task_params.seed is not None:
        kwargs["seed"] = task_params.seed
    # `top_logprobs` set alone implies a logprobs request (OpenAI semantics), so
    # enable logprobs for either signal, otherwise a top_logprobs-only request
    # would return none even on a logits_all-enabled node.
    if wants_logprobs(task_params.logprobs, task_params.top_logprobs):
        kwargs["logprobs"] = True
        if task_params.top_logprobs is not None:
            kwargs["top_logprobs"] = task_params.top_logprobs
    return kwargs


def tool_calls_from_message(message: dict[str, Any]) -> list[ToolCallItem]:
    """Extract Skulk ToolCallItems from a llama.cpp chat-completion message.

    llama.cpp returns OpenAI-shaped tool calls:
    ``{"tool_calls": [{"id", "type": "function", "function": {"name", "arguments"}}]}``
    where ``arguments`` is a JSON string. Returns [] when the message has none.
    """
    items: list[ToolCallItem] = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        name = function.get("name")
        if not name:
            continue
        item_kwargs: dict[str, Any] = {
            "name": name,
            "arguments": function.get("arguments") or "",
        }
        if call.get("id"):
            item_kwargs["id"] = call["id"]
        items.append(ToolCallItem(**item_kwargs))
    return items


def dropped_call_text(message: dict[str, Any]) -> str:
    """Render native calls as text, for calls that named no offered tool.

    When llama.cpp's own handler parses a call, the raw markup is gone from the
    message and ``content`` is null. Dropping such a call without putting
    anything in its place would answer the request with a successful blank
    message, so the call is re-serialized and delivered as content, which is
    what the text-recovered path does with a block naming no offered tool.
    """

    rendered = [
        json.dumps({"name": call.name, "arguments": call.arguments})
        for call in tool_calls_from_message(message)
    ]
    return "\n".join(rendered)


def offered_tool_calls_from_message(
    message: dict[str, Any], tools: list[dict[str, Any]] | None
) -> list[ToolCallItem]:
    """Native structured calls from llama.cpp, limited to the offered tools.

    llama.cpp's bundled chat handlers fill ``tool_calls`` themselves for the
    formats they recognize, and nothing there checks the name against the
    request. A model reaching for one of its own built-ins would otherwise
    reach the caller as a call they cannot run, which is the same rule the
    text-recovered path applies, and a request that offered no tools cannot
    produce one at all.
    """

    if not tools:
        return []
    return declared_tool_calls(tool_calls_from_message(message), tools)


def _logprob_fields(
    choice: dict[str, Any],
) -> tuple[float | None, list[TopLogprobItem] | None]:
    """Pull (logprob, top_logprobs) for one streamed token from a chat chunk.

    llama.cpp mirrors the OpenAI chat-logprobs shape:
    ``choice["logprobs"]["content"] = [{"token", "logprob", "top_logprobs": [...]}]``.
    Best-effort: any shape mismatch yields ``(None, None)`` so a logprobs request
    never breaks generation. A streamed chunk carries one content entry.
    """
    try:
        content = (choice.get("logprobs") or {}).get("content") or []
        if not content:
            return (None, None)
        entry = content[0]
        top = [
            TopLogprobItem(
                token=t["token"], logprob=t["logprob"], bytes=t.get("bytes")
            )
            for t in (entry.get("top_logprobs") or [])
        ] or None
        return (entry.get("logprob"), top)
    except (KeyError, TypeError, IndexError):
        return (None, None)


def _logits_all_enabled() -> bool:
    """Whether to load the model with ``logits_all=True`` (enables logprobs).

    llama-cpp-python gates all logprobs behind ``logits_all=True`` at model
    construction, and the runner is loaded once but serves logprobs per request,
    so the flag cannot be toggled per request.

    Defaults **off**. ``logits_all=True`` makes llama.cpp pre-allocate a logits
    buffer of ``n_ctx * vocab * 4`` bytes up front, which at a large context is
    enormous (e.g. 131072 * 152064 * 4 = 74 GiB for a Qwen2.5 vocab) and OOMs the
    node on load. So logprobs is opt-in via ``SKULK_LLAMA_CPP_LOGITS_ALL=1``, and
    when on the context is further capped (see ``_logits_all_n_ctx``) so the
    buffer stays bounded. With it off a logprobs request degrades to a clear
    error. Either way the serving context window is bounded by the instance's
    admission ceiling (see ``serving_n_ctx``), never the model's full trained
    context.
    """
    return os.getenv("SKULK_LLAMA_CPP_LOGITS_ALL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _flash_attn_enabled() -> bool:
    """Whether to load the model with Flash Attention (defaults **on**).

    Flash Attention is the modern llama.cpp default and matters most for models
    whose per-layer V embeddings differ (gemma's interleaved sliding-window
    attention): without it llama.cpp pads the V cache and falls back to a
    full-size SWA cache, wasting VRAM and slowing attention. With it the SWA
    cache sizes correctly and the padding goes away. It is a load-time
    construction flag (cannot be toggled per request), so it is a node-local
    knob: default on, set ``SKULK_LLAMA_CPP_FLASH_ATTN=0`` to disable on a
    backend whose build lacks Flash Attention kernels.
    """
    return os.getenv("SKULK_LLAMA_CPP_FLASH_ATTN", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def wants_logprobs(logprobs: bool, top_logprobs: int | None) -> bool:
    """Whether a request is asking for per-token logprobs.

    A client may signal it either with ``logprobs=true`` or by setting
    ``top_logprobs`` alone (OpenAI treats the latter as a logprobs request), so
    either implies logprobs are wanted.
    """
    return logprobs or top_logprobs is not None


def logprobs_unavailable_error(
    logprobs: bool, top_logprobs: int | None, logits_all_on: bool
) -> str | None:
    """Clear error message when logprobs are requested but cannot be produced.

    Returns the message to fail the request with when a client asked for
    per-token logprobs (via ``logprobs`` or ``top_logprobs``) but the runner
    loaded the model without ``logits_all`` (the default), or ``None`` when the
    request can proceed. Surfacing this as a clear error (#385) avoids silently
    returning a stream with empty logprobs.
    """
    if wants_logprobs(logprobs, top_logprobs) and not logits_all_on:
        return (
            "Per-token logprobs are unavailable on this llama.cpp node: they "
            "require loading the model with logits_all=True (a large "
            "pre-allocated logits buffer), which is off by default. Set "
            "SKULK_LLAMA_CPP_LOGITS_ALL=1 on the serving node to enable them "
            "(and optionally bound the buffer with "
            "SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX)."
        )
    return None


def _logits_all_n_ctx() -> int:
    """Context cap (tokens) to use when ``logits_all`` is on, to bound the buffer.

    The ``logits_all`` logits buffer is ``n_ctx * vocab * 4`` bytes, so it must
    not ride a large context. This caps it to a modest window (default 8192,
    override with ``SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX``): at an ~150k vocab that is
    ~5 GiB, the price of opting into logprobs.
    """
    raw = os.getenv("SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX", "8192")
    try:
        value = int(raw)
    except ValueError:
        value = 8192
    return value if value > 0 else 8192


def serving_n_ctx(context_token_limit: int | None, logits_all: bool) -> int:
    """Load-time context window (tokens) for a served engine.

    Shared by the served engines that commit a fixed context window at load:
    in-process ``llama_cpp`` and ``llama_server`` allocate the whole KV cache up
    front from ``n_ctx``, and ``vllm`` passes the returned value as ``vllm serve
    --max-model-len`` (the max sequence length the loaded server accepts). Unlike
    MLX, which grows KV per request, this window must be a value placement actually
    reserved
    memory for. That value is the instance's stamped
    ``context_token_limit`` (``instance_context_token_limit``): the largest context
    that fits the hosting node's working set after weights and overhead, capped at
    the model's own advertised maximum -- and, for a gguf instance on a node WITHOUT
    discrete VRAM, conservatively clamped back to ``KV_CONTEXT_BUDGET_TOKENS`` (that
    node's fit is derived from static ram_total but load competes with live
    ram_available, so a larger window could OOM; see ``instance_context_token_limit``).
    Because placement admits a node against the SAME working set (VRAM on a GPU node)
    that this ceiling is derived from, loading the whole KV cache at this window fits
    by construction. On an admitted node the
    fit is >= ``KV_CONTEXT_BUDGET_TOKENS`` (the admission floor), so the window is
    too -- EXCEPT when the model's own advertised max context is smaller, in which
    case it serves that smaller max (a 4k-context model serves 4k). When the fit is
    uncomputable for a gguf card (no ``num_key_value_heads``, missing memory, or an
    RPC-donor shard), ``instance_context_token_limit`` clamps the stamped ceiling
    back to the budget floor so this never preallocates a fictitious window and
    OOMs the node on load.

    This replaces the previous fixed clamp to ``KV_CONTEXT_BUDGET_TOKENS`` (8192),
    which made a served model unusable for real-context work (a whole codebase does
    not fit in 8192 tokens). ``n_ctx=0`` (the model's full trained context, e.g.
    gemma-4's 128k, which OOM-killed the worker on load) is still never used; the
    memory-fit ceiling is the cap.

    Falls back to ``KV_CONTEXT_BUDGET_TOKENS`` only when no ceiling was stamped
    (missing memory info), and is additionally bounded by the logits-buffer window
    when ``logits_all`` is on (that buffer scales with ``n_ctx``).

    NOTE (KV dtype, #584): the fit that sizes ``context_token_limit`` assumes fp16
    KV (``KV_DTYPE_BYTES``). If KV-cache quantization is ever enabled at the runner,
    that same estimate must use the quantized bytes-per-token or this window would
    be sized against the wrong footprint.
    """
    ceiling = (
        context_token_limit
        if context_token_limit and context_token_limit > 0
        else KV_CONTEXT_BUDGET_TOKENS
    )
    if logits_all:
        return min(ceiling, _logits_all_n_ctx())
    return ceiling


def map_finish_reason(
    reason: str | None,
) -> Literal["stop", "length", "content_filter"] | None:
    """Map a llama.cpp finish reason onto Skulk's TokenChunk finish reasons."""
    if reason is None:
        return None
    if reason == "length":
        return "length"
    # llama.cpp uses "stop" for both EOS and stop-string hits.
    return "stop"


class Runner(ServedConcurrentDispatch):
    """Single-node llama.cpp text-generation runner.

    Lifecycle mirrors the embeddings runner: it skips ``ConnectToGroup`` and
    ``StartWarmup`` (no ring), loads on ``LoadModel``, and serves
    ``TextGeneration`` by streaming tokens.

    Dispatch runs through ``ServedConcurrentDispatch`` at **width 1** (#692).
    That is not for parallelism -- ``llama_cpp_python``'s ``Llama`` object is
    not safe for concurrent generation, so generations stay strictly serial --
    it is for the admission machinery the served engines already proved:
    ack-on-accept before backpressure, a bounded number of admitted
    generations, lock-guarded cancellation, stale-``CANCEL_ALL`` hygiene, and
    the #596 admission stamp that lets the performance-envelope registry see
    this path at all. Raising the width later is a knob-turn plus a memory
    conversation, not a rewrite.
    """

    def __init__(
        self,
        bound_instance: BoundInstance,
        event_sender: MpSender[Event],
        task_receiver: MpReceiver[Task],
        cancel_receiver: MpReceiver[TaskId],
        context_token_limit: int | None = None,
    ):
        self.event_sender = event_sender
        self.task_receiver = task_receiver
        self.cancel_receiver = cancel_receiver
        self.bound_instance = bound_instance
        # Static per-instance context ceiling for request admission (#145),
        # computed by the worker from gossiped node memory before spawn. Only a
        # lower-bound clamp on the load-time KV window here: the window is the
        # placement KV budget, not this (larger) ceiling, so the up-front KV cache
        # never exceeds the memory placement reserved (see serving_n_ctx).
        self.context_token_limit = context_token_limit
        self.instance, self.runner_id, self.shard_metadata = (
            bound_instance.instance,
            bound_instance.bound_runner_id,
            bound_instance.bound_shard,
        )
        if self.shard_metadata.world_size != 1:
            raise RuntimeError(
                "llama.cpp runner requires single-node placement, got "
                f"world_size={self.shard_metadata.world_size}"
            )
        self.setup_start_time = time.time()
        self.cancelled_tasks: set[TaskId] = set()
        self.seen: set[TaskId] = set()
        self.model: Any = None
        # Set at load for text models whose GGUF template reads
        # enable_thinking; carries per-request thinking control into the
        # template render (see TemplateKwargFormatter).
        self._thinking_formatter: TemplateKwargFormatter | None = None
        # Which Generic-family tool dialects this model's template writes,
        # read once from the GGUF at load; None when it names none of them.
        self._generic_tool_dialects: frozenset[GenericDialect] | None = None
        self.current_status: RunnerStatus = RunnerIdle()
        # Width 1: the in-process Llama object cannot generate concurrently.
        # The mixin still bounds admitted work and stamps admission concurrency.
        self._init_concurrent_dispatch(
            max_concurrency=1, thread_name_prefix="llama-cpp-gen"
        )
        logger.info("llama.cpp runner created")
        self.update_status(RunnerIdle())

    def update_status(self, status: RunnerStatus) -> None:
        self.current_status = status
        self.event_sender.send(
            RunnerStatusUpdated(
                runner_id=self.runner_id, runner_status=self.current_status
            )
        )

    def send_task_status(self, task: Task, status: TaskStatus) -> None:
        self.event_sender.send(
            TaskStatusUpdated(task_id=task.task_id, task_status=status)
        )

    def acknowledge_task(self, task: Task) -> None:
        record_runner_phase(
            "task_submission",
            event="task_acknowledged",
            detail=task.__class__.__name__,
            task_id=task.task_id,
        )
        self.event_sender.send(TaskAcknowledged(task_id=task.task_id))

    def main(self) -> None:
        # Width-1 concurrent dispatch (#692): the shared loop keeps generations
        # strictly serial (the Llama object requires it) while bounding admitted
        # work, guarding cancellation behind locks, and stamping each task's
        # admission concurrency for the performance-envelope tap. LoadModel and
        # Shutdown run inline on the dispatch thread.
        self.run_dispatch_loop()

    def _ensure_server_alive(self) -> None:
        """No-op: there is no server subprocess to poll.

        The served engines use this hook to detect an external server that died
        between requests. This engine runs in-process, where a native llama.cpp
        crash takes the whole runner process with it and the supervisor observes
        the exit directly, so there is nothing separate to check.
        """

    def _teardown_server(self) -> None:
        """Release the in-process model on shutdown or loop exit."""
        self.model = None
        record_runner_phase("shutdown_cleanup", event="model_released")

    def handle_task(self, task: Task) -> None:
        # TextGeneration and Shutdown are handled directly by the concurrent
        # dispatch loop (ServedConcurrentDispatch); this serves the inline
        # lifecycle path (LoadModel).
        match task:
            case LoadModel() if isinstance(self.current_status, RunnerIdle):
                self._load_model(task)
            case _:
                raise RuntimeError(
                    f"llama.cpp runner received unsupported task "
                    f"{task.__class__.__name__} in status "
                    f"{self.current_status.__class__.__name__}"
                )

    def _load_model(self, task: Task) -> None:
        self.update_status(RunnerLoading())
        self.acknowledge_task(task)

        from llama_cpp import Llama  # pyright: ignore[reportAttributeAccessIssue]

        from skulk.download.download_utils import (
            build_model_path,
            resolve_artifact_file,
        )

        _require_bounded_swa_support(Llama)

        card = self.shard_metadata.model_card
        model_id = card.model_id
        model_dir = build_model_path(
            ModelId(model_id),
            card.source_revision,
            card.artifact_bundle.root if card.artifact_bundle is not None else None,
        )
        # Load the exact file the card pinned at creation (the selected quant);
        # fall back to scanning if it's absent (older card / manual staging), so
        # download, sizing, and loading stay in agreement.
        pinned = self.shard_metadata.model_card.gguf_file
        gguf_path: Path | None = None
        if pinned:
            try:
                gguf_path = resolve_artifact_file(
                    model_dir,
                    card.artifact_bundle.root
                    if card.artifact_bundle is not None
                    else None,
                    pinned,
                )
            except (FileNotFoundError, ValueError):
                logger.warning(
                    f"card gguf_file {pinned!r} is missing or outside the model "
                    f"dir; scanning {model_dir} instead"
                )
        if gguf_path is None:
            gguf_path = select_gguf_file(model_dir)
        # n_gpu_layers=-1 offloads every layer to the GPU backend the binding was
        # built with (Vulkan/ROCm/CUDA). n_ctx is bounded by the KV budget
        # placement reserved (never 0/full-context nor the larger admission
        # ceiling, either of which OOM-kills the node on a large-context model --
        # see serving_n_ctx). Sliding-window attention must remain bounded: the
        # shared estimator conservatively accounts for that mode, while
        # llama-cpp-python defaults swa_full to true and can otherwise allocate a
        # full-context cache for every sliding layer. logits_all (logprobs,
        # opt-in) further bounds n_ctx because it pre-allocates an n_ctx*vocab*4
        # logits buffer. See _logits_all_enabled / _logits_all_n_ctx.
        logits_all = _logits_all_enabled()
        n_ctx = serving_n_ctx(self.context_token_limit, logits_all)
        # Vision GGUF (#128): when the card declares a vision config, load the
        # multimodal projector via the family's chat handler so image inputs are
        # spliced server-side by llama.cpp. Text-only cards take the plain path.
        vision = self.shard_metadata.model_card.vision
        chat_handler: object | None = None
        if vision is not None:
            mmproj_path = find_mmproj_file(model_dir)
            if mmproj_path is None:
                raise RuntimeError(
                    f"vision model {model_id} declares a vision config but no "
                    f"mmproj projector GGUF was found in {model_dir}; the "
                    "projector download may have failed"
                )
            chat_handler = _build_vision_chat_handler(vision.model_type, mmproj_path)
            if chat_handler is None:
                raise RuntimeError(
                    f"vision model {model_id} needs a llama.cpp vision chat "
                    f"handler for model_type={vision.model_type!r}, but the "
                    "installed llama-cpp-python build exposes none"
                )
        flash_attn = _flash_attn_enabled()
        logger.info(
            f"loading GGUF {gguf_path.name} for {model_id} "
            f"(n_ctx={n_ctx}, logits_all={logits_all}, flash_attn={flash_attn}, "
            f"swa_full={LLAMA_CPP_FULL_SWA_CACHE}, vision={vision is not None})"
        )
        with runner_phase(
            "load_model",
            detail="llama_cpp_construct",
            task_id=task.task_id,
            attrs={
                "gguf_file": gguf_path.name,
                "n_ctx": n_ctx,
                "logits_all": logits_all,
                "flash_attn": flash_attn,
                "swa_full": LLAMA_CPP_FULL_SWA_CACHE,
                "vision": vision is not None,
            },
        ):
            self.model = Llama(
                model_path=str(gguf_path),
                n_gpu_layers=-1,
                n_ctx=n_ctx,
                logits_all=logits_all,
                flash_attn=flash_attn,
                swa_full=LLAMA_CPP_FULL_SWA_CACHE,
                verbose=False,
                chat_handler=chat_handler,
            )
        self._generic_tool_dialects = generic_dialects_from_template(
            gguf_chat_template(self.model)
        )
        if chat_handler is None:
            # Text path only: a vision chat handler owns its own rendering
            # and must not be swapped out from under the projector.
            self._thinking_formatter = install_template_kwarg_formatter(self.model)
        self.current_status = RunnerReady()
        record_runner_phase("idle", event="runner_ready", task_id=task.task_id)
        logger.info(
            f"llama.cpp runner ready in {time.time() - self.setup_start_time:.1f}s"
        )

    def _generate(self, task: Task) -> None:
        assert isinstance(task, TextGeneration)
        # Acknowledgement and the Ready<->Running transitions are owned by the
        # dispatch loop (ServedConcurrentDispatch): it acks on admission and
        # flips status around the in-flight count, ordering Ready after the
        # terminal task status exactly as the supervisor asserts.
        assert self.model is not None
        # In-flight captured at THIS task's admission on the dispatch loop, for
        # the performance-envelope tap (#596). At width 1 this is always 1 --
        # which is precisely the ground truth the envelopes need from a serial
        # engine, along with the serving node/backend stamp (#692).
        admission_in_flight = self._admission_concurrency(task.task_id)
        if self._is_cancelled(task.task_id):
            logger.info(f"llama.cpp generation skipped (cancelled): {task.task_id}")
            return

        model_id = self.shard_metadata.model_card.model_id
        command_id = task.command_id
        messages = messages_for_llama(task.task_params)
        # gpt-oss only: a harmony assistant turn whose content still carries raw
        # <|channel|> markers (captured before output parsing, or echoed by a
        # client) makes llama.cpp's gpt-oss template reject the whole request, so
        # reduce such history to safe marker-free text. Gated to harmony models so
        # a normal model's literal <|channel|> text is left intact. Covers the
        # tools path too: _generate_with_tools is handed these same messages.
        if self._is_harmony_model():
            messages = _sanitize_harmony_assistant_messages(messages)
        kwargs = generation_kwargs(task.task_params)
        if self._thinking_formatter is not None:
            # Set (or cleared) for every request, so one request's thinking
            # control can never leak into the next. Covers the tools path
            # too: _generate_with_tools renders through the same handler.
            enable_thinking = task.task_params.enable_thinking
            self._thinking_formatter.template_kwargs = (
                {"enable_thinking": enable_thinking}
                if enable_thinking is not None
                else {}
            )

        want_logprobs = wants_logprobs(
            task.task_params.logprobs, task.task_params.top_logprobs
        )

        record_runner_phase(
            "task_submission",
            event="submit_text_generation",
            task_id=task.task_id,
            command_id=str(command_id),
            attrs={"tools": bool(task.task_params.tools)},
        )
        try:
            # Fail loud when logprobs are requested but the model was not loaded
            # with logits_all (#385): llama-cpp-python gates ALL logprobs behind
            # logits_all=True at construction, which the runner leaves off by
            # default because the pre-allocated logits buffer is huge. Without
            # this guard the request would "succeed" with silently-empty
            # logprobs; instead surface a clear, actionable error (it propagates
            # to the client as an ErrorChunk via the handler below).
            logprobs_error = logprobs_unavailable_error(
                task.task_params.logprobs,
                task.task_params.top_logprobs,
                _logits_all_enabled(),
            )
            if logprobs_error is not None:
                raise RuntimeError(logprobs_error)

            # Tool calling can't be streamed token-by-token usefully (the caller
            # wants the assembled call), and accumulating OpenAI tool-call deltas
            # is fragile; run it non-streamed and emit one ToolCallChunk.
            if task.task_params.tools:
                record_runner_phase(
                    "decode_stream",
                    event="request_started",
                    task_id=task.task_id,
                    command_id=str(command_id),
                )
                self._generate_with_tools(task, messages, kwargs, model_id, command_id)
                # Same observed-cancellation rule as the streaming path: a task
                # cancelled during the non-streamed tool call must not be
                # recorded as a completion. _was_cancelled reads without
                # draining, so a cancel that lost the race stays unobserved.
                tools_cancelled = self._was_cancelled(task.task_id)
                record_runner_phase(
                    "cancel_observed" if tools_cancelled else "completion",
                    event="generation_finished",
                    task_id=task.task_id,
                    command_id=str(command_id),
                )
                return

            # A reasoning model's markers arrive as literal text in the content
            # delta (llama.cpp detokenizes them), so without parsing, the raw
            # gpt-oss `<|channel|>analysis...final...|>` scaffolding or a `<think>`
            # block leaks into the answer and reasoning is never split out.
            # Reparse the marker stream from strings (the MLX engine does the
            # token-level equivalent) so reasoning lands in reasoning_content and
            # content is clean.
            reasoning_parser = self._reasoning_text_parser(
                thinking_disabled=self._thinking_disabled_for(task.task_params)
            )

            # Reasoning parsing re-chunks the stream into pieces that no longer
            # align 1:1 with the source tokens, so per-token logprobs can't be
            # carried faithfully. Rather than silently return empty logprobs (the
            # exact no-silent-empty contract #385 enforces), fail loud when both
            # are requested.
            if reasoning_parser is not None and want_logprobs:
                raise RuntimeError(
                    "Per-token logprobs are not supported for reasoning models "
                    "(gpt-oss harmony or <think>-delimited) on the llama.cpp "
                    "engine: reasoning parsing re-chunks the stream, so logprobs "
                    "cannot be aligned to tokens. Retry without "
                    "logprobs/top_logprobs."
                )

            record_runner_phase(
                "decode_stream",
                event="request_started",
                task_id=task.task_id,
                command_id=str(command_id),
            )
            clock = StreamStatsClock()
            stream = self.model.create_chat_completion(
                messages=messages, stream=True, **kwargs
            )
            # KV position when the first piece arrives == evaluated prompt
            # size; token-level truth that text-chunk counting lacks (the
            # binding buffers multi-byte UTF-8 into combined deltas).
            position_at_first_piece: int | None = None

            def read_kv_position() -> int:
                # getattr so a binding attribute rename degrades stats to
                # the piece-count fallback instead of failing generation.
                raw_position = getattr(self.model, "n_tokens", 0)
                return raw_position if isinstance(raw_position, int) else 0

            def final_stats() -> GenerationStats:
                prompt_tokens, generation_tokens = resolve_stream_token_counts(
                    context_tokens=read_kv_position(),
                    position_at_first_piece=position_at_first_piece,
                    pieces=clock.pieces,
                )
                # Stamp runner ground truth (#596/#692) so the API's
                # performance-envelope tap can attribute this generation; this
                # path previously never stamped, leaving the registry blind to
                # the in-process engine.
                return self.stamp_runner_stats(
                    clock.stats(
                        prompt_tokens=prompt_tokens,
                        generation_tokens=generation_tokens,
                    ),
                    admission_in_flight,
                )

            emitted_finish = False
            # The binding reports no thinking count; it is counted from the
            # thinking text when the reply ends.
            thinking = ReasoningText()

            def final_usage(stats: GenerationStats) -> Usage | None:
                return usage_with_reasoning(
                    stats, thinking.count(self._count_text_tokens)
                )

            # With no tools offered neither llama.cpp's native handler nor the
            # text-recovery branch runs, so a model writing a call anyway would
            # leak its dialect markers as content (#889); scrub them, the same
            # invariant the MLX path enforces with emit_calls=False. Logprobs
            # requests are exempt: rewriting a token chunk's text would detach
            # it from the per-token logprob it carries.
            scrub = (
                StreamingScaffoldingScrub()
                if not task.task_params.tools and not want_logprobs
                else None
            )
            for chunk in stream:
                if self._is_cancelled(task.task_id):
                    logger.info(f"llama.cpp generation cancelled: {task.task_id}")
                    break
                choice = chunk["choices"][0]
                raw_content = choice.get("delta", {}).get("content")
                if raw_content is not None:
                    if position_at_first_piece is None:
                        position_at_first_piece = read_kv_position()
                    clock.mark_piece()
                text = raw_content or ""
                finish = map_finish_reason(choice.get("finish_reason"))
                logprob, top_logprobs = (
                    _logprob_fields(choice) if want_logprobs else (None, None)
                )

                if reasoning_parser is not None:
                    for clean_text, is_thinking in reasoning_parser.feed(text):
                        if is_thinking:
                            thinking.add(clean_text)
                        if not is_thinking and scrub is not None:
                            clean_text = scrub.feed(clean_text)
                            if not clean_text:
                                continue
                        self._send_token_chunk(
                            command_id, model_id, clean_text, is_thinking=is_thinking
                        )
                    if finish is not None:
                        for clean_text, is_thinking in reasoning_parser.flush():
                            if is_thinking:
                                thinking.add(clean_text)
                            if not is_thinking and scrub is not None:
                                clean_text = scrub.feed(clean_text)
                                if not clean_text:
                                    continue
                            self._send_token_chunk(
                                command_id,
                                model_id,
                                clean_text,
                                is_thinking=is_thinking,
                            )
                        if scrub is not None:
                            tail = scrub.flush()
                            if tail:
                                self._send_token_chunk(command_id, model_id, tail)
                        emitted_finish = True
                        stats = final_stats()
                        self._send_token_chunk(
                            command_id,
                            model_id,
                            "",
                            finish_reason=finish,
                            stats=stats,
                            usage=final_usage(stats),
                        )
                    continue

                if scrub is not None:
                    text = scrub.feed(text)
                    if finish is not None:
                        text += scrub.flush()
                if not text and finish is None and logprob is None:
                    continue
                emitted_finish = emitted_finish or finish is not None
                self.event_sender.send(
                    ChunkGenerated(
                        command_id=command_id,
                        chunk=TokenChunk(
                            model=model_id,
                            text=text,
                            token_id=-1,  # llama.cpp chat stream does not expose ids
                            usage=None,
                            finish_reason=finish,
                            logprob=logprob,
                            top_logprobs=top_logprobs,
                            stats=final_stats() if finish is not None else None,
                        ),
                    )
                )
            # Guarantee a terminal chunk on normal completion so the consumer's
            # stream closes even if llama.cpp ended without an explicit finish.
            if not emitted_finish and not self._is_cancelled(task.task_id):
                # Flush any tail the harmony parser was holding back (a partial
                # marker, or final-channel text not yet released) before closing,
                # so a stream that ends without a finish_reason doesn't truncate.
                if reasoning_parser is not None:
                    for clean_text, is_thinking in reasoning_parser.flush():
                        if is_thinking:
                            thinking.add(clean_text)
                        if not is_thinking and scrub is not None:
                            clean_text = scrub.feed(clean_text)
                            if not clean_text:
                                continue
                        self._send_token_chunk(
                            command_id, model_id, clean_text, is_thinking=is_thinking
                        )
                if scrub is not None:
                    tail = scrub.flush()
                    if tail:
                        self._send_token_chunk(command_id, model_id, tail)
                stats = final_stats()
                self.event_sender.send(
                    ChunkGenerated(
                        command_id=command_id,
                        chunk=TokenChunk(
                            model=model_id,
                            text="",
                            token_id=-1,
                            usage=final_usage(stats),
                            finish_reason="stop",
                            stats=stats,
                        ),
                    )
                )
        except Exception as exc:
            record_runner_phase(
                "error",
                event="generation_failed",
                detail=f"{type(exc).__name__}: {exc}",
                task_id=task.task_id,
                command_id=str(command_id),
            )
            logger.opt(exception=exc).warning("llama.cpp generation failed")
            self.event_sender.send(
                ChunkGenerated(
                    command_id=command_id,
                    chunk=ErrorChunk(model=model_id, error_message=str(exc)),
                )
            )
        else:
            # Only cancellations OBSERVED during execution: _was_cancelled reads
            # the shared set without draining the pipe, so a cancel that loses
            # the race with completion cannot retroactively flip a finished
            # task. The dispatch loop's done-callback applies the same rule to
            # the terminal task status.
            was_cancelled = self._was_cancelled(task.task_id)
            record_runner_phase(
                "cancel_observed" if was_cancelled else "completion",
                event="generation_finished",
                task_id=task.task_id,
                command_id=str(command_id),
            )

    def _is_harmony_model(self) -> bool:
        """Whether this runner serves a gpt-oss (harmony-format) model.

        gpt-oss output carries OpenAI harmony channel markers that must be parsed
        out of the streamed text (see ``_generate``). Detection mirrors the MLX
        path via the resolved capability profile, so a single check covers every
        gpt-oss variant rather than matching model-id substrings here.
        """
        card = self.shard_metadata.model_card
        try:
            profile = resolve_model_capability_profile(card.model_id, model_card=card)
        except Exception as exc:  # noqa: BLE001 - an unresolvable card is just not gpt-oss
            # Never crash generation on capability resolution: now that the
            # harmony history sanitize runs before the tool branch in _generate,
            # the tool path resolves the profile too. A card we cannot resolve is
            # treated as non-harmony (harmony-specific handling skipped) rather
            # than raising. Log it so a real resolution regression (which would
            # silently disable gpt-oss parsing) is still visible.
            logger.opt(exception=exc).warning(
                f"capability resolution failed for {card.model_id}; "
                "treating as non-harmony"
            )
            return False
        return profile.output_parser == OutputParserType.GptOss

    def _thinking_disabled_for(
        self, task_params: TextGenerationTaskParams
    ) -> bool:
        """Whether this request's prompt rendered with thinking pre-closed.

        True only when BOTH hold: the template-kwarg formatter is installed
        (so the injection actually reaches the render) and the request asked
        for thinking off. A control-less template or a failed install leaves
        the prompt in its usual mid-reasoning shape, whatever the request
        said.
        """

        return (
            self._thinking_formatter is not None
            and task_params.enable_thinking is False
        )

    def _reasoning_text_parser(
        self,
        *,
        thinking_disabled: bool = False,
    ) -> HarmonyTextParser | ThinkTextParser | GemmaChannelTextParser | None:
        """Pick the string reasoning parser for this model's output format.

        llama.cpp hands back already-detokenized strings, so the reasoning/content
        split the MLX engine does at the token level must be redone here from
        text. gpt-oss (harmony channel markers) uses :class:`HarmonyTextParser`; a
        token-delimited ``<think>``/``</think>`` reasoning model (e.g. Qwen3.5)
        uses :class:`ThinkTextParser`; a channel-delimited reasoning model
        (Gemma 4) uses :class:`GemmaChannelTextParser`, without which its
        thought channel reaches ``visible_text`` and a call the model only
        contemplated could be recovered as executable; anything else returns
        ``None`` so the text
        passes through untouched. A card we cannot resolve is treated as
        unparsed (logged, never raised) so generation stays best-effort.

        ``thinking_disabled`` says this request rendered with
        ``enable_thinking=false`` through the installed template-kwarg
        formatter, which makes the prompt PRE-CLOSE the think block instead of
        opening it: the generation then starts OUTSIDE thinking, and a parser
        assuming the usual mid-reasoning start would misroute the whole plain
        answer into ``reasoning_content`` (and starve tool recovery of its
        visible text).
        """
        card = self.shard_metadata.model_card
        try:
            profile = resolve_model_capability_profile(card.model_id, model_card=card)
        except Exception as exc:  # noqa: BLE001 - unresolved card just means no parser
            logger.opt(exception=exc).warning(
                f"capability resolution failed for {card.model_id}; "
                "streaming output without reasoning parsing"
            )
            return None
        if profile.output_parser == OutputParserType.GptOss:
            return HarmonyTextParser()
        if profile.thinking_format == ReasoningFormat.ChannelDelimited:
            return GemmaChannelTextParser()
        if profile.thinking_format == ReasoningFormat.TokenDelimited:
            # The reasoning chat template pre-fills the opening <think> in the
            # prompt (not the output), so the stream begins mid-reasoning and
            # only </think> appears -- unless this request disabled thinking
            # through the template, which pre-closes the block instead. The
            # parser stays installed either way: a model that opens a literal
            # <think> in its output is still split correctly.
            return ThinkTextParser(starts_in_thinking=not thinking_disabled)
        return None

    def _count_text_tokens(self, text: str) -> int:
        """Count a text's tokens with the loaded model's own tokenizer.

        Reads the vocabulary only, so it is safe beside a generation.

        Args:
            text: The text to count.

        Returns:
            The number of tokens, without the tokenizer's special tokens.
        """
        tokens = self.model.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        return len(tokens)

    def _send_token_chunk(
        self,
        command_id: CommandId,
        model_id: ModelId,
        text: str,
        *,
        is_thinking: bool = False,
        finish_reason: Literal["stop", "length", "content_filter"] | None = None,
        stats: GenerationStats | None = None,
        usage: Usage | None = None,
    ) -> None:
        """Emit one harmony-parsed token chunk; skip empty non-terminal chunks."""
        if not text and finish_reason is None:
            return
        self.event_sender.send(
            ChunkGenerated(
                command_id=command_id,
                chunk=TokenChunk(
                    model=model_id,
                    text=text,
                    token_id=-1,  # llama.cpp chat stream does not expose ids
                    usage=usage,
                    finish_reason=finish_reason,
                    is_thinking=is_thinking,
                    stats=stats,
                ),
            )
        )

    def _generate_with_tools(
        self,
        task: TextGeneration,
        messages: list[dict[str, Any]],
        kwargs: dict[str, Any],
        model_id: ModelId,
        command_id: CommandId,
    ) -> None:
        """Serve a tool-enabled request (non-streamed) and emit a terminal chunk.

        Passes the request's ``tools`` to llama.cpp. If a tool call is present
        (either parsed natively by llama.cpp or recovered from a reasoning
        model's text, #416), emits a single ``ToolCallChunk``. Otherwise the
        model answered in prose: for a reasoning model the answer is streamed
        through the reasoning parser (reasoning -> reasoning_content, answer ->
        clean content) as a short sequence of ``TokenChunk``s ending in a
        terminal chunk; for a plain model it is one terminal ``TokenChunk``.
        Either way a terminal chunk closes the consumer's stream.

        Cancellation: unlike the streaming path (which checks per token), the
        tool call runs through one blocking ``create_chat_completion`` that
        cannot be interrupted mid-flight. So cancellation is honored at the two
        boundaries around it: skip the (possibly long) call entirely if the task
        is already cancelled, and suppress the result if a cancel landed while it
        ran. In both cases nothing is emitted and ``main`` reads the drained
        cancellation to mark the task ``Cancelled`` rather than ``Complete``.
        """
        if self._is_cancelled(task.task_id):
            logger.info(f"llama.cpp tool generation skipped (cancelled): {task.task_id}")
            return
        request_started = time.perf_counter()
        result = self.model.create_chat_completion(
            messages=messages,
            stream=False,
            tools=task.task_params.tools,
            **kwargs,
        )
        request_seconds = time.perf_counter() - request_started
        if self._is_cancelled(task.task_id):
            logger.info(f"llama.cpp tool generation cancelled: {task.task_id}")
            return
        # Stamped like the streaming path (#596/#692): tool calls are
        # generations too, and the envelope tap must see them. A missing usage
        # block yields no stats at all, which stays None rather than stamping
        # an empty shell.
        base_stats = blocking_call_stats(result.get("usage"), request_seconds)
        stats = (
            self.stamp_runner_stats(
                base_stats, self._admission_concurrency(task.task_id)
            )
            if base_stats is not None
            else None
        )
        choice = result["choices"][0]
        message = choice.get("message", {})
        content = message.get("content") or ""
        finish = map_finish_reason(choice.get("finish_reason")) or "stop"

        # Split reasoning from visible output once (llama.cpp returns detokenized
        # text; the MLX engine does this at the token level). A reasoning model
        # wraps its answer -- and may merely *contemplate* a tool call -- inside
        # <think>/harmony scaffolding.
        reasoning_parser = self._reasoning_text_parser(
            thinking_disabled=self._thinking_disabled_for(task.task_params)
        )
        emissions = (
            reasoning_parser.feed(content) + reasoning_parser.flush()
            if reasoning_parser is not None
            else [(content, False)]
        )
        visible_text = "".join(text for text, is_thinking in emissions if not is_thinking)

        tool_calls = offered_tool_calls_from_message(message, task.task_params.tools)
        if not tool_calls and not visible_text.strip():
            # The handler consumed the raw markup while parsing, so a call that
            # named no offered tool leaves nothing to say. Put the call back as
            # text rather than answering with a successful blank message.
            restored = dropped_call_text(message)
            if restored:
                visible_text = restored
                emissions = emissions + [(restored, False)]
                # The plain-model branch below emits `content`, which the
                # handler emptied when it parsed the call, so it needs the
                # restored text too or the answer is still blank.
                content = restored
        if not tool_calls and task.task_params.tools:
            # llama.cpp only fills structured tool_calls for formats its bundled
            # chat handlers recognize. A reasoning model emits the call as text,
            # so recover it from the string (#416). Source selection matters:
            # gpt-oss keeps the call in its commentary-channel header
            # (to=functions.NAME), which HarmonyTextParser strips from the visible
            # text -- but its analysis (reasoning) channel never carries that
            # marker, so parse harmony from the raw content. For <think>/Qwen
            # models a <tool_call> the model only reasoned about lives inside
            # <think>, so parse only the visible (post-think) text to avoid
            # executing a contemplated call (#417 review).
            tool_source = (
                content
                if isinstance(reasoning_parser, HarmonyTextParser)
                else visible_text
            )
            resolved_format = None
            try:
                card = self.shard_metadata.model_card
                resolved_format = resolve_model_capability_profile(
                    card.model_id, model_card=card
                ).tool_call_format
            except Exception:  # noqa: BLE001 - no profile means text inference
                pass
            # Card truth scopes the recovery dialect (#897 review): a model's
            # resolved format decides how its output is read, so a foreign
            # dialect echoed in prose can never be minted as a call.
            # Template truth scopes it further within the Generic family
            # (#899): an echoed block in another Generic dialect is content.
            tool_calls, trailing_text = parse_tool_calls_with_remainder(
                tool_source,
                task.task_params.tools,
                tool_call_format=resolved_format,
                generic_dialects=self._generic_tool_dialects,
            )
            if tool_calls and trailing_text:
                # The model kept writing after its call ("{...} Done."). That
                # is the assistant's content, delivered alongside the calls
                # rather than swallowed with the markup; the tool response
                # stays the terminal chunk.
                self._send_token_chunk(command_id, model_id, trailing_text)
        # The thinking that led to the reply is part of its token count
        # whether the reply is a tool call or prose.
        thinking = ReasoningText()
        if reasoning_parser is not None:
            for clean_text, is_thinking in emissions:
                if is_thinking:
                    thinking.add(clean_text)
        usage = usage_with_reasoning(stats, thinking.count(self._count_text_tokens))
        if tool_calls:
            self.event_sender.send(
                ChunkGenerated(
                    command_id=command_id,
                    chunk=ToolCallChunk(
                        model=model_id, tool_calls=tool_calls, usage=usage, stats=stats
                    ),
                )
            )
            return
        # No tool call: the model answered in prose. Emit the reasoning-split
        # stream (reasoning -> reasoning_content, answer -> clean content) so the
        # <think>/harmony scaffolding does not leak (#412/#413).
        if reasoning_parser is not None:
            for clean_text, is_thinking in emissions:
                self._send_token_chunk(
                    command_id, model_id, clean_text, is_thinking=is_thinking
                )
            self._send_token_chunk(
                command_id,
                model_id,
                "",
                finish_reason=finish,
                stats=stats,
                usage=usage,
            )
            return
        self.event_sender.send(
            ChunkGenerated(
                command_id=command_id,
                chunk=TokenChunk(
                    model=model_id,
                    text=content,
                    token_id=-1,
                    usage=None,
                    finish_reason=finish,
                    stats=stats,
                ),
            )
        )
