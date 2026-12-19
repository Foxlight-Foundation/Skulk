import contextlib
import os
import sys
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Mapping
from functools import partial
from inspect import signature
from types import FrameType
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import (
    shard_inplace,
    shard_linear,
    sum_gradients,
)
from mlx_lm.models.base import (
    scaled_dot_product_attention,  # pyright: ignore[reportUnknownVariableType]
)
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.deepseek_v3 import DeepseekV3MLP
from mlx_lm.models.deepseek_v3 import Model as DeepseekV3Model
from mlx_lm.models.deepseek_v32 import DeepseekV32MLP
from mlx_lm.models.deepseek_v32 import Model as DeepseekV32Model
from mlx_lm.models.glm4_moe import Model as Glm4MoeModel
from mlx_lm.models.glm4_moe import MoE
from mlx_lm.models.glm4_moe_lite import Glm4MoeLiteDecoderLayer, Glm4MoeLiteMLP
from mlx_lm.models.glm4_moe_lite import Model as GLM4MoeLiteModel
from mlx_lm.models.gpt_oss import GptOssMoeModel
from mlx_lm.models.gpt_oss import Model as GptOssModel
from mlx_lm.models.kimi_k25 import Model as KimiK25Model
from mlx_lm.models.llama import Model as LlamaModel
from mlx_lm.models.minimax import MiniMaxAttention
from mlx_lm.models.minimax import Model as MiniMaxModel
from mlx_lm.models.ministral3 import Model as Ministral3Model
from mlx_lm.models.nemotron_h import Model as NemotronHModel
from mlx_lm.models.nemotron_h import (
    NemotronHAttention,
    NemotronHMamba2Mixer,
    NemotronHMoE,
)
from mlx_lm.models.nemotron_h import NemotronHModel as NemotronHInnerModel
from mlx_lm.models.qwen3_5 import GatedDeltaNet as Qwen3_5GatedDeltaNet
from mlx_lm.models.qwen3_5 import Model as Qwen3_5TextModel
from mlx_lm.models.qwen3_5 import Qwen3_5TextModel as Qwen3_5TextModelInner
from mlx_lm.models.qwen3_5 import SparseMoeBlock as Qwen3_5SparseMoeBlock
from mlx_lm.models.qwen3_5_moe import Model as Qwen3_5MoeModel
from mlx_lm.models.qwen3_moe import Model as Qwen3MoeModel
from mlx_lm.models.qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeSparseMoeBlock
from mlx_lm.models.qwen3_next import Model as Qwen3NextModel
from mlx_lm.models.qwen3_next import Qwen3NextGatedDeltaNet, Qwen3NextSparseMoeBlock
from mlx_lm.models.qwen3_next import Qwen3NextModel as Qwen3NextInnerModel
from mlx_lm.models.step3p5 import Model as Step35Model
from mlx_lm.models.step3p5 import Step3p5MLP as Step35MLP
from mlx_lm.models.step3p5 import Step3p5Model as Step35InnerModel

from skulk.shared.constants import preferred_env_value
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.worker.runner.bootstrap import logger
from skulk.worker.runner.diagnostics import record_runner_phase, runner_phase

if TYPE_CHECKING:
    from mlx_lm.models.cache import Cache

TimeoutCallback = Callable[[], None]
LayerLoadedCallback = Callable[[int, int], None]  # (layers_loaded, total_layers)


_pending_prefill_sends: list[tuple[mx.array, int, mx.distributed.Group]] = []


def _patch_arrays_cache_make_mask_signature() -> None:
    """Make ``ArraysCache.make_mask`` tolerant of newer MLX call signatures.

    Some installed ``mlx_lm`` versions expose ``ArraysCache.make_mask(N)``
    while newer callers invoke it as ``make_mask(N, return_array=..., ...)``.
    Batch prompt-cache merging can create fresh ``ArraysCache`` instances, so
    this compatibility shim must live at the class level rather than on one
    cache instance.
    """

    current = ArraysCache.make_mask
    if getattr(current, "_skulk_accepts_attention_kwargs", False):
        return

    params = signature(current).parameters.values()
    supports_kwargs = any(param.kind.name == "VAR_KEYWORD" for param in params)
    supports_return_array = "return_array" in signature(current).parameters
    if supports_kwargs or supports_return_array:
        return

    def _patched_make_mask(
        self: ArraysCache, n_tokens: int, **_kwargs: object
    ) -> mx.array | None:
        return current(self, n_tokens)

    _patched_make_mask._skulk_accepts_attention_kwargs = True  # type: ignore[attr-defined]
    ArraysCache.make_mask = _patched_make_mask  # type: ignore[assignment]


_patch_arrays_cache_make_mask_signature()


def _mlx_hang_debug_enabled() -> bool:
    value = preferred_env_value("SKULK_MLX_HANG_DEBUG")
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _mlx_hang_debug_interval_seconds() -> float:
    raw = preferred_env_value(
        "SKULK_MLX_HANG_DEBUG_INTERVAL_SECONDS",
    )
    if raw is None:
        return 30.0
    with contextlib.suppress(ValueError):
        return max(float(raw), 1.0)
    return 30.0


@contextlib.contextmanager
def _hang_debug_watch(label: str) -> Generator[None]:
    """Emit periodic stack-rich logs while a pipeline wrapper stage is stuck."""
    if not _mlx_hang_debug_enabled():
        yield
        return

    interval_seconds = _mlx_hang_debug_interval_seconds()
    started_at = time.monotonic()
    monitored_thread_id = threading.get_ident()
    finished = threading.Event()

    logger.info(
        f"[hang-debug] Entering {label} (watchdog interval={interval_seconds:.0f}s)"
    )

    def watchdog() -> None:
        while not finished.wait(timeout=interval_seconds):
            elapsed = time.monotonic() - started_at
            current_frames = cast(
                Callable[[], dict[int, FrameType]] | None,
                getattr(sys, "_current_frames", None),
            )
            frame = (
                None
                if current_frames is None
                else current_frames().get(monitored_thread_id)
            )
            if frame is None:
                stack_text = "<no Python frame available>"
            else:
                stack_text = "".join(traceback.format_stack(frame))
            logger.warning(
                f"[hang-debug] Still in {label} after {elapsed:.1f}s\n{stack_text}"
            )

    watchdog_thread = threading.Thread(
        target=watchdog,
        name=f"hang-debug:{label}",
        daemon=True,
    )
    watchdog_thread.start()

    try:
        yield
    finally:
        finished.set()
        elapsed = time.monotonic() - started_at
        logger.info(f"[hang-debug] Leaving {label} after {elapsed:.1f}s")


def flush_prefill_sends() -> None:
    for output, dst, group in _pending_prefill_sends:
        with (
            runner_phase(
                "prefill_pipeline",
                detail="flush_prefill_send",
                attrs={"dst": dst, "shape": str(tuple(output.shape))},
            ),
            _hang_debug_watch(f"flush_prefill_sends send dst={dst}"),
        ):
            sent = mx.distributed.send(output, dst, group=group)
        with (
            runner_phase(
                "prefill_pipeline",
                detail="flush_prefill_async_eval",
                attrs={"dst": dst},
            ),
            _hang_debug_watch(f"flush_prefill_sends async_eval dst={dst}"),
        ):
            mx.async_eval(sent)
    _pending_prefill_sends.clear()


def clear_prefill_sends() -> None:
    # Discard pending sends (e.g. on cancellation).
    _pending_prefill_sends.clear()


_watchdog_lock = threading.Lock()
_watchdog_cond = threading.Condition(_watchdog_lock)
_watchdog_started = False
_watchdog_next_token = 0
# Active eval deadlines: token -> (deadline_monotonic, timeout_seconds, on_timeout)
_watchdog_active: dict[int, tuple[float, float, TimeoutCallback | None]] = {}
_watchdog_next_wake: float = float("inf")


def _watchdog_loop() -> None:
    """Single persistent daemon thread enforcing ``eval_with_timeout`` deadlines."""
    global _watchdog_next_wake
    with _watchdog_cond:
        while True:
            if not _watchdog_active:
                _watchdog_next_wake = float("inf")
                _watchdog_cond.wait()
                continue
            now = time.monotonic()
            earliest_deadline = float("inf")
            expired_token: int | None = None
            expired: tuple[float, TimeoutCallback | None] | None = None
            for token, (
                deadline,
                timeout_seconds,
                on_timeout,
            ) in _watchdog_active.items():
                if deadline <= now:
                    expired_token = token
                    expired = (timeout_seconds, on_timeout)
                    break
                if deadline < earliest_deadline:
                    earliest_deadline = deadline
            if expired is not None and expired_token is not None:
                _watchdog_active.pop(expired_token, None)
                timeout_seconds, on_timeout = expired
                logger.error(
                    f"mlx_item evaluation timed out after {timeout_seconds:.0f}s. "
                    "This may indicate an issue with FAST_SYNCH and tensor parallel sharding. "
                    "Terminating process."
                )
                if on_timeout is not None:
                    on_timeout()
                os._exit(1)
                continue
            # Cap single wait interval to avoid platform time_t overflow for huge/inf timeouts.
            wait_s = min(max(0.001, earliest_deadline - now), 60.0)
            _watchdog_next_wake = now + wait_s
            _watchdog_cond.wait(timeout=wait_s)


def _ensure_watchdog_started() -> None:
    """Start the singleton eval watchdog thread once per process (caller holds lock)."""
    global _watchdog_started
    if not _watchdog_started:
        thread = threading.Thread(
            target=_watchdog_loop, name="mlx-eval-watchdog", daemon=True
        )
        thread.start()
        _watchdog_started = True


def eval_with_timeout(
    mlx_item: Any,  # pyright: ignore[reportAny]
    timeout_seconds: float = 60.0,
    on_timeout: TimeoutCallback | None = None,
) -> None:
    """Evaluate MLX item with a hard timeout using a shared watchdog thread.

    Reuses one daemon watchdog thread across all calls instead of spawning an OS
    thread per ``mx.eval`` (which added ~0.35 ms/call, or >2 ms/token in
    pipeline-parallel decode). If ``on_timeout`` is provided, it runs before
    terminating the process.
    """
    global _watchdog_next_token
    deadline = time.monotonic() + timeout_seconds
    with _watchdog_lock:
        _ensure_watchdog_started()
        token = _watchdog_next_token
        _watchdog_next_token += 1
        _watchdog_active[token] = (deadline, timeout_seconds, on_timeout)
        # Only wake the watchdog if this deadline is earlier than its scheduled
        # wakeup; typical 60s evals finishing in <5 ms avoid any condition notify.
        if deadline < _watchdog_next_wake:
            _watchdog_cond.notify()

    try:
        mx.eval(mlx_item)  # pyright: ignore[reportAny]
    finally:
        with _watchdog_lock:
            _watchdog_active.pop(token, None)


def pipeline_eval_timeout_seconds() -> float:
    """Per-eval hard timeout for the pipeline-parallel forward pass.

    Healthy ring-collective evals on a warm cluster are sub-millisecond; the
    pre-decode barrier is the slowest legit collective at ~1s. 60s gives ~60×
    headroom over the slowest legitimate value while still bounding the
    "node bricked" failure mode caused by ring channel state desync.
    """
    raw = preferred_env_value(
        "SKULK_PIPELINE_EVAL_TIMEOUT_SECONDS",
    )
    if raw is None:
        return 60.0
    with contextlib.suppress(ValueError):
        return max(float(raw), 1.0)
    return 60.0


def pipeline_timeout_callback(
    site: str, attrs: Mapping[str, object], is_prefill: bool
) -> TimeoutCallback:
    """Return an on_timeout callback that emits a flight-recorder breadcrumb.

    Recorded under the same phase name as the surrounding `runner_phase`
    block so post-mortem diagnostics tie the timeout event back to the
    enter/exit pair already in the recorder.
    """
    phase = "prefill_pipeline" if is_prefill else "decode_stream"

    def _on_timeout() -> None:
        with contextlib.suppress(Exception):
            record_runner_phase(
                phase,
                event="pipeline_eval_timeout",
                detail=site,
                attrs=dict(attrs),
                include_memory=True,
            )

    return _on_timeout


class _LayerCallable(Protocol):
    """Structural type that any compatible layer must satisfy.

    We require a single positional input of type ``mx.array`` and an
    ``mx.array`` output, while permitting arbitrary *args / **kwargs so this
    protocol matches the vast majority of `mlx.nn.Module` subclasses.
    """

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array: ...


class _ShardedQwenAttention(Protocol):
    """Attention attributes auto-parallel rewrites when tensor-sharding Qwen MoE.

    Upstream mlx-lm 0.32 leaves these attributes unannotated, so the seam
    declares exactly what sharding reads and writes.
    """

    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module
    o_proj: nn.Module
    n_heads: int
    n_kv_heads: int


class _ShardedDenseAttention(Protocol):
    """Dense Qwen attention surface for the non-MoE sharding branch."""

    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module
    o_proj: nn.Module
    num_attention_heads: int
    num_key_value_heads: int


class _ShardedConv1d(Protocol):
    """Depthwise conv the GDN sharding reslices channel-wise."""

    weight: mx.array
    groups: int


class _ShardedDenseMlp(Protocol):
    """Dense MLP surface for the non-MoE sharding branch."""

    gate_proj: nn.Module
    down_proj: nn.Module
    up_proj: nn.Module


class _ShardedGdnModule(Protocol):
    """Gated-delta-net surface shared by Qwen3.5 and Qwen3-Next linear attention."""

    out_proj: nn.Module
    key_dim: int
    value_dim: int
    conv1d: _ShardedConv1d
    conv_dim: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    A_log: mx.array
    dt_bias: mx.array


class _CacheContainer(Protocol):
    """Cache wrapper whose first item carries the tensor dependency."""

    caches: object

    def __getitem__(self, index: int) -> object: ...


class _CacheWithKeys(Protocol):
    """KV cache entry exposing the keys array used for synchronization."""

    keys: mx.array


class CustomMlxLayer(nn.Module):
    """Base class for replacing an MLX layer with a custom implementation."""

    def __init__(self, original_layer: _LayerCallable):
        super().__init__()
        dict.__setitem__(self, "_original_layer", original_layer)  # pyright: ignore[reportUnknownMemberType]

    @property
    def original_layer(self) -> _LayerCallable:
        return cast(_LayerCallable, self["_original_layer"])

    # Calls __getattr__ for any attributes not found on nn.Module (e.g. use_sliding)
    if not TYPE_CHECKING:

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                original_layer = cast(_LayerCallable, self["_original_layer"])
                return getattr(original_layer, name)


class PipelineFirstLayer(CustomMlxLayer):
    def __init__(
        self,
        original_layer: _LayerCallable,
        r: int,
        group: mx.distributed.Group,
    ):
        super().__init__(original_layer)
        self.r: int = r
        self.group = group
        self.is_prefill: bool = False

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        if self.r != 0:
            # We want to avoid GPU timeout errors by evalling the distributed operation
            # so that it stays on CPU, which does not have a timeout.
            timeout_s = pipeline_eval_timeout_seconds()
            _attrs_input: dict[str, object] = {
                "rank": self.r,
                "src": self.r - 1,
            }
            phase_ctx = (
                runner_phase(
                    "prefill_pipeline",
                    detail="pipeline_first_eval_input",
                    attrs=_attrs_input,
                )
                if self.is_prefill
                else contextlib.nullcontext()
            )
            with (
                phase_ctx,
                _hang_debug_watch(
                    f"pipeline_first eval_input rank={self.r} src={self.r - 1}"
                ),
            ):
                eval_with_timeout(
                    x,
                    timeout_seconds=timeout_s,
                    on_timeout=pipeline_timeout_callback(
                        "pipeline_first_eval_input", _attrs_input, self.is_prefill
                    ),
                )
            with _hang_debug_watch(
                f"pipeline_first recv_like rank={self.r} src={self.r - 1}"
            ):
                x = mx.distributed.recv_like(x, (self.r - 1), group=self.group)
            with _hang_debug_watch(
                f"pipeline_first eval_recv rank={self.r} src={self.r - 1}"
            ):
                eval_with_timeout(
                    x,
                    timeout_seconds=timeout_s,
                    on_timeout=pipeline_timeout_callback(
                        "pipeline_first_eval_recv", _attrs_input, self.is_prefill
                    ),
                )
        with _hang_debug_watch(f"pipeline_first original_layer rank={self.r}"):
            return self.original_layer(x, *args, **kwargs)


class PipelineLastLayer(CustomMlxLayer):
    def __init__(
        self,
        original_layer: _LayerCallable,
        r: int,
        s: int,
        group: mx.distributed.Group,
    ):
        super().__init__(original_layer)
        self.r: int = r
        self.s: int = s
        self.group = group
        self.original_layer_signature = signature(self.original_layer.__call__)
        # Pre-compute the positional index of ``cache`` once so every forward
        # pass avoids ``inspect.Signature.bind_partial`` reflection overhead.
        param_names = list(self.original_layer_signature.parameters)
        # Index 0 is ``x``; positional ``args`` start at parameter index 1.
        self._cache_arg_index: int | None = (
            param_names.index("cache") - 1
            if "cache" in param_names and param_names.index("cache") >= 1
            else None
        )
        self.is_prefill: bool = False
        self.queue_sends: bool = False

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        if "cache" in kwargs:
            cache: object = kwargs["cache"]
        elif self._cache_arg_index is not None and self._cache_arg_index < len(args):
            cache = args[self._cache_arg_index]
        else:
            cache = None

        timeout_s = pipeline_eval_timeout_seconds()
        with _hang_debug_watch(
            f"pipeline_last original_layer rank={self.r} world={self.s} prefill={self.is_prefill}"
        ):
            raw_output = self.original_layer(x, *args, **kwargs)

        # gemma4-family decoder layers return (hidden, kvs, offset); only
        # the hidden crosses the rank boundary. The KV-sharing tail (kvs,
        # offset) is layer-local for the families pipeline supports —
        # pipeline_auto_parallel rejects slices that cut a KV-sharing edge.
        extra: tuple[object, ...] = ()
        if isinstance(raw_output, tuple):
            untyped_output = cast("tuple[object, ...]", raw_output)
            output = cast(mx.array, untyped_output[0])
            extra = untyped_output[1:]
        else:
            output = raw_output

        # Eval layer output to materialize it before send — this splits the graph
        # so the send is isolated and the receiving rank's recv can complete.
        _attrs_eval: dict[str, object] = {
            "rank": self.r,
            "world_size": self.s,
            "prefill": self.is_prefill,
        }
        with _hang_debug_watch(
            f"pipeline_last eval_output rank={self.r} world={self.s} prefill={self.is_prefill}"
        ):
            eval_with_timeout(
                output,
                timeout_seconds=timeout_s,
                on_timeout=pipeline_timeout_callback(
                    "pipeline_last_eval_output", _attrs_eval, self.is_prefill
                ),
            )

        if self.r != self.s - 1:
            _dst = (self.r + 1) % self.s
            _attrs_send: dict[str, object] = {
                "rank": self.r,
                "dst": _dst,
                "prefill": self.is_prefill,
            }
            if self.queue_sends:
                _pending_prefill_sends.append((output, _dst, self.group))
            else:
                with _hang_debug_watch(
                    f"pipeline_last send rank={self.r} dst={_dst} prefill={self.is_prefill}"
                ):
                    output = mx.distributed.send(output, _dst, group=self.group)
            if cache is not None:
                # CacheList (used by MLA models like DeepSeekV32, GLM MoE DSA)
                # doesn't have .keys directly; access via first sub-cache.
                sub_caches = getattr(cache, "caches", None)
                _cache: object = (
                    cast(list[object], sub_caches)[0]
                    if sub_caches is not None
                    else cache
                )
                if hasattr(_cache, "keys"):
                    _cache.keys = mx.depends(_cache.keys, output)  # type: ignore
            if cache is not None and hasattr(_cache, "keys"):  # type: ignore
                with _hang_debug_watch(
                    f"pipeline_last eval_send_and_cache rank={self.r} dst={_dst} prefill={self.is_prefill}"
                ):
                    eval_with_timeout(
                        [output, _cache.keys],  # type: ignore
                        timeout_seconds=timeout_s,
                        on_timeout=pipeline_timeout_callback(
                            "pipeline_last_eval_send",
                            _attrs_send,
                            self.is_prefill,
                        ),
                    )
            else:
                with _hang_debug_watch(
                    f"pipeline_last eval_send rank={self.r} dst={_dst} prefill={self.is_prefill}"
                ):
                    eval_with_timeout(
                        output,
                        timeout_seconds=timeout_s,
                        on_timeout=pipeline_timeout_callback(
                            "pipeline_last_eval_send", _attrs_send, self.is_prefill
                        ),
                    )

        if not self.is_prefill:
            _attrs_gather: dict[str, object] = {
                "rank": self.r,
                "world_size": self.s,
            }
            with _hang_debug_watch(
                f"pipeline_last all_gather rank={self.r} world={self.s}"
            ):
                output = mx.distributed.all_gather(output, group=self.group)[
                    -output.shape[0] :
                ]
            with _hang_debug_watch(
                f"pipeline_last eval_all_gather rank={self.r} world={self.s}"
            ):
                eval_with_timeout(
                    output,
                    timeout_seconds=timeout_s,
                    on_timeout=pipeline_timeout_callback(
                        "pipeline_last_eval_all_gather",
                        _attrs_gather,
                        self.is_prefill,
                    ),
                )

        if extra:
            # Preserve the family's layer-return shape (h, kvs, offset).
            return cast(mx.array, cast(object, (output, *extra)))
        return output


def set_pipeline_prefill(model: nn.Module, is_prefill: bool) -> None:
    for layer in model.layers:  # type: ignore
        if isinstance(layer, (PipelineFirstLayer, PipelineLastLayer)):
            layer.is_prefill = is_prefill


def set_pipeline_queue_sends(model: nn.Module, queue_sends: bool) -> None:
    for layer in model.layers:  # type: ignore
        if isinstance(layer, PipelineLastLayer):
            layer.queue_sends = queue_sends


def get_inner_model(model: nn.Module) -> nn.Module:
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner

    inner = getattr(model, "transformer", None)
    if isinstance(inner, nn.Module):
        return inner

    inner = getattr(model, "language_model", None)
    if isinstance(inner, nn.Module):
        inner_inner = getattr(inner, "model", None)
        if isinstance(inner_inner, nn.Module):
            return inner_inner

    inner = getattr(model, "backbone", None)
    if isinstance(inner, nn.Module):
        return inner

    raise ValueError(
        "Model must either have a 'model', 'transformer', or 'backbone' attribute"
    )


def get_layers(inner_model_instance: nn.Module) -> list[_LayerCallable]:
    # Handle both model.layers and model.h cases
    layers: list[_LayerCallable]
    if hasattr(inner_model_instance, "layers"):
        layers = cast(list[_LayerCallable], inner_model_instance.layers)
    elif hasattr(inner_model_instance, "h"):
        layers = cast(list[_LayerCallable], inner_model_instance.h)
    else:
        raise ValueError("Model must have either a 'layers' or 'h' attribute")

    return layers


def _patch_hybrid_cache(
    model: Qwen3_5TextModel | Qwen3NextModel | NemotronHModel,
    fa_idx: int,
    has_full_attn: bool,
    ssm_idx: int,
    has_linear: bool,
) -> None:
    # Hacks to make make_mask happy.
    original = model.make_cache

    def patched() -> list[ArraysCache | KVCache]:
        cache = original()
        if not has_full_attn:
            entry = cache[fa_idx]
            orig_make_mask = entry.make_mask
            entry.make_mask = lambda n, **_kw: orig_make_mask(n)  # type: ignore
        if not has_linear:
            orig_ssm_make_mask = cache[ssm_idx].make_mask

            def _ssm_mask(
                n: int, **kw: bool | int | None
            ) -> mx.array | Literal["causal"] | None:
                return orig_ssm_make_mask(n, **kw) if kw else None

            cache[ssm_idx].make_mask = _ssm_mask  # type: ignore
        return cache

    model.make_cache = patched


class _Gemma4ArgsLike(Protocol):
    """The slice-relevant fields of gemma4-family ModelArgs (untyped in
    mlx-lm; stored as ``args`` on the outer model and ``config`` on the
    inner trunk — the same object)."""

    layer_types: list[str]
    num_hidden_layers: int
    num_kv_shared_layers: int


class _Gemma3nConfigLike(Protocol):
    """Configuration fields that must become rank-local after pipeline slicing."""

    model_type: str
    layer_types: list[str]
    num_hidden_layers: int
    num_kv_shared_layers: int
    hidden_size_per_layer_input: int


class _Gemma3nTrunkLike(Protocol):
    """Gemma 3n trunk state coupled to full-model layer numbering."""

    config: _Gemma3nConfigLike
    layer_idx_to_cache_idx: list[int]
    first_kv_shared_layer_idx: int
    first_full_idx: int
    first_sliding_idx: int
    num_hidden_layers: int
    embed_tokens_per_layer: nn.Module
    per_layer_model_projection: nn.Module


class _EmbeddingParameters(Protocol):
    """Mutable feature-axis parameters shared by MLX embedding variants."""

    weight: mx.array
    dims: int


class _QuantizedEmbeddingParameters(_EmbeddingParameters, Protocol):
    """Mutable quantization metadata for an MLX quantized embedding."""

    scales: mx.array
    biases: mx.array | None


class _LinearParameters(Protocol):
    """Mutable output-axis parameters shared by MLX linear variants."""

    weight: mx.array
    bias: mx.array


class _QuantizedLinearParameters(_LinearParameters, Protocol):
    """Mutable quantization metadata for an MLX quantized linear layer."""

    scales: mx.array
    biases: mx.array | None


def _slice_embedding_features(
    module: nn.Module,
    start_feature: int,
    end_feature: int,
    total_features: int,
) -> None:
    """Retain one contiguous output-feature range in an embedding module."""
    if isinstance(module, nn.QuantizedEmbedding):
        quantized = cast(_QuantizedEmbeddingParameters, cast(object, module))
        packed_width = int(quantized.weight.shape[1])
        scale_width = int(quantized.scales.shape[1])
        packed_start = start_feature * packed_width // total_features
        packed_end = end_feature * packed_width // total_features
        scale_start = start_feature * scale_width // total_features
        scale_end = end_feature * scale_width // total_features
        quantized.weight = quantized.weight[:, packed_start:packed_end]
        quantized.scales = quantized.scales[:, scale_start:scale_end]
        if quantized.biases is not None:
            quantized.biases = quantized.biases[:, scale_start:scale_end]
        quantized.dims = end_feature - start_feature
        return

    if isinstance(module, nn.Embedding):
        embedding = cast(_EmbeddingParameters, cast(object, module))
        embedding.weight = embedding.weight[:, start_feature:end_feature]
        embedding.dims = end_feature - start_feature
        return

    raise TypeError(
        "Gemma 3n per-layer embedding must be an MLX Embedding or "
        f"QuantizedEmbedding, got {type(module).__name__}"
    )


def _slice_linear_outputs(
    module: nn.Module,
    start_feature: int,
    end_feature: int,
) -> None:
    """Retain one contiguous output-feature range in a linear module."""
    if isinstance(module, nn.QuantizedLinear):
        quantized = cast(_QuantizedLinearParameters, cast(object, module))
        quantized.weight = quantized.weight[start_feature:end_feature]
        quantized.scales = quantized.scales[start_feature:end_feature]
        if quantized.biases is not None:
            quantized.biases = quantized.biases[start_feature:end_feature]
        if "bias" in module:
            quantized.bias = quantized.bias[start_feature:end_feature]
        return

    if isinstance(module, nn.Linear):
        linear = cast(_LinearParameters, cast(object, module))
        linear.weight = linear.weight[start_feature:end_feature]
        if "bias" in module:
            linear.bias = linear.bias[start_feature:end_feature]
        return

    raise TypeError(
        "Gemma 3n per-layer projection must be an MLX Linear or "
        f"QuantizedLinear, got {type(module).__name__}"
    )


def _slice_gemma3n_pipeline_state(
    inner_model_instance: nn.Module,
    start_layer: int,
    end_layer: int,
) -> None:
    """Convert Gemma 3n's full-model cache and per-layer inputs to rank-local state.

    Gemma 3n's final layers reuse K/V produced by the last concrete sliding and
    full-attention layers. Its two per-layer input projections also concatenate
    one feature block per original layer. Pipeline ranks therefore cannot merely
    replace ``layers``: every dependent index and projection must be sliced in
    the same coordinate system or the first shared layer reads an empty cache.
    """
    config_source = getattr(inner_model_instance, "config", None)
    if getattr(config_source, "model_type", None) != "gemma3n_text":
        return
    if not all(
        hasattr(inner_model_instance, name)
        for name in (
            "layer_idx_to_cache_idx",
            "first_kv_shared_layer_idx",
            "embed_tokens_per_layer",
            "per_layer_model_projection",
        )
    ):
        raise ValueError(
            "Gemma 3n pipeline trunk is missing cache or per-layer input metadata"
        )

    trunk = cast(_Gemma3nTrunkLike, cast(object, inner_model_instance))
    config = trunk.config
    full_layer_types = list(config.layer_types)
    full_cache_indices = list(trunk.layer_idx_to_cache_idx)
    if len(full_layer_types) != len(full_cache_indices):
        raise ValueError(
            "Gemma 3n layer type and cache dependency metadata have different lengths"
        )

    shard_cache_indices = full_cache_indices[start_layer:end_layer]
    external_dependencies = sorted(
        {
            cache_index
            for cache_index in shard_cache_indices
            if cache_index < start_layer or cache_index >= end_layer
        }
    )
    if external_dependencies:
        raise ValueError(
            "Gemma 3n pipeline slice crosses a shared-KV dependency: "
            f"slice=[{start_layer}, {end_layer}), "
            f"external_cache_layers={external_dependencies}"
        )

    local_layer_types = full_layer_types[start_layer:end_layer]
    local_layer_count = end_layer - start_layer
    local_concrete_count = max(
        min(trunk.first_kv_shared_layer_idx, end_layer) - start_layer,
        0,
    )
    feature_width = config.hidden_size_per_layer_input
    feature_start = start_layer * feature_width
    feature_end = end_layer * feature_width
    total_features = len(full_layer_types) * feature_width

    _slice_embedding_features(
        trunk.embed_tokens_per_layer,
        feature_start,
        feature_end,
        total_features,
    )
    _slice_linear_outputs(
        trunk.per_layer_model_projection,
        feature_start,
        feature_end,
    )

    config.layer_types = local_layer_types
    config.num_hidden_layers = local_layer_count
    config.num_kv_shared_layers = local_layer_count - local_concrete_count
    trunk.num_hidden_layers = local_layer_count
    trunk.first_kv_shared_layer_idx = local_concrete_count
    trunk.layer_idx_to_cache_idx = [
        cache_index - start_layer for cache_index in shard_cache_indices
    ]
    trunk.first_full_idx = (
        local_layer_types.index("full_attention")
        if "full_attention" in local_layer_types
        else 0
    )
    trunk.first_sliding_idx = (
        local_layer_types.index("sliding_attention")
        if "sliding_attention" in local_layer_types
        else 0
    )


def _slice_qwen3_vl_deepstack_inputs(
    inner_model_instance: nn.Module,
    start_layer: int,
    end_layer: int,
) -> None:
    """Align Qwen3-VL deep-stack image features with rank-local layer indices.

    MLX-VLM enumerates the trunk's current ``layers`` list from zero and adds
    ``deepstack_visual_embeds[layer_idx]`` to each matching layer. Pipeline
    slicing also renumbers every rank's local layer list from zero, so without
    this adapter every later rank injects the image features again into the
    wrong global layers. The adapter slices the per-layer feature list by the
    rank's original global range before the upstream trunk consumes it.
    """
    if not _is_qwen3_vl_pipeline_trunk(inner_model_instance):
        return

    inner_model_instance._skulk_deepstack_start_layer = start_layer
    inner_model_instance._skulk_deepstack_end_layer = end_layer
    cls = inner_model_instance.__class__
    if getattr(cls, "_skulk_deepstack_pipeline_patched", False):
        return

    original_call = cls.__call__
    deepstack_arg_index: int | None = None
    for idx, (param_name, param) in enumerate(
        list(signature(original_call).parameters.items())[1:]
    ):
        if param_name == "deepstack_visual_embeds" and param.kind in (
            param.POSITIONAL_ONLY,
            param.POSITIONAL_OR_KEYWORD,
        ):
            deepstack_arg_index = idx
            break

    def patched_call(
        self: object,
        *args: object,
        **kwargs: object,
    ) -> mx.array:
        if "deepstack_visual_embeds" in kwargs:
            deepstack = kwargs["deepstack_visual_embeds"]
            if deepstack is not None:
                start = cast(int, self._skulk_deepstack_start_layer)  # type: ignore[attr-defined]
                end = cast(int, self._skulk_deepstack_end_layer)  # type: ignore[attr-defined]
                kwargs = dict(kwargs)
                kwargs["deepstack_visual_embeds"] = deepstack[start:end]  # type: ignore[index]
        elif (
            deepstack_arg_index is not None
            and deepstack_arg_index < len(args)
            and args[deepstack_arg_index] is not None
        ):
            start = cast(int, self._skulk_deepstack_start_layer)  # type: ignore[attr-defined]
            end = cast(int, self._skulk_deepstack_end_layer)  # type: ignore[attr-defined]
            args_list = list(args)
            args_list[deepstack_arg_index] = args[deepstack_arg_index][start:end]  # type: ignore[index]
            args = tuple(args_list)
        return original_call(self, *args, **kwargs)  # type: ignore[misc]

    cls.__call__ = patched_call
    cls._skulk_deepstack_pipeline_patched = True  # type: ignore[attr-defined]


def pipeline_auto_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: PipelineShardMetadata,
    on_layer_loaded: LayerLoadedCallback | None,
) -> nn.Module:
    """
    Automatically parallelize a model across multiple devices.
    Args:
    model: The model to parallelize (must have a 'layers' or 'h' property)
    model_shard_meta: The metadata for the model shard
    Returns:
    The parallelized model
    """
    inner_model_instance: nn.Module = get_inner_model(model)

    layers = get_layers(inner_model_instance)

    start_layer, end_layer = model_shard_meta.start_layer, model_shard_meta.end_layer
    device_rank, world_size = model_shard_meta.device_rank, model_shard_meta.world_size

    layers = layers[start_layer:end_layer]
    total = len(layers)
    for i, layer in enumerate(layers):
        mx.eval(layer)  # type: ignore
        if on_layer_loaded is not None:
            on_layer_loaded(i, total)

    layers[0] = PipelineFirstLayer(layers[0], device_rank, group=group)
    layers[-1] = PipelineLastLayer(
        layers[-1],
        device_rank,
        world_size,
        group=group,
    )

    if isinstance(inner_model_instance, GptOssMoeModel):
        inner_model_instance.layer_types = inner_model_instance.layer_types[  # type: ignore
            start_layer:end_layer
        ]
        # We can assume the model has at least one layer thanks to placement.
        # If a layer type doesn't exist, we can set it to 0.
        inner_model_instance.swa_idx = (
            0
            if "sliding_attention" not in inner_model_instance.layer_types  # type: ignore
            else inner_model_instance.layer_types.index(  # type: ignore
                "sliding_attention"
            )
        )
        inner_model_instance.ga_idx = (
            0
            if "full_attention" not in inner_model_instance.layer_types  # type: ignore
            else inner_model_instance.layer_types.index(  # type: ignore
                "full_attention"
            )
        )

    if isinstance(inner_model_instance, Step35InnerModel):
        inner_model_instance.num_layers = len(layers)
        sliding_layers = [
            i for i, layer in enumerate(layers) if getattr(layer, "is_sliding", False)
        ]
        full_layers = [
            i
            for i, layer in enumerate(layers)
            if not getattr(layer, "is_sliding", True)
        ]
        inner_model_instance._swa_idx = 0 if not sliding_layers else sliding_layers[0]
        inner_model_instance._full_idx = 0 if not full_layers else full_layers[0]

    if isinstance(
        inner_model_instance, (Qwen3_5TextModelInner, Qwen3NextInnerModel)
    ) or _is_native_qwen_vlm_language_model(inner_model_instance):
        full_attn_layers = [
            i for i, layer in enumerate(layers) if not getattr(layer, "is_linear", True)
        ]
        linear_layers = [
            i for i, layer in enumerate(layers) if getattr(layer, "is_linear", False)
        ]
        inner_model_instance.fa_idx = full_attn_layers[0] if full_attn_layers else 0
        inner_model_instance.ssm_idx = linear_layers[0] if linear_layers else 0
        if not full_attn_layers or not linear_layers:
            _patch_hybrid_cache(
                cast(Qwen3_5TextModel | Qwen3NextModel, model),
                fa_idx=inner_model_instance.fa_idx,
                has_full_attn=bool(full_attn_layers),
                ssm_idx=inner_model_instance.ssm_idx,
                has_linear=bool(linear_layers),
            )

    _slice_gemma3n_pipeline_state(
        inner_model_instance,
        start_layer,
        end_layer,
    )
    _slice_qwen3_vl_deepstack_inputs(
        inner_model_instance,
        start_layer,
        end_layer,
    )

    if isinstance(inner_model_instance, NemotronHInnerModel):
        # NemotronH uses block_type: "M" (Mamba/SSM), "*" (Attention), "E" (MoE), "-" (MLP)
        # Only "M" and "*" blocks have cache entries.
        # Recompute fa_idx and ssm_idx as cache-array indices for the shard's layers.
        cache_idx = 0
        fa_idx: int | None = None
        ssm_idx: int | None = None
        for layer in layers:
            block_type = getattr(layer, "block_type", None)
            if block_type == "*":
                if fa_idx is None:
                    fa_idx = cache_idx
                cache_idx += 1
            elif block_type == "M":
                if ssm_idx is None:
                    ssm_idx = cache_idx
                cache_idx += 1
        has_attn = fa_idx is not None
        has_mamba = ssm_idx is not None
        inner_model_instance.fa_idx = fa_idx if fa_idx is not None else 0
        inner_model_instance.ssm_idx = ssm_idx if ssm_idx is not None else 0
        if not has_attn or not has_mamba:
            _patch_hybrid_cache(
                cast(NemotronHModel, model),
                fa_idx=inner_model_instance.fa_idx,
                has_full_attn=has_attn,
                ssm_idx=inner_model_instance.ssm_idx,
                has_linear=has_mamba,
            )

    full_previous_kvs = getattr(inner_model_instance, "previous_kvs", None)
    if isinstance(full_previous_kvs, list):
        # gemma4-family: layer types, the KV-sharing graph, and make_cache
        # all derive from FULL-config indices — re-key them to the slice.
        sliced_prev = cast("list[int]", full_previous_kvs)[start_layer:end_layer]
        if any(prev_idx < start_layer for prev_idx in sliced_prev):
            # A KV-shared layer would consume K/V produced on an earlier
            # rank — a real cross-rank tensor dependency the pipeline does
            # not carry. KV-shared models (gemma4 E-series) are small
            # enough to never need sharding; fail loud rather than compute
            # silently wrong attention.
            raise ValueError(
                "This model shares KV caches across layers (gemma 4 "
                "E-series) and cannot be split across nodes: the pipeline "
                f"slice [{start_layer}, {end_layer}) would consume K/V "
                "produced on an earlier rank, which the pipeline does not "
                "carry — attention would be silently wrong. Place this "
                "model on a single node instead (KV-shared models are "
                "small enough to fit)."
            )
        inner_model_instance.previous_kvs = [
            prev_idx - start_layer for prev_idx in sliced_prev
        ]
        # The inner trunk stores its ModelArgs as `config` (and snapshots
        # num_hidden_layers at init); the outer Model shares the same args
        # object as `args` — one patch covers make_cache and the masks.
        gemma_args_source: object | None = getattr(
            inner_model_instance, "args", None
        ) or getattr(inner_model_instance, "config", None)
        if gemma_args_source is None:
            raise ValueError(
                "gemma4-family trunk exposes previous_kvs but neither args "
                "nor config — cannot re-key the slice"
            )
        gemma_args = cast(_Gemma4ArgsLike, gemma_args_source)
        gemma_args.layer_types = list(gemma_args.layer_types)[start_layer:end_layer]
        gemma_args.num_hidden_layers = len(layers)
        if hasattr(inner_model_instance, "num_hidden_layers"):
            inner_model_instance.num_hidden_layers = len(layers)
        # make_cache builds (num_hidden_layers - num_kv_shared_layers)
        # caches over layer_types; recompute the shared tail for the slice
        # (zero for the dense/MoE models that pass the edge check above
        # with shared layers absent).
        local_prev = inner_model_instance.previous_kvs
        shared_tail = 0
        for local_idx in range(len(local_prev) - 1, -1, -1):
            if local_prev[local_idx] != local_idx:
                shared_tail += 1
            else:
                break
        gemma_args.num_kv_shared_layers = shared_tail

    _set_layers(model, layers)

    assert isinstance(layers, list), (
        "Expected a list of layers after auto-parallel initialisation"
    )

    return patch_pipeline_model(model, group)


def patch_pipeline_model[T](model: T, group: mx.distributed.Group) -> T:
    def _patch_one(target: object) -> None:
        cls = target.__class__
        if getattr(cls, "_exo_pipeline_patched", False):
            return

        original_call = cls.__call__
        cache_arg_index: int | None = None
        for idx, (param_name, param) in enumerate(
            list(signature(original_call).parameters.items())[1:]
        ):
            if param_name == "cache" and param.kind in (
                param.POSITIONAL_ONLY,
                param.POSITIONAL_OR_KEYWORD,
            ):
                cache_arg_index = idx
                break

        def patched_call(
            self: object,
            *args: object,
            **kwargs: object,
        ) -> mx.array:
            logits: mx.array = original_call(self, *args, **kwargs)  # type: ignore[misc]
            cache = kwargs.get("cache")
            if (
                cache is None
                and cache_arg_index is not None
                and cache_arg_index < len(args)
            ):
                cache = args[cache_arg_index]

            # Add dependency to the final cache entry so MLX evaluates any
            # distributed send/recv work before callers observe the logits.
            # mlx-vlm's multimodal generate_step invokes model.language_model
            # directly, so pipeline-parallel Gemma 4 needs this patch on both
            # the top-level model and the nested language model.
            if cache is not None:
                logits_array = logits.logits if hasattr(logits, "logits") else logits  # type: ignore[attr-defined]
                last = cache[-1]  # type: ignore[index]
                dep_cache = last[0] if hasattr(last, "caches") else last  # type: ignore[index]
                if hasattr(dep_cache, "keys") and dep_cache.keys is not None:  # type: ignore[attr-defined]
                    dep_cache.keys = mx.depends(dep_cache.keys, logits_array)  # type: ignore[attr-defined]

            return logits

        cls.__call__ = patched_call
        cls._exo_pipeline_patched = True  # type: ignore[attr-defined]

    _patch_one(model)

    language_model = getattr(model, "language_model", None)
    if isinstance(language_model, nn.Module) and language_model is not model:
        _patch_one(language_model)

    return model


def patch_tensor_model[T](model: T) -> T:
    """Patch model's __call__ to ensure distributed ops sync during inference."""
    cls = model.__class__
    original_call = cls.__call__
    cache_arg_index: int | None = None
    for idx, (param_name, param) in enumerate(
        list(signature(original_call).parameters.items())[1:]
    ):
        if param_name == "cache" and param.kind in (
            param.POSITIONAL_ONLY,
            param.POSITIONAL_OR_KEYWORD,
        ):
            cache_arg_index = idx
            break

    def patched_call(
        self: T,
        *args: object,
        **kwargs: object,
    ) -> mx.array:
        logits: mx.array = original_call(self, *args, **kwargs)  # pyright: ignore[reportAny]
        cache: object = kwargs.get("cache")
        if (
            cache is None
            and cache_arg_index is not None
            and cache_arg_index < len(args)
        ):
            cache = args[cache_arg_index]
        if cache is None:
            for value in args:
                if isinstance(value, Mapping) and "cache" in value:
                    cache = cast(Mapping[object, object], value).get("cache")
                    break
        if cache is None:
            for value in kwargs.values():
                if isinstance(value, Mapping) and "cache" in value:
                    cache = cast(Mapping[object, object], value).get("cache")
                    break

        # Add dependency to last cache entry to ensure distributed ops are evaluated
        if isinstance(cache, (list, tuple)) and cache:
            last = cast(object, cache[-1])
            dep_cache = (
                cast(_CacheContainer, last)[0] if hasattr(last, "caches") else last
            )
            if hasattr(dep_cache, "keys"):
                cache_with_keys = cast(_CacheWithKeys, dep_cache)
                cache_with_keys.keys = mx.depends(cache_with_keys.keys, logits)

        return logits

    cls.__call__ = patched_call
    return model


def tensor_auto_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    timeout_seconds: float,
    on_timeout: TimeoutCallback | None,
    on_layer_loaded: LayerLoadedCallback | None,
    *,
    generation_model: nn.Module | None = None,
) -> nn.Module:
    """Shard a language trunk and patch its logits-returning generation model.

    Native VLMs wrap their language trunk in a multimodal model whose call
    returns a structured output. ``model`` is therefore the object whose
    weights and layers are sharded, while ``generation_model`` is the optional
    Skulk compatibility wrapper whose call participates in distributed
    synchronization.
    """
    all_to_sharded_linear = partial(
        shard_linear,
        sharding="all-to-sharded",
        group=group,
    )
    sharded_to_all_linear = partial(
        shard_linear,
        sharding="sharded-to-all",
        group=group,
    )

    segments: int = 1

    def _all_to_sharded(path: str, weight: mx.array):
        if path.endswith("bias"):
            logger.info(f"Sharding bias for {path} - all to sharded")
            return weight.ndim - 1, segments
        return max(weight.ndim - 2, 0), segments

    all_to_sharded_linear_in_place = partial(
        shard_inplace,
        sharding=_all_to_sharded,  # type: ignore
        group=group,
    )

    n = group.size()

    def _sharded_to_all(path: str, weight: mx.array):
        if path.endswith("bias"):
            logger.info(f"Sharding bias for {path} - sharded to all")
            weight /= n
            return None
        return -1, segments

    sharded_to_all_linear_in_place = partial(
        shard_inplace,
        sharding=_sharded_to_all,  # type: ignore
        group=group,
    )

    if isinstance(model, (LlamaModel, Ministral3Model)):
        tensor_parallel_sharding_strategy = LlamaShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(model, (DeepseekV3Model, DeepseekV32Model, KimiK25Model)):
        tensor_parallel_sharding_strategy = DeepSeekShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(model, MiniMaxModel):
        tensor_parallel_sharding_strategy = MiniMaxShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(model, GLM4MoeLiteModel):
        tensor_parallel_sharding_strategy = GLM4MoeLiteShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(model, Glm4MoeModel):
        tensor_parallel_sharding_strategy = Glm4MoeShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(
        model, (Qwen3MoeModel, Qwen3NextModel, Qwen3_5TextModel, Qwen3_5MoeModel)
    ) or _is_native_qwen_vlm_language_model(model):
        tensor_parallel_sharding_strategy = QwenShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(model, GptOssModel):
        tensor_parallel_sharding_strategy = GptOssShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(model, Step35Model):
        tensor_parallel_sharding_strategy = Step35ShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    elif isinstance(model, NemotronHModel):
        tensor_parallel_sharding_strategy = NemotronHShardingStrategy(
            group,
            all_to_sharded_linear,
            sharded_to_all_linear,
            all_to_sharded_linear_in_place,
            sharded_to_all_linear_in_place,
        )
    else:
        raise ValueError(f"Unsupported model type: {type(model)}")

    model = tensor_parallel_sharding_strategy.shard_model(
        model, timeout_seconds, on_timeout, on_layer_loaded
    )
    patch_target = model if generation_model is None else generation_model
    return patch_tensor_model(patch_target)


def _is_native_qwen_vlm_language_model(model: nn.Module) -> bool:
    """Return whether ``model`` is a supported MLX-VLM Qwen language component.

    Tensor placement receives MLX-VLM's outer ``LanguageModel`` while pipeline
    placement slices its nested ``Qwen3_5Model`` or ``Qwen3_5MoeModel``. Both
    own family-specific sharding state, but only the outer class exposes
    ``model_type``.
    """
    module_name = type(model).__module__
    if not module_name.startswith("mlx_vlm.models.qwen3_5"):
        return False
    model_type = getattr(model, "model_type", None)
    if model_type in {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }:
        return True
    return type(model).__name__ in {"Qwen3_5Model", "Qwen3_5MoeModel"}


def _is_qwen3_vl_pipeline_trunk(model: nn.Module) -> bool:
    """Return whether ``model`` owns Qwen3-VL's deep-stack language layers."""
    return (
        type(model).__module__.startswith("mlx_vlm.models.qwen3_vl.language")
        and type(model).__name__ == "Qwen3VLModel"
    )


class TensorParallelShardingStrategy(ABC):
    def __init__(
        self,
        group: mx.distributed.Group,
        all_to_sharded_linear: Callable[..., nn.Linear],
        sharded_to_all_linear: Callable[..., nn.Linear],
        all_to_sharded_linear_in_place: Callable[..., None],
        sharded_to_all_linear_in_place: Callable[..., None],
    ):
        self.all_to_sharded_linear = all_to_sharded_linear
        self.sharded_to_all_linear = sharded_to_all_linear
        self.all_to_sharded_linear_in_place = all_to_sharded_linear_in_place
        self.sharded_to_all_linear_in_place = sharded_to_all_linear_in_place
        self.group = group
        self.N = group.size()

    @abstractmethod
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module: ...


class LlamaShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(LlamaModel, model)
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            # Force load weights before sharding to avoid FAST_SYNCH deadlock
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)
            layer.self_attn.q_proj = self.all_to_sharded_linear(layer.self_attn.q_proj)
            layer.self_attn.k_proj = self.all_to_sharded_linear(layer.self_attn.k_proj)
            layer.self_attn.v_proj = self.all_to_sharded_linear(layer.self_attn.v_proj)
            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)
            layer.self_attn.n_heads //= self.N
            if layer.self_attn.n_kv_heads is not None:
                layer.self_attn.n_kv_heads //= self.N

            layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
            layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
            layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)
            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)
        return model


def _set_layers(model: nn.Module, layers: list[_LayerCallable]) -> None:
    inner_model_instance = get_inner_model(model)
    if hasattr(inner_model_instance, "layers"):
        inner_model_instance.layers = layers

        # Update DeepSeek V3 specific parameters when layers are shrunk
        if isinstance(
            model, (DeepseekV3Model, DeepseekV32Model, Glm4MoeModel, KimiK25Model)
        ) and hasattr(inner_model_instance, "num_layers"):
            logger.info(
                f"Setting num_layers to {len(layers)} for model {model.model.__class__.__name__}"
            )
            inner_model_instance.start_idx = 0
            inner_model_instance.end_idx = len(layers)
            inner_model_instance.num_layers = len(layers)
        elif isinstance(model, Qwen3MoeModel):
            logger.info(
                f"Setting num_hidden_layers to {len(layers)} for model {model.model.__class__.__name__}"
            )
            inner_model_instance.num_hidden_layers = len(layers)
    elif hasattr(inner_model_instance, "h"):
        inner_model_instance.h = layers
    else:
        raise ValueError("Model must have either a 'layers' or 'h' attribute")


class DeepSeekShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(DeepseekV3Model, model)
        total = len(model.layers)

        for i, layer in enumerate(model.layers):
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)

            # Shard the self attention
            if layer.self_attn.q_lora_rank is None:
                layer.self_attn.q_proj = self.all_to_sharded_linear(
                    layer.self_attn.q_proj
                )
            else:
                layer.self_attn.q_b_proj = self.all_to_sharded_linear(
                    layer.self_attn.q_b_proj
                )

            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)
            layer.self_attn.num_heads //= self.N

            # Logic from upstream mlx
            num_heads = layer.self_attn.num_heads
            sh = self.group.rank() * num_heads
            eh = sh + num_heads

            def shard_heads(w: mx.array, sh: int = sh, eh: int = eh) -> mx.array:
                return w[sh:eh]

            layer.self_attn.embed_q.apply(shard_heads)
            layer.self_attn.unembed_out.apply(shard_heads)

            # Shard the MLP
            if isinstance(layer.mlp, (DeepseekV3MLP, DeepseekV32MLP)):
                layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
                layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
                layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)

            # Shard the MoE.
            else:
                if getattr(layer.mlp, "shared_experts", None) is not None:
                    self.all_to_sharded_linear_in_place(
                        layer.mlp.shared_experts.gate_proj
                    )
                    self.sharded_to_all_linear_in_place(
                        layer.mlp.shared_experts.down_proj
                    )
                    self.all_to_sharded_linear_in_place(
                        layer.mlp.shared_experts.up_proj
                    )
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.gate_proj)
                self.sharded_to_all_linear_in_place(layer.mlp.switch_mlp.down_proj)
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.up_proj)
                layer.mlp = ShardedMoE(layer.mlp)  # type: ignore
                layer.mlp.sharding_group = self.group

            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)

        return model


class ShardedMoE(CustomMlxLayer):
    """Wraps any MoE layer with distributed sum_gradients / all_sum."""

    def __init__(self, layer: _LayerCallable):
        super().__init__(layer)
        self.sharding_group: mx.distributed.Group | None = None

    def __call__(
        self,
        x: mx.array,
        *args: object,
        **kwargs: object,
    ) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        y = self.original_layer.__call__(x, *args, **kwargs)
        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        return y


class GLM4MoeLiteShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(GLM4MoeLiteModel, model)
        total = len(model.layers)  # type: ignore
        for i, layer in enumerate(model.layers):  # type: ignore
            layer = cast(Glm4MoeLiteDecoderLayer, layer)
            eval_with_timeout(
                layer.parameters(),
                timeout_seconds / total,
                on_timeout,
            )
            if layer.self_attn.q_lora_rank is None:  # type: ignore
                layer.self_attn.q_proj = self.all_to_sharded_linear(
                    layer.self_attn.q_proj
                )
            else:
                layer.self_attn.q_b_proj = self.all_to_sharded_linear(
                    layer.self_attn.q_b_proj
                )

            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)
            layer.self_attn.num_heads //= self.N

            # Logic from upstream mlx
            num_heads = layer.self_attn.num_heads
            sh = self.group.rank() * num_heads
            eh = sh + num_heads

            def shard_heads(w: mx.array, sh: int = sh, eh: int = eh) -> mx.array:
                return w[sh:eh]

            layer.self_attn.embed_q.apply(shard_heads)
            layer.self_attn.unembed_out.apply(shard_heads)

            if isinstance(layer.mlp, Glm4MoeLiteMLP):
                layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
                layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
                layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)

            else:
                if getattr(layer.mlp, "shared_experts", None) is not None:
                    self.all_to_sharded_linear_in_place(
                        layer.mlp.shared_experts.gate_proj
                    )
                    self.sharded_to_all_linear_in_place(
                        layer.mlp.shared_experts.down_proj
                    )
                    self.all_to_sharded_linear_in_place(
                        layer.mlp.shared_experts.up_proj
                    )
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.gate_proj)
                self.sharded_to_all_linear_in_place(layer.mlp.switch_mlp.down_proj)
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.up_proj)
                layer.mlp = ShardedMoE(layer.mlp)  # type: ignore
                layer.mlp.sharding_group = self.group  # type: ignore
            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)

        return model


class WrappedMiniMaxAttention(CustomMlxLayer):
    def __init__(self, layer: _LayerCallable, group: mx.distributed.Group):
        super().__init__(layer)
        self.group = group

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: "Cache | None" = None,
    ) -> mx.array:
        batch_dim, seq_dim, _ = x.shape

        self._original_layer = cast(MiniMaxAttention, self.original_layer)  # type: ignore

        queries: mx.array = self._original_layer.q_proj(x)
        keys: mx.array = self._original_layer.k_proj(x)
        values: mx.array = self._original_layer.v_proj(x)

        if getattr(self, "use_qk_norm", False):
            q_dim = queries.shape[-1]
            k_dim = keys.shape[-1]
            n = self.group.size()

            qk = mx.concatenate(
                [queries, keys], axis=-1
            )  # (batch_dim, seq_dim, q_dim + k_dim)
            qk = mx.distributed.all_gather(
                qk, group=self.group
            )  # (n*batch_dim, seq_dim, q_dim + k_dim)

            qk = qk.reshape(n, batch_dim, seq_dim, q_dim + k_dim).transpose(1, 2, 0, 3)
            queries = qk[..., :q_dim].reshape(
                batch_dim, seq_dim, -1
            )  # (batch_dim, seq_dim, n * q_dim)
            keys = qk[..., q_dim:].reshape(
                batch_dim, seq_dim, -1
            )  # (batch_dim, seq_dim, n * k_dim)

            queries = self._original_layer.q_norm(queries)
            keys = self._original_layer.k_norm(keys)

            # Split back and take this rank's portion
            queries = mx.split(queries, n, axis=-1)[self.group.rank()]
            keys = mx.split(keys, n, axis=-1)[self.group.rank()]

        queries = queries.reshape(
            batch_dim, seq_dim, self._original_layer.num_attention_heads, -1
        ).transpose(0, 2, 1, 3)
        keys = keys.reshape(
            batch_dim, seq_dim, self._original_layer.num_key_value_heads, -1
        ).transpose(0, 2, 1, 3)
        values = values.reshape(
            batch_dim, seq_dim, self._original_layer.num_key_value_heads, -1
        ).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = self._original_layer.rope(queries, offset=cache.offset)
            keys = self._original_layer.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self._original_layer.rope(queries)
            keys = self._original_layer.rope(keys)

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self._original_layer.scale,  # type: ignore
            mask=mask,
        )

        output = output.transpose(0, 2, 1, 3).reshape(batch_dim, seq_dim, -1)

        return self._original_layer.o_proj(output)


class MiniMaxShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(MiniMaxModel, model)
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)
            # Shard the self attention
            layer.self_attn.q_proj = self.all_to_sharded_linear(layer.self_attn.q_proj)
            layer.self_attn.k_proj = self.all_to_sharded_linear(layer.self_attn.k_proj)
            layer.self_attn.v_proj = self.all_to_sharded_linear(layer.self_attn.v_proj)
            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)

            layer.self_attn.num_attention_heads //= self.N
            layer.self_attn.num_key_value_heads //= self.N

            layer.self_attn = WrappedMiniMaxAttention(layer.self_attn, self.group)  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]

            # Shard the MoE.
            self.all_to_sharded_linear_in_place(
                layer.block_sparse_moe.switch_mlp.gate_proj
            )
            self.sharded_to_all_linear_in_place(
                layer.block_sparse_moe.switch_mlp.down_proj
            )
            self.all_to_sharded_linear_in_place(
                layer.block_sparse_moe.switch_mlp.up_proj
            )
            layer.block_sparse_moe = ShardedMoE(layer.block_sparse_moe)  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
            layer.block_sparse_moe.sharding_group = self.group  # pyright: ignore[reportAttributeAccessIssue]
            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)
        return model


class QwenShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(
            Qwen3MoeModel | Qwen3NextModel | Qwen3_5TextModel | Qwen3_5MoeModel,
            model,
        )
        model_layers = cast(list[nn.Module], model.layers)
        total = len(model_layers)
        for i, layer in enumerate(model_layers):
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)
            # Shard the self attention
            if isinstance(layer, Qwen3MoeDecoderLayer):
                attention = cast(_ShardedQwenAttention, cast(object, layer.self_attn))
                attention.q_proj = self.all_to_sharded_linear(attention.q_proj)
                attention.k_proj = self.all_to_sharded_linear(attention.k_proj)
                attention.v_proj = self.all_to_sharded_linear(attention.v_proj)
                attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
                attention.n_heads //= self.N
                attention.n_kv_heads //= self.N
            else:
                qwen_layer = layer
                if hasattr(qwen_layer, "linear_attn"):
                    linear_attn = cast(object, qwen_layer.linear_attn)

                    if hasattr(linear_attn, "in_proj_qkvz"):
                        next_linear_attn = cast(Qwen3NextGatedDeltaNet, linear_attn)
                        # Qwen3-Next: combined projections
                        next_linear_attn.in_proj_qkvz = self.all_to_sharded_linear(
                            next_linear_attn.in_proj_qkvz
                        )
                        next_linear_attn.in_proj_ba = self.all_to_sharded_linear(
                            next_linear_attn.in_proj_ba
                        )
                    else:
                        qwen35_linear_attn = cast(Qwen3_5GatedDeltaNet, linear_attn)
                        # Qwen3.5: separate projections
                        # in_proj_qkv has sections [q(key_dim), k(key_dim), v(value_dim)]
                        # that must be split section-aware, not as a contiguous block
                        key_dim = qwen35_linear_attn.key_dim
                        value_dim = qwen35_linear_attn.value_dim
                        qwen35_linear_attn.in_proj_qkv = shard_linear(
                            qwen35_linear_attn.in_proj_qkv,
                            "all-to-sharded",
                            segments=[key_dim, key_dim + key_dim],
                            group=self.group,
                        )
                        qwen35_linear_attn.in_proj_z = self.all_to_sharded_linear(
                            qwen35_linear_attn.in_proj_z
                        )
                        qwen35_linear_attn.in_proj_b = self.all_to_sharded_linear(
                            qwen35_linear_attn.in_proj_b
                        )
                        qwen35_linear_attn.in_proj_a = self.all_to_sharded_linear(
                            qwen35_linear_attn.in_proj_a
                        )
                    qwen35_or_next_linear_attn = cast(_ShardedGdnModule, linear_attn)
                    qwen35_or_next_linear_attn.out_proj = self.sharded_to_all_linear(
                        qwen35_or_next_linear_attn.out_proj
                    )

                    # Shard conv1d: depthwise conv with non-contiguous channel slicing.
                    # Channel layout is [q(key_dim), k(key_dim), v(value_dim)].
                    # Each rank takes its head-slice from each of the three sections.
                    rank = self.group.rank()
                    key_dim = qwen35_or_next_linear_attn.key_dim
                    value_dim = qwen35_or_next_linear_attn.value_dim
                    key_dim_shard = key_dim // self.N
                    value_dim_shard = value_dim // self.N

                    q_idx = mx.arange(rank * key_dim_shard, (rank + 1) * key_dim_shard)
                    k_idx = mx.arange(
                        key_dim + rank * key_dim_shard,
                        key_dim + (rank + 1) * key_dim_shard,
                    )
                    v_idx = mx.arange(
                        2 * key_dim + rank * value_dim_shard,
                        2 * key_dim + (rank + 1) * value_dim_shard,
                    )
                    conv_indices = mx.concatenate([q_idx, k_idx, v_idx])
                    qwen35_or_next_linear_attn.conv1d.weight = (
                        qwen35_or_next_linear_attn.conv1d.weight[conv_indices]
                    )
                    new_conv_dim = key_dim_shard * 2 + value_dim_shard
                    qwen35_or_next_linear_attn.conv1d.groups = new_conv_dim

                    num_v_shard = qwen35_or_next_linear_attn.num_v_heads // self.N
                    v_start = rank * num_v_shard
                    v_end = v_start + num_v_shard
                    qwen35_or_next_linear_attn.A_log = qwen35_or_next_linear_attn.A_log[
                        v_start:v_end
                    ]
                    qwen35_or_next_linear_attn.dt_bias = (
                        qwen35_or_next_linear_attn.dt_bias[v_start:v_end]
                    )

                    qwen35_or_next_linear_attn.num_k_heads //= self.N
                    qwen35_or_next_linear_attn.num_v_heads //= self.N
                    qwen35_or_next_linear_attn.key_dim = (
                        qwen35_or_next_linear_attn.head_k_dim
                        * qwen35_or_next_linear_attn.num_k_heads
                    )
                    qwen35_or_next_linear_attn.value_dim = (
                        qwen35_or_next_linear_attn.head_v_dim
                        * qwen35_or_next_linear_attn.num_v_heads
                    )
                    qwen35_or_next_linear_attn.conv_dim = (
                        qwen35_or_next_linear_attn.key_dim * 2
                        + qwen35_or_next_linear_attn.value_dim
                    )
                else:
                    dense_attention = cast(
                        _ShardedDenseAttention, cast(object, qwen_layer.self_attn)
                    )
                    dense_attention.q_proj = self.all_to_sharded_linear(
                        dense_attention.q_proj
                    )
                    dense_attention.k_proj = self.all_to_sharded_linear(
                        dense_attention.k_proj
                    )
                    dense_attention.v_proj = self.all_to_sharded_linear(
                        dense_attention.v_proj
                    )
                    dense_attention.o_proj = self.sharded_to_all_linear(
                        dense_attention.o_proj
                    )
                    dense_attention.num_attention_heads //= self.N
                    dense_attention.num_key_value_heads //= self.N

            # Shard the MoE.
            layer_mlp = cast(object, layer.mlp)
            if isinstance(
                layer_mlp,
                (
                    Qwen3MoeSparseMoeBlock,
                    Qwen3NextSparseMoeBlock,
                    Qwen3_5SparseMoeBlock,
                ),
            ) or hasattr(layer_mlp, "switch_mlp"):
                sparse_mlp = cast(Qwen3NextSparseMoeBlock, layer_mlp)
                self.all_to_sharded_linear_in_place(sparse_mlp.switch_mlp.gate_proj)
                self.sharded_to_all_linear_in_place(sparse_mlp.switch_mlp.down_proj)
                self.all_to_sharded_linear_in_place(sparse_mlp.switch_mlp.up_proj)
                if not isinstance(sparse_mlp, Qwen3MoeSparseMoeBlock):
                    self.all_to_sharded_linear_in_place(
                        sparse_mlp.shared_expert.gate_proj
                    )
                    self.sharded_to_all_linear_in_place(
                        sparse_mlp.shared_expert.down_proj
                    )
                    self.all_to_sharded_linear_in_place(
                        sparse_mlp.shared_expert.up_proj
                    )
                sharded_mlp = ShardedMoE(cast(_LayerCallable, cast(object, sparse_mlp)))
                sharded_mlp.sharding_group = self.group
                layer.mlp = sharded_mlp  # pyright: ignore[reportAttributeAccessIssue]

            # Shard the MLP
            else:
                dense_mlp = cast(_ShardedDenseMlp, cast(object, layer.mlp))
                dense_mlp.gate_proj = self.all_to_sharded_linear(dense_mlp.gate_proj)
                dense_mlp.down_proj = self.sharded_to_all_linear(dense_mlp.down_proj)
                dense_mlp.up_proj = self.all_to_sharded_linear(dense_mlp.up_proj)

            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)
        return model


class Glm4MoeShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(Glm4MoeModel, model)
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)

            layer.self_attn.q_proj = self.all_to_sharded_linear(layer.self_attn.q_proj)
            layer.self_attn.k_proj = self.all_to_sharded_linear(layer.self_attn.k_proj)
            layer.self_attn.v_proj = self.all_to_sharded_linear(layer.self_attn.v_proj)
            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)
            layer.self_attn.n_heads //= self.N
            layer.self_attn.n_kv_heads //= self.N

            if isinstance(layer.mlp, MoE):
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.gate_proj)
                self.sharded_to_all_linear_in_place(layer.mlp.switch_mlp.down_proj)
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.up_proj)
                if getattr(layer.mlp, "shared_experts", None) is not None:
                    self.all_to_sharded_linear_in_place(
                        layer.mlp.shared_experts.gate_proj
                    )
                    self.sharded_to_all_linear_in_place(
                        layer.mlp.shared_experts.down_proj
                    )
                    self.all_to_sharded_linear_in_place(
                        layer.mlp.shared_experts.up_proj
                    )
                layer.mlp = ShardedMoE(layer.mlp)  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
                layer.mlp.sharding_group = self.group

            else:
                layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
                layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
                layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)

            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)
        return model


class GptOssShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(GptOssMoeModel, model)
        total = len(model.layers)

        for i, layer in enumerate(model.layers):
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)
            layer.self_attn.q_proj = self.all_to_sharded_linear(layer.self_attn.q_proj)
            layer.self_attn.k_proj = self.all_to_sharded_linear(layer.self_attn.k_proj)
            layer.self_attn.v_proj = self.all_to_sharded_linear(layer.self_attn.v_proj)
            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)

            layer.self_attn.num_attention_heads //= self.N
            layer.self_attn.num_key_value_heads //= self.N
            layer.self_attn.num_key_value_groups = (
                layer.self_attn.num_attention_heads
                // layer.self_attn.num_key_value_heads
            )

            layer.self_attn.sinks = layer.self_attn.sinks[
                layer.self_attn.num_attention_heads
                * self.group.rank() : layer.self_attn.num_attention_heads
                * (self.group.rank() + 1)
            ]

            self.all_to_sharded_linear_in_place(layer.mlp.experts.gate_proj)
            self.sharded_to_all_linear_in_place(layer.mlp.experts.down_proj)
            self.all_to_sharded_linear_in_place(layer.mlp.experts.up_proj)

            layer.mlp = ShardedMoE(layer.mlp)  # type: ignore
            layer.mlp.sharding_group = self.group  # pyright: ignore[reportAttributeAccessIssue]
            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)
        return model


class Step35ShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(Step35Model, model)
        total = len(model.layers)

        for i, layer in enumerate(model.layers):
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)
            layer.self_attn.q_proj = self.all_to_sharded_linear(layer.self_attn.q_proj)
            layer.self_attn.k_proj = self.all_to_sharded_linear(layer.self_attn.k_proj)
            layer.self_attn.v_proj = self.all_to_sharded_linear(layer.self_attn.v_proj)
            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)

            layer.self_attn.num_heads //= self.N
            layer.self_attn.num_kv_heads //= self.N

            if getattr(layer.self_attn, "use_head_wise_attn_gate", False):
                layer.self_attn.g_proj = self.all_to_sharded_linear(
                    layer.self_attn.g_proj
                )

            if isinstance(layer.mlp, Step35MLP):
                layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
                layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)
                layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
            else:
                layer.mlp.sharding_group = self.group
                self.all_to_sharded_linear_in_place(layer.mlp.share_expert.gate_proj)
                self.all_to_sharded_linear_in_place(layer.mlp.share_expert.up_proj)
                self.sharded_to_all_linear_in_place(layer.mlp.share_expert.down_proj)
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.gate_proj)
                self.all_to_sharded_linear_in_place(layer.mlp.switch_mlp.up_proj)
                self.sharded_to_all_linear_in_place(layer.mlp.switch_mlp.down_proj)

            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)
        return model


class NemotronHShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
        timeout_seconds: float,
        on_timeout: TimeoutCallback | None,
        on_layer_loaded: LayerLoadedCallback | None,
    ) -> nn.Module:
        model = cast(NemotronHModel, model)
        rank = self.group.rank()
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            eval_with_timeout(layer.parameters(), timeout_seconds / total, on_timeout)

            mixer = layer.mixer

            if isinstance(mixer, NemotronHAttention):
                mixer.q_proj = self.all_to_sharded_linear(mixer.q_proj)
                mixer.k_proj = self.all_to_sharded_linear(mixer.k_proj)
                mixer.v_proj = self.all_to_sharded_linear(mixer.v_proj)
                mixer.o_proj = self.sharded_to_all_linear(mixer.o_proj)
                mixer.num_heads //= self.N
                mixer.num_key_value_heads //= self.N

            elif isinstance(mixer, NemotronHMamba2Mixer):
                self._shard_mamba2_mixer(mixer, rank)

            elif isinstance(mixer, NemotronHMoE):
                # Shard routed experts (SwitchMLP uses fc1/fc2)
                self.all_to_sharded_linear_in_place(mixer.switch_mlp.fc1)
                self.sharded_to_all_linear_in_place(mixer.switch_mlp.fc2)
                # Shard shared expert in-place (no all-reduce — ShardedMoE handles that)
                if hasattr(mixer, "shared_experts"):
                    self.all_to_sharded_linear_in_place(mixer.shared_experts.up_proj)
                    self.sharded_to_all_linear_in_place(mixer.shared_experts.down_proj)
                mixer = ShardedMoE(mixer)  # pyright: ignore[reportArgumentType]
                mixer.sharding_group = self.group
                layer.mixer = mixer  # pyright: ignore[reportAttributeAccessIssue]

            mx.eval(layer)
            if on_layer_loaded is not None:
                on_layer_loaded(i, total)
        return model

    def _shard_mamba2_mixer(self, mixer: NemotronHMamba2Mixer, rank: int) -> None:
        """Shard the Mamba2 mixer along the head dimension."""
        world_size = self.N
        num_heads = mixer.num_heads
        head_dim = mixer.head_dim
        n_groups = mixer.n_groups
        ssm_state_size = mixer.ssm_state_size
        intermediate_size = mixer.intermediate_size  # = num_heads * head_dim

        # Per-rank sizes
        heads_per_rank = num_heads // world_size
        groups_per_rank = n_groups // world_size
        is_per_rank = heads_per_rank * head_dim
        bc_per_rank = groups_per_rank * ssm_state_size

        # === in_proj: output layout is [gate:IS | conv_ssm:IS | B:NG*SS | C:NG*SS | dt:NH] ===
        gate_start = 0
        conv_ssm_start = intermediate_size
        b_start = 2 * intermediate_size
        c_start = b_start + n_groups * ssm_state_size
        dt_start = c_start + n_groups * ssm_state_size

        # Build index tensor for this rank's slice of each section
        gate_idx = mx.arange(
            gate_start + rank * is_per_rank, gate_start + (rank + 1) * is_per_rank
        )
        conv_ssm_idx = mx.arange(
            conv_ssm_start + rank * is_per_rank,
            conv_ssm_start + (rank + 1) * is_per_rank,
        )
        b_idx = mx.arange(
            b_start + rank * bc_per_rank, b_start + (rank + 1) * bc_per_rank
        )
        c_idx = mx.arange(
            c_start + rank * bc_per_rank, c_start + (rank + 1) * bc_per_rank
        )
        dt_idx = mx.arange(
            dt_start + rank * heads_per_rank, dt_start + (rank + 1) * heads_per_rank
        )

        indices = mx.concatenate([gate_idx, conv_ssm_idx, b_idx, c_idx, dt_idx])
        mixer.in_proj.weight = mixer.in_proj.weight[indices]

        # === out_proj: input is intermediate_size (sharded) → hidden_size (reduce) ===
        mixer.out_proj = self.sharded_to_all_linear(mixer.out_proj)

        # === conv1d: depthwise conv on conv_dim channels ===
        # conv_dim layout: [ssm_hidden:IS | B:NG*SS | C:NG*SS]
        conv_ssm_idx_local = mx.arange(rank * is_per_rank, (rank + 1) * is_per_rank)
        conv_b_idx = mx.arange(
            intermediate_size + rank * bc_per_rank,
            intermediate_size + (rank + 1) * bc_per_rank,
        )
        conv_c_idx = mx.arange(
            intermediate_size + n_groups * ssm_state_size + rank * bc_per_rank,
            intermediate_size + n_groups * ssm_state_size + (rank + 1) * bc_per_rank,
        )
        conv_indices = mx.concatenate([conv_ssm_idx_local, conv_b_idx, conv_c_idx])
        mixer.conv1d.weight = mixer.conv1d.weight[conv_indices]
        new_conv_dim = is_per_rank + 2 * bc_per_rank
        mixer.conv1d.groups = new_conv_dim
        if mixer.conv1d.bias is not None:
            mixer.conv1d.bias = mixer.conv1d.bias[conv_indices]

        # === Per-head parameters ===
        h_start = rank * heads_per_rank
        h_end = h_start + heads_per_rank
        mixer.dt_bias = mixer.dt_bias[h_start:h_end]
        mixer.A_log = mixer.A_log[h_start:h_end]
        mixer.D = mixer.D[h_start:h_end]

        # === Norm: weight is intermediate_size ===
        mixer.norm.weight = mixer.norm.weight[
            rank * is_per_rank : (rank + 1) * is_per_rank
        ]

        # === Update dimensions ===
        mixer.num_heads = heads_per_rank
        mixer.n_groups = groups_per_rank
        mixer.intermediate_size = is_per_rank
        mixer.conv_dim = new_conv_dim
        mixer.heads_per_group = heads_per_rank // groups_per_rank
