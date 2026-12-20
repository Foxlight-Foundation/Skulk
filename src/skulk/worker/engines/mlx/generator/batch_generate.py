import contextlib
import time
from dataclasses import dataclass, field
from typing import Callable, cast

import mlx.core as mx
from mlx_lm.generate import (
    BatchGenerator as MlxBatchGenerator,
)
from mlx_lm.generate import (
    generation_stream,
)
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.tokenizer_utils import StreamingDetokenizer, TokenizerWrapper

from skulk.api.types import (
    CompletionTokensDetails,
    FinishReason,
    GenerationStats,
    PromptTokensDetails,
    TopLogprobItem,
    Usage,
)
from skulk.shared.tracing import now_us, record_shared_span, trace
from skulk.shared.types.memory import Memory
from skulk.shared.types.mlx import KVCacheType, Model
from skulk.shared.types.tasks import TaskId
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.worker.runner_response import GenerationResponse
from skulk.worker.engines.mlx.batch_quantized_cache import BatchableQuantizedKVCache
from skulk.worker.engines.mlx.cache import (
    CacheSnapshot,
    KVPrefixCache,
    bound_ssm_snapshots,
    cache_length,
    encode_prompt,
    has_non_kv_caches,
    make_kv_cache,
    snapshot_ssm_states,
)
from skulk.worker.engines.mlx.constants import (
    CONFIGURED_MAX_TOKENS,
    DEFAULT_TOP_LOGPROBS,
    MAX_TOKENS,
)
from skulk.worker.engines.mlx.generator.context_admission import admit_max_tokens
from skulk.worker.engines.mlx.generator.generate import (
    ban_token_ids,
    eos_ids_from_tokenizer,
    extract_top_logprobs,
    patch_embed_tokens,
    prefill,
    resolve_mlx_temperature,
    set_native_vision_inputs,
    should_update_prefix_cache,
    slice_native_pixel_values_for_uncached_suffix,
)
from skulk.worker.engines.mlx.generator.reasoning_count import ReasoningTokenCount
from skulk.worker.engines.mlx.utils_mlx import (
    detect_thinking_prompt_suffix,
    fix_unmatched_think_end_tokens,
)
from skulk.worker.engines.mlx.vision import (
    MediaRegion,
    VisionPreprocessingError,
    VisionProcessor,
    VisionResult,
    prepare_vision,
)
from skulk.worker.runner.bootstrap import logger


def resolve_request_vision(
    *,
    vision_processor: VisionProcessor | None,
    task_params: TextGenerationTaskParams,
    tokenizer: TokenizerWrapper,
    model: Model,
    task_id: TaskId,
) -> VisionResult | None:
    """Turn a request's images into prompt input, or refuse to answer it.

    Returns ``None`` only for a request that carried no images, which is the
    ordinary text path. A request that did carry images either comes back with
    them encoded or raises ``VisionPreprocessingError``.

    Everything here used to be a warning and a fallthrough to text-only. That
    was the most misleading result the engine could produce: the chat template
    had already expanded the image placeholders, so the model received vision
    markers with no embeddings behind them, and it answered anyway by inventing
    the picture. A single missing wheel degraded every vision model on the node
    that way while the API kept reporting success.
    """

    requested_image_count = len(task_params.images or ())

    if vision_processor is None:
        if requested_image_count:
            # Images for a model whose card declares no [vision] section, so no
            # processor was ever built. Dropping them is the same fiction
            # reached by a different route.
            raise VisionPreprocessingError(
                f"model {task_params.model} received {requested_image_count} "
                "image(s) but has no vision configuration, so the images "
                "cannot be given to it"
            )
        return None

    try:
        return prepare_vision(
            images=task_params.images,
            chat_template_messages=task_params.chat_template_messages,
            vision_processor=vision_processor,
            tokenizer=tokenizer,
            model=model,
            task_id=task_id,
            enable_thinking=task_params.enable_thinking,
            reasoning_effort=task_params.reasoning_effort,
            tools=task_params.tools,
        )
    except VisionPreprocessingError:
        raise
    except Exception as error:
        raise VisionPreprocessingError(
            f"failed to process {requested_image_count} image(s) for model "
            f"{task_params.model}: {error}"
        ) from error


def _stop_sequences(task_params: TextGenerationTaskParams) -> list[str]:
    if task_params.stop is None:
        return []
    if isinstance(task_params.stop, str):
        return [task_params.stop]
    return task_params.stop


# mlx-lm's BatchGenerator exposes no public cumulative counters, so these two
# readers are the only places Skulk touches its private bookkeeping. mlx-lm
# 0.32.2 moved the loose ``_prompt_time_counter`` / ``_steps_counter`` fields
# into one never-decreasing ``_counters`` record; the next rename must fail
# test_upstream_batch_counters, not every generation on the fleet.
def upstream_prompt_seconds(generator: MlxBatchGenerator) -> float:
    """Seconds the upstream generator has spent in prompt processing, cumulatively.

    Args:
        generator: The mlx-lm ``BatchGenerator`` driving generation.

    Returns:
        The never-decreasing prompt-processing time upstream has counted.
    """
    return generator._counters.prompt_time


def upstream_decode_steps(generator: MlxBatchGenerator) -> int:
    """Decode steps the upstream generator has taken, cumulatively.

    Args:
        generator: The mlx-lm ``BatchGenerator`` driving generation.

    Returns:
        The never-decreasing count of decoding steps upstream has taken.
    """
    return generator._counters.generation_steps


@dataclass
class _PromptPrefill:
    task_id: TaskId
    rank: int
    progress: Callable[[int, int], None] | None
    parent: mx.array | None
    started_us: int = field(default_factory=now_us)
    has_non_kv: bool = False
    ssm_snapshots: list[CacheSnapshot] = field(default_factory=list)
    last_snapshot_pos: int = -1


@dataclass
class _EngineTask:
    uid: int
    task_params: TextGenerationTaskParams
    all_prompt_tokens: mx.array
    prefix_hit_length: int
    matched_index: int | None
    prefill: _PromptPrefill | None
    detokenizer: StreamingDetokenizer
    on_generation_token: Callable[[], None] | None = None
    stop_sequences: list[str] = field(init=False)
    max_stop_len: int = field(init=False)
    potential_stop_sequence_text: str = ""
    completion_tokens: int = 0
    generation_start_time: float = 0.0
    generation_time_at_start: float = 0.0
    reasoning: ReasoningTokenCount = field(
        default_factory=lambda: ReasoningTokenCount(
            think_start_id=None, think_end_id=None
        )
    )
    prefill_tps: float = 0.0
    media_regions: list[MediaRegion] = field(default_factory=list)
    generated_tokens: list[int] = field(default_factory=list)
    has_non_kv: bool = False
    ssm_snapshots: list[CacheSnapshot] = field(default_factory=list)
    saved_prefix_index: int | None = None
    saved_prefix_prompt: mx.array | None = None
    save_prefix_cache: bool = True

    def __post_init__(self) -> None:
        self.stop_sequences = _stop_sequences(self.task_params)
        self.max_stop_len = max(map(len, self.stop_sequences), default=0)


@dataclass(eq=False)
class SkulkBatchGenerator:
    model: Model
    tokenizer: TokenizerWrapper
    group: mx.distributed.Group | None
    kv_prefix_cache: KVPrefixCache | None
    vision_processor: VisionProcessor | None = None
    # Static per-instance context ceiling for request admission (#145); None
    # preserves the historical unbounded behavior.
    context_token_limit: int | None = None

    _mlx_gen: MlxBatchGenerator = field(init=False)
    _active_tasks: dict[int, _EngineTask] = field(default_factory=dict, init=False)
    # Cumulative wall time spent inside _mlx_gen.next(). Generation time is
    # derived as (this - upstream's cumulative prompt time), mirroring how
    # mlx-lm's own stats() context manager computes it — the split
    # BatchGenerator no longer keeps a continuously-updated
    # _stats.generation_time field.
    _next_time_total: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._mlx_gen = MlxBatchGenerator(
            model=self.model,
            # 0.31.3 stop_tokens are sequences of token sequences (multi-token
            # stop support); each EOS id is a single-token stop sequence.
            stop_tokens=[
                [token_id] for token_id in eos_ids_from_tokenizer(self.tokenizer)
            ],
            prefill_step_size=4096,
        )
        self._mlx_gen._needs_topk = False  # pyright: ignore[reportAttributeAccessIssue]

    def _generation_time(self) -> float:
        """Total generation seconds so far (next() wall time minus prompt time)."""
        return self._next_time_total - upstream_prompt_seconds(self._mlx_gen)

    @property
    def has_work(self) -> bool:
        # The 0.31.3 BatchGenerator queues work across three containers:
        # not-yet-started sequences, the prefill batch, and the decode batch.
        mlx_gen_busy = (
            len(self._mlx_gen._unprocessed_sequences) > 0
            or len(self._mlx_gen._prompt_batch) > 0
            or len(self._mlx_gen._generation_batch) > 0
        )
        return bool(self._active_tasks) or mlx_gen_busy

    def submit(
        self,
        task_id: TaskId,
        task_params: TextGenerationTaskParams,
        prompt: str,
        on_prefill_progress: Callable[[int, int], None] | None = None,
        distributed_prompt_progress_callback: Callable[[], None] | None = None,
        on_generation_token: Callable[[], None] | None = None,
        trace_rank: int = 0,
    ) -> int:
        all_prompt_tokens = encode_prompt(self.tokenizer, prompt)
        all_prompt_tokens = fix_unmatched_think_end_tokens(
            all_prompt_tokens, self.tokenizer
        )

        media_regions: list[MediaRegion] = []

        with trace("native_vision_preprocess", trace_rank, "vision", task_id=task_id):
            vision = resolve_request_vision(
                vision_processor=self.vision_processor,
                task_params=task_params,
                tokenizer=self.tokenizer,
                model=self.model,
                task_id=task_id,
            )

        if vision is not None:
            all_prompt_tokens = vision.prompt_tokens
            media_regions = vision.media_regions

        # Context admission: after vision finalizes the token count, before
        # the prefix cache or prefill collectives. Deterministic across ranks
        # (same tokens, same static limit) so every rank rejects in lockstep
        # rather than deadlocking the ring (#145).
        max_tokens = admit_max_tokens(
            prompt_tokens=len(all_prompt_tokens),
            requested_max_output_tokens=task_params.max_output_tokens,
            default_max_output_tokens=CONFIGURED_MAX_TOKENS,
            context_token_limit=self.context_token_limit,
            fallback_max_output_tokens=MAX_TOKENS,
        )

        is_bench = task_params.bench
        has_vision = vision is not None
        is_native_vision = vision is not None and vision.pixel_values is not None

        prefix_hit_length = 0
        matched_index: int | None = None
        prompt_tokens = all_prompt_tokens

        use_prefix_cache = (
            self.kv_prefix_cache is not None and not is_bench and not has_vision
        )
        if self.kv_prefix_cache is not None and has_vision and not is_bench:
            # VLM caches contain image-conditioned language state whose restore
            # position cannot be reconstructed from text-token offsets. The
            # distributed embedding path is affected as well as native pixels.
            # Reuse across independent requests progressively leaks chat-template
            # tokens and drops image detail from responses.
            logger.info(
                "Disabling KV prefix cache for batched vision request isolation"
            )

        if use_prefix_cache:
            assert self.kv_prefix_cache is not None
            cache, remaining_tokens, matched_index = self.kv_prefix_cache.get_kv_cache(
                self.model, all_prompt_tokens, media_regions=media_regions
            )
            prefix_hit_length = len(all_prompt_tokens) - len(remaining_tokens)
            if prefix_hit_length > 0:
                logger.info(
                    f"KV cache hit: {prefix_hit_length}/{len(all_prompt_tokens)} tokens "
                    f"cached ({100 * prefix_hit_length / len(all_prompt_tokens):.1f}%)"
                )
                prompt_tokens = remaining_tokens
            else:
                logger.info(
                    f"KV cache miss: 0/{len(all_prompt_tokens)} tokens cached "
                    f"(media_regions={len(media_regions)})"
                )
        else:
            cache = make_kv_cache(self.model)

        seed = task_params.seed if task_params.seed is not None else 42
        mx.random.seed(seed)

        sampler = make_sampler(
            temp=resolve_mlx_temperature(
                task_params,
                has_vision=vision is not None,
            ),
            top_p=task_params.top_p if task_params.top_p is not None else 1.0,
            min_p=task_params.min_p if task_params.min_p is not None else 0.05,
            top_k=task_params.top_k if task_params.top_k is not None else 0,
        )

        def register(
            uid: int, prefill_tps: float, pending: _PromptPrefill | None = None
        ) -> int:
            self._active_tasks[uid] = _EngineTask(
                uid=uid,
                task_params=task_params,
                all_prompt_tokens=all_prompt_tokens,
                prefix_hit_length=prefix_hit_length,
                matched_index=matched_index,
                prefill=pending,
                detokenizer=self.tokenizer.detokenizer,
                reasoning=ReasoningTokenCount.for_tokenizer(
                    self.tokenizer,
                    starts_in_thinking=detect_thinking_prompt_suffix(
                        prompt, self.tokenizer
                    ),
                ),
                on_generation_token=on_generation_token,
                generation_start_time=time.perf_counter(),
                prefill_tps=prefill_tps,
                generation_time_at_start=self._generation_time(),
                media_regions=media_regions,
            )

            return uid

        logits_processors: list[Callable[[mx.array, mx.array], mx.array]] = (
            make_logits_processors(
                repetition_penalty=task_params.repetition_penalty,
                # None must not override mlx-lm's default (see generate.py:
                # a None context crashes the penalty processor).
                repetition_context_size=(
                    task_params.repetition_context_size
                    if task_params.repetition_context_size is not None
                    else 20
                ),
            )
        )

        # Single-rank text requests (including VLM-card text-only requests,
        # hybrid ArraysCache+KVCache models, BatchableQuantizedKVCache,
        # non-zero temperature, and repetition_penalty) prefill inside MLX's
        # PromptProcessingBatch so concurrent prompts batch together and
        # interleave with active decode streams instead of stalling them.
        # Multi-node rings, image-bearing requests, bench mode, and
        # unsupported cache types keep the synchronous prefill path below.
        if (
            self.group is None
            and not has_vision
            and not is_bench
            and len(prompt_tokens) >= 1
            and cache
            and all(
                type(layer) in (KVCache, BatchableQuantizedKVCache, ArraysCache)
                for layer in cache
            )
            and any(
                type(layer) in (KVCache, BatchableQuantizedKVCache) for layer in cache
            )
        ):
            tokens = cast(list[int], prompt_tokens.tolist())
            prefix_history = (
                cast(list[int], all_prompt_tokens[:prefix_hit_length].tolist())
                if prefix_hit_length > 0
                else []
            )
            if len(tokens) == 1:
                segments = [tokens]
                pending: _PromptPrefill | None = None
            else:
                # MLX emits a decode step between segments. Keep the larger
                # default step when no other stream is waiting for a token.
                width = 512 if self._active_tasks else 4096
                segments = [
                    tokens[i : min(i + width, len(tokens) - 1)]
                    for i in range(0, len(tokens) - 1, width)
                ]
                segments.append(tokens[-1:])
                pending = _PromptPrefill(
                    task_id=task_id,
                    rank=trace_rank,
                    progress=on_prefill_progress,
                    parent=(
                        self.kv_prefix_cache.prompts[matched_index]
                        if self.kv_prefix_cache is not None
                        and matched_index is not None
                        else None
                    ),
                    has_non_kv=has_non_kv_caches(cache),
                )
                if on_prefill_progress is not None:
                    on_prefill_progress(0, len(tokens) - 1)
            (uid,) = self._mlx_gen.insert_segments(
                segments=[segments],
                max_tokens=[max_tokens],
                caches=[list(cache)],
                all_tokens=[prefix_history],
                samplers=[sampler],
                logits_processors=[logits_processors],
            )
            return register(uid, 0.0, pending)

        native_pixel_values: mx.array | list[mx.array] | None = None
        if is_native_vision:
            assert vision is not None
            assert vision.pixel_values is not None
            native_pixel_values = slice_native_pixel_values_for_uncached_suffix(
                vision.pixel_values,
                media_regions,
                prefix_hit_length,
            )

        if native_pixel_values is not None:
            assert vision is not None
            set_native_vision_inputs(
                self.model,
                native_pixel_values,
                vision.image_grid_thw,
            )
            vision_ctx = contextlib.nullcontext()
        elif vision is not None and not is_native_vision:
            vision_ctx = patch_embed_tokens(
                self.model, vision.embeddings, prefix_hit_length, len(prompt_tokens) - 1
            )
        else:
            vision_ctx = contextlib.nullcontext()
        try:
            with (
                vision_ctx,
                trace(
                    "prefill",
                    trace_rank,
                    "prefill",
                    task_id=task_id,
                ),
            ):
                _prefill_tps, _prefill_tokens, cache_snapshots = prefill(
                    self.model,
                    self.tokenizer,
                    sampler,
                    prompt_tokens[:-1],
                    cache,
                    self.group,
                    on_prefill_progress,
                    distributed_prompt_progress_callback,
                )
        finally:
            if (
                hasattr(self.model, "set_vision_inputs")
                or hasattr(self.model, "set_pixel_values")
                or hasattr(self.model, "_pixel_values")
            ):
                set_native_vision_inputs(self.model, None)

        # We need to clamp rotating kv caches to max size so that mlx lm's _merge_caches behaves
        for c in cache:
            if (
                isinstance(c, RotatingKVCache)
                and c.keys is not None
                and c.values is not None
                and c.keys.shape[2] > c.max_size
            ):
                trim_size = c.keys.shape[2] - c.max_size
                c.keys = c._trim(trim_size, c.keys)
                c.values = c._trim(trim_size, c.values)
                c._idx = c.max_size

        saved_after_prefill: tuple[int | None, mx.array | None] = (None, None)
        if use_prefix_cache:
            saved_after_prefill = self._save_prefix_cache(
                all_prompt_tokens,
                list(cache),
                cache_snapshots,
                prefix_hit_length,
                matched_index,
                task_params,
                media_regions,
            )

        last_tokens = prompt_tokens[-2:]

        if is_bench:
            # Only sample length eos tokens
            eos_ids = eos_ids_from_tokenizer(self.tokenizer)
            logits_processors = [ban_token_ids(eos_ids)] + logits_processors

        # max_tokens was resolved by context admission above, before prefill.
        (uid,) = self._mlx_gen.insert(
            prompts=[last_tokens.tolist()],
            max_tokens=[max_tokens],
            caches=[list(cache)],
            samplers=[sampler],
            logits_processors=[logits_processors],
        )

        uid = register(uid, _prefill_tps)
        task_state = self._active_tasks[uid]
        task_state.save_prefix_cache = use_prefix_cache
        task_state.has_non_kv = has_non_kv_caches(cache)
        if cache_snapshots:
            task_state.ssm_snapshots = list(cache_snapshots)
        task_state.saved_prefix_index, task_state.saved_prefix_prompt = (
            saved_after_prefill
        )
        return uid

    def _record_prefill(self, uid: int, processed: int, total: int) -> None:
        state = self._active_tasks.get(uid)
        if state is None or state.prefill is None:
            return
        pending = state.prefill
        if pending.progress is not None:
            pending.progress(processed, total - 1)
        if processed != total - 1:
            if (
                pending.has_non_kv
                and self.kv_prefix_cache is not None
                and processed > 0
                and processed - pending.last_snapshot_pos >= 512
            ):
                try:
                    extracted = self._mlx_gen.extract_cache([uid])
                    if uid in extracted:
                        mid_cache = cast(KVCacheType, extracted[uid][0])
                        if (
                            cache_length(mid_cache)
                            == state.prefix_hit_length + processed
                        ):
                            pending.ssm_snapshots.append(snapshot_ssm_states(mid_cache))
                            bounded = bound_ssm_snapshots(pending.ssm_snapshots)
                            pending.ssm_snapshots = (
                                bounded if bounded is not None else []
                            )
                            pending.last_snapshot_pos = processed
                except Exception:
                    logger.debug(
                        "Skipping intermediate segmented SSM snapshot", exc_info=True
                    )
            return

        # The last token starts generation on the next step. Snapshot only
        # the actual prompt, before any sampled token can enter the cache.
        state.prefill = None
        record_shared_span(
            [pending.task_id],
            name="prefill",
            start_us=pending.started_us,
            duration_us=max(0, now_us() - pending.started_us),
            rank=pending.rank,
            category="prefill",
            attrs={"prompt_tokens": processed, "segmented": True},
        )
        elapsed = time.perf_counter() - state.generation_start_time
        state.prefill_tps = processed / elapsed if elapsed > 0 else 0.0
        if self.kv_prefix_cache is None:
            return
        index = state.matched_index
        prompts = self.kv_prefix_cache.prompts
        # Another stream may have replaced or evicted this entry in between.
        if index is not None and (
            index >= len(prompts) or prompts[index] is not pending.parent
        ):
            index = None
        try:
            cache = cast(KVCacheType, self._mlx_gen.extract_cache([uid])[uid][0])
            if cache_length(cache) != state.prefix_hit_length + processed:
                logger.warning("Skipping prefix snapshot with unexpected length")
                state.save_prefix_cache = False
                return
        except Exception:
            # A prefix snapshot is optional, just as on the synchronous path.
            logger.exception("Could not extract the batched prompt cache")
            state.save_prefix_cache = False
            return
        cache_snapshots: list[CacheSnapshot] | None = None
        if pending.has_non_kv:
            pending.ssm_snapshots.append(snapshot_ssm_states(cache))
            cache_snapshots = bound_ssm_snapshots(pending.ssm_snapshots)
        state.has_non_kv = pending.has_non_kv
        if cache_snapshots:
            state.ssm_snapshots = list(cache_snapshots)
        state.saved_prefix_index, state.saved_prefix_prompt = self._save_prefix_cache(
            state.all_prompt_tokens,
            cache,
            cache_snapshots,
            state.prefix_hit_length,
            index,
            state.task_params,
        )

    def step(self) -> list[tuple[int, GenerationResponse]]:
        if not self.has_work:
            return []

        self._mlx_gen._needs_topk = any(  # pyright: ignore[reportAttributeAccessIssue]
            t.task_params.logprobs for t in self._active_tasks.values()
        )
        _step_tic = time.perf_counter()
        prompts, responses = self._mlx_gen.next()
        _next_elapsed = time.perf_counter() - _step_tic
        self._next_time_total += _next_elapsed
        for progress in prompts:
            self._record_prefill(progress.uid, *progress.progress)

        results: list[tuple[int, GenerationResponse]] = []

        for response in responses:
            if response.uid not in self._active_tasks:
                logger.warning(
                    f"response uid {response.uid} was not found - should be active"
                )
                continue

            state = self._active_tasks[response.uid]
            if state.on_generation_token is not None:
                state.on_generation_token()
            if response.finish_reason != "stop":
                state.detokenizer.add_token(response.token)
            if response.finish_reason is not None:
                state.detokenizer.finalize()
            text = state.detokenizer.last_segment
            kv_prefix_cache = getattr(self, "kv_prefix_cache", None)
            state.completion_tokens += 1
            if state.save_prefix_cache and kv_prefix_cache is not None:
                state.generated_tokens.append(int(response.token))

            state.reasoning.add(int(response.token))

            finish_reason: FinishReason | None = cast(
                FinishReason | None, response.finish_reason
            )
            task_params = state.task_params
            if state.stop_sequences:
                state.potential_stop_sequence_text += text
                for stop_seq in state.stop_sequences:
                    if stop_seq in state.potential_stop_sequence_text:
                        stop_index = state.potential_stop_sequence_text.find(stop_seq)
                        text_before_stop = state.potential_stop_sequence_text[
                            :stop_index
                        ]
                        chunk_start = len(state.potential_stop_sequence_text) - len(
                            text
                        )
                        text = text_before_stop[chunk_start:]
                        finish_reason = "stop"
                        break

            is_done = finish_reason is not None

            logprob: float | None = None
            top_logprobs: list[TopLogprobItem] | None = None
            if task_params.logprobs:
                with mx.stream(generation_stream):
                    logprob, top_logprobs = extract_top_logprobs(
                        logprobs=response.logprobs,
                        tokenizer=self.tokenizer,
                        top_logprobs=task_params.top_logprobs or DEFAULT_TOP_LOGPROBS,
                        selected_token=response.token,
                        precomputed_indices=getattr(response, "_topk_indices", None),
                        precomputed_values=getattr(response, "_topk_values", None),
                        precomputed_selected=getattr(
                            response, "_selected_logprob", None
                        ),
                    )

            stats: GenerationStats | None = None
            usage: Usage | None = None
            if is_done:
                gen_time_delta = (
                    self._generation_time() - state.generation_time_at_start
                )
                generation_tps = (
                    state.completion_tokens / gen_time_delta
                    if gen_time_delta > 0
                    else 0.0
                )

                stats = GenerationStats(
                    prompt_tps=state.prefill_tps,
                    generation_tps=generation_tps,
                    prompt_tokens=len(state.all_prompt_tokens),
                    generation_tokens=state.completion_tokens,
                    peak_memory_usage=Memory.from_gb(mx.get_peak_memory() / 1e9),
                )
                total_prompt_tokens = len(state.all_prompt_tokens)
                usage = Usage(
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=state.completion_tokens,
                    total_tokens=total_prompt_tokens + state.completion_tokens,
                    prompt_tokens_details=PromptTokensDetails(
                        cached_tokens=state.prefix_hit_length
                    ),
                    completion_tokens_details=CompletionTokensDetails(
                        reasoning_tokens=state.reasoning.tokens
                    ),
                )

            results.append(
                (
                    response.uid,
                    GenerationResponse(
                        text=text,
                        token=response.token,
                        logprob=logprob,
                        top_logprobs=top_logprobs,
                        finish_reason=finish_reason,
                        stats=stats,
                        usage=usage,
                    ),
                )
            )

            if is_done:
                finished_cache: KVCacheType | None = None
                if response.finish_reason is None:
                    # A user-supplied stop sequence ended this task before MLX
                    # hit EOS or max_tokens; remove the UID from BatchGenerator
                    # so its Metal KV cache and decode slot are released now.
                    want_cache = state.save_prefix_cache and kv_prefix_cache is not None
                    if want_cache:
                        removed = self._mlx_gen.remove(
                            [response.uid], return_prompt_caches=True
                        )
                        if isinstance(removed, dict) and response.uid in removed:
                            finished_cache = cast(KVCacheType, removed[response.uid][0])
                    else:
                        self._mlx_gen.remove([response.uid])
                elif state.save_prefix_cache and kv_prefix_cache is not None:
                    raw_cache = getattr(response, "prompt_cache", None)
                    if raw_cache is not None:
                        finished_cache = cast(KVCacheType, raw_cache)
                if (
                    finished_cache is not None
                    and state.save_prefix_cache
                    and kv_prefix_cache is not None
                    and state.generated_tokens
                ):
                    self._save_completed_prefix_cache(state, finished_cache)
                del self._active_tasks[response.uid]
            elif (
                state.max_stop_len > 0
                and len(state.potential_stop_sequence_text) > state.max_stop_len
            ):
                state.potential_stop_sequence_text = state.potential_stop_sequence_text[
                    -state.max_stop_len :
                ]

        _step_elapsed = time.perf_counter() - _step_tic
        _overhead = _step_elapsed - _next_elapsed
        if upstream_decode_steps(self._mlx_gen) % 64 == 0 and responses:
            logger.debug(
                f"step overhead: {_overhead * 1000:.2f}ms (next={_next_elapsed * 1000:.2f}ms total={_step_elapsed * 1000:.2f}ms)"
            )

        return results

    def cancel(self, uids: list[int]) -> None:
        self._mlx_gen.remove(uids)
        for uid in uids:
            self._active_tasks.pop(uid, None)

    def close(self) -> None:
        self._mlx_gen.close()

    def _save_completed_prefix_cache(
        self,
        state: _EngineTask,
        finished_cache: KVCacheType,
    ) -> None:
        """Persist prompt + generated assistant tokens so multi-turn follow-ups hit KV cache."""
        if self.kv_prefix_cache is None or not state.generated_tokens:
            return
        try:
            for c in finished_cache:
                if (
                    isinstance(c, RotatingKVCache)
                    and c.keys is not None
                    and c.values is not None
                    and c.keys.shape[2] > c.max_size
                ):
                    trim_size = c.keys.shape[2] - c.max_size
                    c.keys = c._trim(trim_size, c.keys)
                    c.values = c._trim(trim_size, c.values)
                    c._idx = c.max_size

            gen_tokens = mx.array(
                state.generated_tokens, dtype=state.all_prompt_tokens.dtype
            )
            full_tokens = mx.concatenate([state.all_prompt_tokens, gen_tokens])
            cached_len = cache_length(finished_cache)
            prompt_len = len(state.all_prompt_tokens)
            if cached_len <= prompt_len or cached_len > len(full_tokens):
                return
            tokens_to_save = (
                full_tokens
                if cached_len == len(full_tokens)
                else full_tokens[:cached_len]
            )
            snapshots: list[CacheSnapshot] | None = None
            if state.has_non_kv:
                merged_snaps = list(state.ssm_snapshots)
                merged_snaps.append(snapshot_ssm_states(finished_cache))
                snapshots = bound_ssm_snapshots(merged_snaps)

            index = state.saved_prefix_index
            prompts = self.kv_prefix_cache.prompts
            if (
                index is not None
                and index < len(prompts)
                and prompts[index] is state.saved_prefix_prompt
            ):
                self.kv_prefix_cache.update_kv_cache(
                    index,
                    tokens_to_save,
                    finished_cache,
                    snapshots,
                    restore_pos=prompt_len,
                    media_regions=state.media_regions or None,
                )
            else:
                self._save_prefix_cache(
                    tokens_to_save,
                    finished_cache,
                    snapshots,
                    prompt_len,
                    None,
                    state.task_params,
                    state.media_regions or None,
                )
        except Exception:
            logger.debug(
                "Failed to save completed assistant prefix cache", exc_info=True
            )

    def _save_prefix_cache(
        self,
        all_prompt_tokens: mx.array,
        cache: KVCacheType,
        cache_snapshots: list[CacheSnapshot] | None,
        prefix_hit_length: int,
        matched_index: int | None,
        task_params: TextGenerationTaskParams,
        media_regions: list[MediaRegion] | None = None,
    ) -> tuple[int | None, mx.array | None]:
        if self.kv_prefix_cache is None:
            return None, None

        try:
            hit_ratio = (
                prefix_hit_length / len(all_prompt_tokens)
                if len(all_prompt_tokens) > 0
                else 0.0
            )
            if matched_index is not None and should_update_prefix_cache(
                prefix_hit_length, hit_ratio, task_params, self.tokenizer
            ):
                self.kv_prefix_cache.update_kv_cache(
                    matched_index,
                    all_prompt_tokens,
                    cache,
                    cache_snapshots,
                    restore_pos=prefix_hit_length,
                    media_regions=media_regions,
                )
                return matched_index, self.kv_prefix_cache.prompts[matched_index]
            self.kv_prefix_cache.add_kv_cache(
                all_prompt_tokens,
                cache,
                cache_snapshots,
                media_regions=media_regions,
                matched_index=matched_index,
                restore_pos=prefix_hit_length,
            )
            if self.kv_prefix_cache.prompts:
                new_idx = len(self.kv_prefix_cache.prompts) - 1
                return new_idx, self.kv_prefix_cache.prompts[new_idx]
        except Exception:
            logger.warning("Failed to save prefix cache", exc_info=True)
        return None, None
