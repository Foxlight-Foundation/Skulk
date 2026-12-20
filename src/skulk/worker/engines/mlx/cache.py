from __future__ import annotations

import importlib
import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol, cast

import mlx.core as mx
import numpy as np
import psutil
from mlx_lm.models.cache import (
    ArraysCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
)
from mlx_lm.tokenizer_utils import TokenizerWrapper

from skulk.shared.types.memory import Memory
from skulk.shared.types.mlx import KVCacheType, Model
from skulk.worker.engines.mlx.batch_quantized_cache import BatchableQuantizedKVCache
from skulk.worker.engines.mlx.constants import (
    CACHE_GROUP_SIZE,
    DEFAULT_KV_CACHE_BACKEND,
    DEFAULT_TURBOQUANT_K_BITS,
    DEFAULT_TURBOQUANT_V_BITS,
    KV_CACHE_BACKEND,
    KV_CACHE_BITS,
    OPTIQ_BITS,
    OPTIQ_FP16_LAYERS,
    TURBOQUANT_FP16_LAYERS,
    TURBOQUANT_K_BITS,
    TURBOQUANT_V_BITS,
    VALID_KV_CACHE_BACKENDS,
    KVCacheBackend,
)
from skulk.worker.engines.mlx.turboquant import (
    make_turboquant_adaptive_cache,
    make_turboquant_cache_from_template,
)
from skulk.worker.engines.mlx.turboquant.cache import ensure_standard_attention
from skulk.worker.runner.bootstrap import logger

if TYPE_CHECKING:
    from mlx_vlm.models.cache import ArraysCache as VlmArraysCache
    from mlx_vlm.models.cache import RotatingKVCache as VlmRotatingKVCache

    from skulk.worker.engines.mlx.vision import MediaRegion


def _arrays_cache_types() -> tuple[type[object], ...]:
    """Return active ``ArraysCache`` classes without eagerly importing ``mlx_vlm``."""
    vlm_cache = sys.modules.get("mlx_vlm.models.cache")
    if vlm_cache is not None:
        vlm_cls: object = getattr(vlm_cache, "ArraysCache", None)
        if isinstance(vlm_cls, type):
            return (ArraysCache, vlm_cls)
    return (ArraysCache,)


def _rotating_cache_types() -> tuple[type[object], ...]:
    """Return active ``RotatingKVCache`` classes without eagerly importing ``mlx_vlm``."""
    vlm_cache = sys.modules.get("mlx_vlm.models.cache")
    if vlm_cache is not None:
        vlm_cls: object = getattr(vlm_cache, "RotatingKVCache", None)
        if isinstance(vlm_cls, type):
            return (RotatingKVCache, vlm_cls)
    return (RotatingKVCache,)


def __getattr__(name: str) -> object:
    """Resolve optional ``mlx_vlm`` cache aliases lazily on attribute access."""
    if name not in ("VlmArraysCache", "VlmRotatingKVCache"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        if name == "VlmArraysCache":
            from mlx_vlm.models.cache import ArraysCache as _VlmArraysCache

            return _VlmArraysCache
        from mlx_vlm.models.cache import RotatingKVCache as _VlmRotatingKVCache

        return _VlmRotatingKVCache
    except ModuleNotFoundError as error:
        if error.name is None or not error.name.startswith("mlx_vlm"):
            raise
        return ArraysCache if name == "VlmArraysCache" else RotatingKVCache


# Fraction of device memory above which LRU eviction kicks in.
# Smaller machines need more aggressive eviction.
def _default_memory_threshold() -> float:
    total_gb = Memory.from_bytes(psutil.virtual_memory().total).in_gb
    if total_gb >= 128:
        return 0.85
    if total_gb >= 64:
        return 0.80
    if total_gb >= 32:
        return 0.75
    return 0.70


_MEMORY_THRESHOLD = float(
    os.environ.get("SKULK_MEMORY_THRESHOLD", _default_memory_threshold())
)
_MAX_PREFIX_CACHE_ENTRIES = max(
    1, int(os.environ.get("SKULK_PREFIX_CACHE_MAX_ENTRIES", "32"))
)


class CacheSnapshot:
    """Snapshot of states at a known token position."""

    def __init__(
        self,
        states: list[
            RotatingKVCache | VlmRotatingKVCache | ArraysCache | VlmArraysCache | None
        ],
        token_count: int,
    ):
        self.states = states
        self.token_count = token_count


class _QuantizedStateCache(Protocol):
    """Typed view of ``QuantizedKVCache.state`` for strict type checking."""

    state: tuple[
        tuple[mx.array, mx.array, mx.array] | None,
        tuple[mx.array, mx.array, mx.array] | None,
        int,
        int,
        int,
    ]


class _OptiqKVCacheFactory(Protocol):
    """Typed constructor surface for mlx-optiq KV cache entries."""

    def __call__(self, *, head_dim: int, bits: int, seed: int) -> object: ...


class _ResettableRotatingCache(Protocol):
    """Attributes a rotating KV cache needs zeroed for an empty reset.

    Written directly rather than through the ``state`` setter: mlx-lm 0.32's
    setter recomputes ``offset`` from ``keys.shape``, so assigning the empty
    ``(None, None)`` state raises. ``keep``/``max_size`` are configuration,
    not state, and survive the reset.
    """

    keys: object
    values: object
    offset: int
    _idx: int


class _MutableCacheState(Protocol):
    """Typed view shared by MLX-LM and MLX-VLM cache implementations.

    Deliberately built on ``cache`` (the slot list) rather than ``state``:
    mlx-lm 0.32 changed ``ArraysCache.state`` to a serialization tuple
    ``(cache, left_padding, lengths)`` while mlx-vlm 0.6.17 still returns
    the bare slot list, so ``state`` is no longer a portable clone surface
    - and cloning through the tuple setter silently ALIASED the live slot
    list into the snapshot (the clone's ``cache`` was the same object).
    """

    cache: list[object | None]
    left_padding: object
    lengths: object


def _clone_arrays_cache(
    source: ArraysCache | VlmArraysCache,
) -> ArraysCache | VlmArraysCache:
    """Reference-clone an ArraysCache without copying its arrays.

    SSM layers (GDN / Mamba-style) *replace* their cache slots wholesale on
    every forward (``cache[0] = new_state``) and never mutate the stored
    arrays in place, so the clone and the live cache can safely share array
    references. Cloning only the wrapper keeps the snapshot immune to those
    slot replacements while avoiding the recurrent-state buffer copy (and
    the GPU sync it forces) that ``deepcopy`` would pay — which matters in
    the MTP verify loop, where a snapshot is taken every round.
    """
    source_view = cast(_MutableCacheState, cast(object, source))
    source_slots = source_view.cache
    clone = type(source)(len(source_slots))
    clone_view = cast(_MutableCacheState, cast(object, clone))
    # The fresh list IS the isolation point: slot replacements on the live
    # cache must never reach the snapshot, and vice versa.
    clone_view.cache = list(source_slots)
    # Batch-mode bookkeeping (None on the single-sequence decode path);
    # carried across so the clone matches deepcopy semantics for batched
    # callers. Dynamic attrs in mlx-lm, hence the targeted ignores.
    clone_view.left_padding = source_view.left_padding
    clone_view.lengths = source_view.lengths
    return clone


def _copy_cache_entry(
    entry: ArraysCache | VlmArraysCache | RotatingKVCache | VlmRotatingKVCache,
) -> ArraysCache | VlmArraysCache | RotatingKVCache | VlmRotatingKVCache:
    """Copy a non-trimmable cache entry as cheaply as correctness allows.

    RotatingKVCache writes into preallocated buffers in place, so reference
    sharing would alias live state into the snapshot — it needs a real copy.
    """
    if isinstance(entry, _arrays_cache_types()):
        return _clone_arrays_cache(cast("ArraysCache | VlmArraysCache", entry))
    return deepcopy(entry)


def is_non_kv_cache_entry(entry: object) -> bool:
    """Return whether an MLX-LM or MLX-VLM cache needs snapshot restoration."""
    return isinstance(
        entry,
        (*_arrays_cache_types(), *_rotating_cache_types()),
    )


def has_recurrent_state_caches(cache: KVCacheType) -> bool:
    """Return whether a cache contains recurrent state requiring restoration."""
    arrays_types = _arrays_cache_types()
    return any(isinstance(entry, arrays_types) for entry in cache)


class _TrimmableRotatingCache(Protocol):
    """The rotating-cache surface positional speculative rollback touches.

    mlx-lm and mlx-vlm ship separate but identical ``RotatingKVCache``
    classes without type stubs; this pins the members the rollback reads
    and writes so the rest stays strictly typed.
    """

    keys: mx.array | None
    values: mx.array | None
    _idx: int

    def trim(self, n: int) -> int: ...


class _TrimmableCache(Protocol):
    """Positional KV caches (``KVCache``, ``QuantizedKVCache`` and kin)."""

    def is_trimmable(self) -> bool: ...

    def trim(self, n: int) -> int: ...


def _is_plain_rotating_cache(entry: object) -> bool:
    """Exactly the upstream sliding-window class, not a subclass.

    Subclasses (mlx-vlm's buffered variant) keep preallocated slack and
    their own trim semantics; they roll back through their ``trim`` alone.
    """
    return type(entry) in _rotating_cache_types()


def supports_positional_rollback(cache: KVCacheType) -> bool:
    """Whether rejected speculative positions can be dropped by trimming.

    True when every entry is attention state whose newest positions can be
    discarded positionally: plain and quantized KV caches, and rotating
    sliding-window caches (see :func:`rollback_speculative_positions` for
    why those qualify inside the speculative loop even after their window
    wraps). Recurrent ``ArraysCache`` state cannot be trimmed, and unknown
    entry types are never assumed safe, so callers keep their snapshot path
    for both.
    """
    arrays_types = _arrays_cache_types()
    for entry in cache:
        if _is_plain_rotating_cache(entry):
            continue
        if isinstance(entry, arrays_types):
            return False
        is_trimmable = getattr(entry, "is_trimmable", None)
        if not callable(is_trimmable) or not callable(getattr(entry, "trim", None)):
            return False
        if not cast(_TrimmableCache, entry).is_trimmable():
            return False
    return True


def rollback_speculative_positions(cache: KVCacheType, num_tokens: int) -> None:
    """Drop the newest *num_tokens* positions from attention-only caches.

    Precondition: the newest write to every rotating entry was a
    multi-token forward (the speculative verify always feeds the bonus plus
    at least one draft). A multi-token write leaves a rotating cache's
    buffer in temporal order with its write index at the end, so the
    rejected positions are exactly the buffer's tail. Trimming moves the
    index back over them, and the tail is then sliced off so the buffer
    stays temporally ordered with ``_idx`` at its end: the next multi-token
    write keeps the full window, a later single-token write (plain-decode
    fallback) treats the buffer as a correctly ordered ring, and drafters
    reading ``state`` never see rejected keys. Without the slice, upstream
    rotating caches would rotate the stale tail into the window on the next
    single-token write once the window has wrapped.

    Callers must check :func:`supports_positional_rollback` first.
    """
    if num_tokens <= 0:
        return
    for entry in cache:
        if _is_plain_rotating_cache(entry):
            rotating = cast(_TrimmableRotatingCache, entry)
            rotating.trim(num_tokens)
            keys = rotating.keys
            values = rotating.values
            if (
                keys is not None
                and values is not None
                and rotating._idx < keys.shape[2]  # pyright: ignore[reportPrivateUsage] - upstream attr
            ):
                rotating.keys = keys[..., : rotating._idx, :]  # pyright: ignore[reportPrivateUsage] - upstream attr
                rotating.values = values[..., : rotating._idx, :]  # pyright: ignore[reportPrivateUsage] - upstream attr
        else:
            cast(_TrimmableCache, entry).trim(num_tokens)


class _BufferedRotatingCache(Protocol):
    """The members of mlx-vlm's ``BufferedRotatingKVCache`` read on restore."""

    keys: mx.array | None
    values: mx.array | None
    offset: int
    max_size: int
    keep: int
    _idx: int


class _PlainRotatingCache(Protocol):
    """The members of a plain ``RotatingKVCache`` written on restore."""

    keys: mx.array | None
    values: mx.array | None
    offset: int
    _idx: int


# Set on each converted entry: the plain class it was, for the restore.
_PLAIN_ROTATING_TYPE = "_skulk_plain_rotating_type"


def _buffered_rotating_cache_class() -> "Callable[..., object] | None":
    """mlx-vlm's ``BufferedRotatingKVCache.from_cache``, or ``None`` without mlx-vlm."""
    try:
        from mlx_vlm.models.cache import BufferedRotatingKVCache
    except ModuleNotFoundError as error:
        if error.name is None or not error.name.startswith("mlx_vlm"):
            raise
        # Linux ships MLX without mlx-vlm; there the loop keeps plain caches.
        return None
    # Typed through object: the upstream method expects mlx-vlm's own rotating
    # class, and the conversion also receives mlx-lm's identical one.
    upstream: object = BufferedRotatingKVCache.from_cache
    return cast("Callable[..., object]", upstream)


def buffer_rotating_caches_for_speculation(
    cache: KVCacheType, tokens_per_round: int
) -> bool:
    """Give plain sliding-window entries room for a speculative loop's writes.

    A speculative verify writes several positions at once, and a plain
    ``RotatingKVCache`` appends a multi-position write by concatenating: each
    round allocates a buffer one round larger than the last until the window
    fills, and every freed buffer is then too small to reuse. MLX keeps them
    all, so a 400-token response from a 12B Gemma 4 left about 9.5 GB of
    freed buffers behind. mlx-vlm's ``BufferedRotatingKVCache``, which its
    own MTP loop converts to the same way, writes into preallocated slack
    instead, and trims positionally. Each converted entry records the class
    it was so :func:`restore_plain_rotating_caches` can put it back.

    Args:
        cache: The prompt cache the loop is about to run on. Only a list can
            have its entries replaced; anything else is left as it is.
        tokens_per_round: Positions one verify writes (bonus plus drafts),
            which sizes the slack as mlx-vlm does.

    Returns:
        Whether any entry was converted.
    """
    if not isinstance(cache, list):
        return False
    from_cache = _buffered_rotating_cache_class()
    if from_cache is None:
        return False
    buffer_size = max(32, min(128, tokens_per_round * 8))
    converted = False
    for index, entry in enumerate(cache):
        if not _is_plain_rotating_cache(entry) or int(getattr(entry, "keep", 0)) != 0:
            continue
        buffered = from_cache(entry, buffer_size=buffer_size)
        setattr(buffered, _PLAIN_ROTATING_TYPE, type(entry))
        cache[index] = buffered
        converted = True
    return converted


def plain_rotating_cache(entry: object) -> object:
    """Return a plain sliding-window cache holding a converted entry's window.

    The window is copied into a buffer of its own size, so nothing keeps the
    converted entry's preallocated buffer alive. Entries that were never
    converted are returned unchanged.
    """
    original = cast("type | None", getattr(entry, _PLAIN_ROTATING_TYPE, None))
    if original is None:
        return entry
    buffered = cast(_BufferedRotatingCache, entry)
    plain_object = cast(
        object, original(max_size=buffered.max_size, keep=buffered.keep)
    )
    plain = cast(_PlainRotatingCache, plain_object)
    keys, values = buffered.keys, buffered.values
    if keys is not None and values is not None:
        # The buffered window is in temporal order up to _idx, which is the
        # layout a plain cache holds after a multi-position write.
        plain.keys = mx.contiguous(keys[..., : buffered._idx, :])  # pyright: ignore[reportPrivateUsage] - upstream attr
        plain.values = mx.contiguous(values[..., : buffered._idx, :])  # pyright: ignore[reportPrivateUsage] - upstream attr
        mx.eval(plain.keys, plain.values)
        plain._idx = buffered._idx  # pyright: ignore[reportPrivateUsage] - upstream attr
    plain.offset = buffered.offset
    return plain_object


def restore_plain_rotating_caches(cache: KVCacheType) -> None:
    """Put back the plain sliding-window entries a speculative loop converted.

    Later requests, the prefix cache and every other caller see the plain
    caches they always have; only the loop runs on the buffered ones.
    """
    if not isinstance(cache, list):
        return
    for index, entry in enumerate(cache):
        restored = plain_rotating_cache(entry)
        if restored is not entry:
            cache[index] = restored


@dataclass(frozen=True, slots=True)
class _SharedKV:
    """A saved branch references one immutable base and owns only its suffix."""

    keys: mx.array
    values: mx.array
    shared: int
    tail_keys: mx.array
    tail_values: mx.array

    @property
    def offset(self) -> int:
        return self.shared + self.tail_keys.shape[2]

    def restore(self) -> KVCache:
        # Build fresh arrays for the live generator. Never memoize the join on
        # the stored entry, which would retain a full copy after the first hit.
        layer = KVCache()
        layer.state = (
            mx.concatenate([self.keys[..., : self.shared, :], self.tail_keys], axis=2),
            mx.concatenate(
                [self.values[..., : self.shared, :], self.tail_values], axis=2
            ),
            self.offset,
        )
        return layer


def _share_prefix(
    previous: KVCacheType, cache: KVCacheType, restored: int
) -> list[object] | None:
    """Share a substantial verified prefix across ordinary local KV snapshots."""
    if restored < 256 or not previous or len(previous) != len(cache):
        return None
    stored: list[object] = []
    checks: list[mx.array] = []
    tails: list[mx.array] = []
    for parent, layer in zip(previous, cache, strict=True):
        if type(layer) is not KVCache:
            return None
        keys, values, offset = layer.state
        if isinstance(parent, _SharedKV):
            # Flatten nested branches. Keep no references to earlier tails.
            base_k, base_v = parent.keys, parent.values
            n = min(restored, parent.shared)
        elif type(parent) is KVCache:
            base_k, base_v, length = parent.state
            n = min(restored, length)
        else:
            return None
        if (
            keys is None
            or values is None
            or base_k is None
            or base_v is None
            or n < 256
            or n >= offset
            or 2 * n < max(base_k.shape[2], offset)
            or keys.dtype != base_k.dtype
            or values.dtype != base_v.dtype
        ):
            return None
        # A stale match or a changed computation must never substitute a
        # different prefix. Evaluate all layer checks in one synchronization.
        checks.append(mx.array_equal(base_k[..., :n, :], keys[..., :n, :]))
        checks.append(mx.array_equal(base_v[..., :n, :], values[..., :n, :]))
        tail_k = mx.array(keys[..., n:offset, :])
        tail_v = mx.array(values[..., n:offset, :])
        tails.extend((tail_k, tail_v))
        stored.append(_SharedKV(base_k, base_v, n, tail_k, tail_v))
    same = mx.all(mx.stack(checks))
    mx.eval(same, *tails)
    return stored if bool(same) else None


def _copy_for_prefix_cache(cache: KVCacheType, *, compact: bool) -> list[object]:
    """Deep-copy a cache for the prefix cache, storing any converted entry plain.

    The consumer stores the cache when it sees the final token, while the
    speculative loop that converted it is still suspended, so a buffered
    entry can arrive here. Stored plain, it costs its window rather than its
    preallocated slack, and it keeps the plain cache's trimming rules: a
    buffered entry reports itself trimmable even past its window.
    """
    stored = [plain_rotating_cache(entry) for entry in deepcopy(list(cache))]
    if compact and all(type(entry) is KVCache for entry in stored):
        buffers: list[mx.array] = []
        for layer in cast(list[KVCache], stored):
            keys, values, offset = layer.state
            if keys is None or values is None or offset == 0:
                continue
            # Only pay for a copy when at least half the allocation is padding.
            # Leave growth capacity on the live generator, not the saved copy.
            if 2 * offset <= keys.shape[2]:
                keys = mx.array(keys[..., :offset, :])
                values = mx.array(values[..., :offset, :])
                layer.state = (keys, values, offset)
            buffers.extend((keys, values))
        # Even an exact-size snapshot can be a lazy extraction that still
        # references the entire generation batch until it is evaluated.
        if buffers:
            mx.eval(*buffers)
    elif any(isinstance(entry, QuantizedKVCache) for entry in stored):
        # Always realize quantized tensors extracted from BatchQuantizedKVCache
        # so saved prefix entries never pin the live generation batch buffer.
        q_buffers: list[mx.array] = []
        for entry in stored:
            if not isinstance(entry, QuantizedKVCache):
                continue
            view = cast(_QuantizedStateCache, cast(object, entry))
            keys, values, offset, group_size, bits = view.state
            if keys is None or values is None or offset == 0:
                continue
            if compact and 2 * offset <= keys[0].shape[2]:
                keys = (
                    mx.array(keys[0][..., :offset, :]),
                    mx.array(keys[1][..., :offset, :]),
                    mx.array(keys[2][..., :offset, :]),
                )
                values = (
                    mx.array(values[0][..., :offset, :]),
                    mx.array(values[1][..., :offset, :]),
                    mx.array(values[2][..., :offset, :]),
                )
                view.state = (keys, values, offset, group_size, bits)
            q_buffers.extend(keys)
            q_buffers.extend(values)
        if q_buffers:
            mx.eval(*q_buffers)
    return stored


def _compact_prefix_branch(entry: KVCache, prompt_length: int) -> None:
    """Keep enough whole MLX allocation blocks to prefill the new prompt."""
    keys, values, offset = entry.state
    if keys is None or values is None:
        return

    step = cast(int, entry.step)
    capacity = ((prompt_length + step - 1) // step) * step
    if capacity >= keys.shape[2]:
        return

    # KVCache.trim only moves the offset. A slice alone can keep the entire
    # parent's storage alive, even when contiguous (e.g. one KV head).
    entry.state = (
        mx.array(keys[..., :capacity, :]),
        mx.array(values[..., :capacity, :]),
        offset,
    )


def snapshot_ssm_states(cache: KVCacheType) -> CacheSnapshot:
    states: list[
        ArraysCache | VlmArraysCache | RotatingKVCache | VlmRotatingKVCache | None
    ] = []
    for c in cache:
        if is_non_kv_cache_entry(c):
            c = cast(
                "ArraysCache | VlmArraysCache | RotatingKVCache | VlmRotatingKVCache",
                c,
            )
            states.append(_copy_cache_entry(c))
        else:
            states.append(None)
    token_count = cache_length(cache)
    return CacheSnapshot(states=states, token_count=token_count)


MAX_SSM_SNAPSHOTS = 16
_MAX_SSM_SNAPSHOTS = MAX_SSM_SNAPSHOTS


def bound_ssm_snapshots(
    snapshots: list[CacheSnapshot] | None,
    *,
    max_snapshots: int = MAX_SSM_SNAPSHOTS,
) -> list[CacheSnapshot] | None:
    """Keep at most ``max_snapshots`` well-spaced SSM checkpoints per prefix entry.

    Snapshots are deduplicated by ``token_count`` (keeping the latest) and
    downsampled when a very long prompt produces many 512-token checkpoints,
    always retaining the newest snapshot so the latest prefix boundary hits.
    """
    if not snapshots:
        return None
    by_pos: dict[int, CacheSnapshot] = {snap.token_count: snap for snap in snapshots}
    ordered = [by_pos[pos] for pos in sorted(by_pos)]
    if len(ordered) <= max_snapshots:
        return ordered
    # Always preserve the newest checkpoint and evenly space the rest.
    if max_snapshots <= 1:
        return [ordered[-1]]
    step = (len(ordered) - 1) / (max_snapshots - 1)
    indices = sorted({int(round(i * step)) for i in range(max_snapshots - 1)})
    indices.append(len(ordered) - 1)
    return [ordered[i] for i in indices]


_bound_ssm_snapshots = bound_ssm_snapshots


def _find_nearest_snapshot(
    snapshots: list[CacheSnapshot],
    target_token_count: int,
) -> CacheSnapshot | None:
    best: CacheSnapshot | None = None
    for snap in snapshots:
        if snap.token_count <= target_token_count and (
            best is None or snap.token_count > best.token_count
        ):
            best = snap
    return best


def has_non_kv_caches(cache: KVCacheType) -> bool:
    """Check if a cache contains any ArraysCache (SSM) entries."""
    return any(is_non_kv_cache_entry(c) for c in cache)


class KVPrefixCache:
    def __init__(self, group: mx.distributed.Group | None):
        self.prompts: list[mx.array] = []  # mx array of tokens (ints)
        self.caches: list[KVCacheType] = []
        self._snapshots: list[list[CacheSnapshot] | None] = []
        self._media_regions: list[list["MediaRegion"]] = []
        self._last_used: list[int] = []  # monotonic counter of last access per entry
        self._access_counter: int = 0
        self._group = group

    def clear(self):
        """Clear all cached prompts and caches."""
        self.prompts.clear()
        self.caches.clear()
        self._snapshots.clear()
        self._media_regions.clear()
        self._last_used.clear()

    def add_kv_cache(
        self,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        ssm_snapshots: list[CacheSnapshot] | None = None,
        media_regions: list["MediaRegion"] | None = None,
        *,
        matched_index: int | None = None,
        restore_pos: int = 0,
    ) -> int:
        """Add a new cache entry and return its retained slot index."""
        count = len(self.caches)
        self._evict_if_needed()
        # Eviction can shift the indices. Only reuse an unchanged slot.
        stored = None
        if (
            self._group is None
            and not ssm_snapshots
            and not media_regions
            and matched_index is not None
            and count == len(self.caches)
            and 0 <= matched_index < count
            and not self._snapshots[matched_index]
            and not self._media_regions[matched_index]
        ):
            reused_index = self._reuse_history(
                matched_index, prompt_tokens, cache, restore_pos
            )
            if reused_index is not None:
                return reused_index
            stored = _share_prefix(self.caches[matched_index], cache, restore_pos)
        if stored is None:
            stored = _copy_for_prefix_cache(
                cache,
                compact=self._group is None and not ssm_snapshots and not media_regions,
            )
        self.prompts.append(prompt_tokens)
        self.caches.append(stored)
        self._snapshots.append(_bound_ssm_snapshots(ssm_snapshots))
        self._media_regions.append(media_regions or [])
        self._access_counter += 1
        self._last_used.append(self._access_counter)
        new_index = self._evict_entry_cap(protect_index=len(self.caches) - 1)
        logger.info(f"KV cache added: {len(prompt_tokens)} tokens")
        return new_index if new_index is not None else len(self.caches) - 1

    def _reuse_history(
        self,
        index: int,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        restore_pos: int,
    ) -> int | None:
        """Keep one snapshot when it can serve both local text histories."""
        parent = self.prompts[index]
        previous = self.caches[index]
        if (
            not previous
            or len(previous) != len(cache)
            or restore_pos <= 0
            or not (
                (
                    all(type(layer) in (KVCache, _SharedKV) for layer in previous)
                    and all(type(layer) is KVCache for layer in cache)
                )
                or (
                    all(isinstance(layer, QuantizedKVCache) for layer in previous)
                    and all(isinstance(layer, QuantizedKVCache) for layer in cache)
                )
            )
        ):
            return None

        # Lookup already refreshed the entry's recency. Replaying an earlier
        # turn (or retrying this one) need not allocate another copy.
        if len(prompt_tokens) <= len(parent) and cache_length(cache) <= restore_pos:
            if all(_entry_length(layer) >= restore_pos for layer in previous) and bool(
                mx.array_equal(prompt_tokens, parent[: len(prompt_tokens)])
            ):
                return index
            return None

        # Replace only a fully preserved history. A match on the computed
        # positions alone would overlook edits to tokens reserved for decode.
        computed = cache_length(previous)
        if (
            len(parent) > len(prompt_tokens)
            or computed > restore_pos
            or any(_entry_length(layer) < computed for layer in cache)
            or not mx.array_equal(parent, prompt_tokens[: len(parent)])
        ):
            return None
        return self.update_kv_cache(
            index, prompt_tokens, cache, None, restore_pos=restore_pos
        )

    def update_kv_cache(
        self,
        index: int,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        snapshots: list[CacheSnapshot] | None,
        restore_pos: int,
        media_regions: list["MediaRegion"] | None = None,
    ) -> int:
        """Update an existing cache entry in-place and return its post-eviction index."""
        old_snapshots = self._snapshots[index]
        merged: list[CacheSnapshot] = []
        if old_snapshots:
            merged = [s for s in old_snapshots if s.token_count <= restore_pos]
        if snapshots:
            merged.extend(snapshots)

        compact = self._group is None and not merged and not media_regions
        previous = self.caches[index]
        stored = None
        if compact and previous and isinstance(previous[0], _SharedKV):
            stored = _share_prefix(previous, cache, restore_pos)
        if stored is None:
            stored = _copy_for_prefix_cache(cache, compact=compact)
        self.prompts[index] = prompt_tokens
        self.caches[index] = stored
        self._snapshots[index] = _bound_ssm_snapshots(merged)
        self._media_regions[index] = media_regions or []
        self._access_counter += 1
        self._last_used[index] = self._access_counter
        logger.info(f"KV cache updated (index {index}): {len(prompt_tokens)} tokens")
        # Evict stale LRU entries on single-node instances if growing this
        # conversation pushed memory past threshold; keep the freshly updated
        # slot protected just as add_kv_cache() keeps the newly added slot.
        # Multi-node rings (self._group is not None) intentionally skip
        # eviction on update so we never introduce an extra distributed
        # all_gather collective that would deadlock mixed-version peers.
        if self._group is None:
            shifted = self._evict_if_needed(protect_index=index)
            if shifted is not None:
                return shifted
        return index

    def _get_snapshot(
        self, entry_index: int, target_token_count: int
    ) -> tuple[int, CacheSnapshot | None]:
        if not has_non_kv_caches(self.caches[entry_index]):
            return target_token_count, None

        snapshots = self._snapshots[entry_index]
        if not snapshots:
            return 0, None

        snap = _find_nearest_snapshot(snapshots, target_token_count)
        if snap is not None:
            return snap.token_count, snap

        return 0, None

    def get_kv_cache(
        self,
        model: Model,
        prompt_tokens: mx.array,
        media_regions: list["MediaRegion"] | None = None,
    ) -> tuple[KVCacheType, mx.array, int | None]:
        """Get KV cache for prompt, returning remaining tokens to prefill.

        Returns:
            Tuple of (cache, remaining_tokens, matched_index) where:
            - cache: KV cache to use for generation
            - remaining_tokens: tokens that still need prefilling
            - matched_index: index of the matched entry (None if no match)

        For models with SSM layers (which are ArraysCache in mlx), the cache is trimmed to the
        nearest SSM snapshot position at or before the match point for correctness.
        Same for rotating KV Cache.

        Media region validation: if the token-level prefix match extends into
        a cached media region whose content_hash differs from the query's, the
        match is truncated to the start of that region.
        """
        max_length = len(prompt_tokens)
        query_regions = media_regions or []

        best_index: int | None = None
        best_length = 0
        is_exact = False

        # Find best cache match
        for i, cached_prompt in enumerate(self.prompts):
            length = get_prefix_length(prompt_tokens, cached_prompt)
            # Batched prefill reserves the tail for decoding. Its prompt key
            # includes those tokens, but the saved KV layers do not. Compare
            # usable lengths before picking a winner or taking the exact hit.
            # Ranks must agree on the same suffix; keep distributed selection
            # and the snapshot rules for specialized caches unchanged.
            if self._group is None and length > best_length:
                layers = self.caches[i]
                if layers and all(
                    type(layer) in (KVCache, _SharedKV)
                    or isinstance(layer, QuantizedKVCache)
                    for layer in layers
                ):
                    length = min(length, min(_entry_length(layer) for layer in layers))
            if length > 0:
                length = self._validate_media_match(
                    length,
                    self._media_regions[i],
                    query_regions,
                )
            if length >= max_length - 1:
                best_index, best_length = i, length
                is_exact = True
                break
            if length > best_length:
                best_index, best_length = i, length

        if best_index is None:
            logger.info(
                f"KV cache miss: cache_entries={len(self.prompts)} "
                f"query_tokens={max_length} query_media_regions={len(query_regions)}"
            )
            return make_kv_cache(model), prompt_tokens, None

        # For exact match: trim to max_length-1 so remaining has the last token
        # For partial match: trim to best_length, remaining has suffix to prefill
        # This ensures stream_generate always has at least one token to start with
        has_ssm = has_non_kv_caches(self.caches[best_index])
        target = (max_length - 1) if is_exact and not has_ssm else best_length
        restore_pos, restore_snap = self._get_snapshot(best_index, target)

        # No usable snapshot — need fresh cache
        if restore_snap is None and has_ssm:
            return make_kv_cache(model), prompt_tokens, None

        selected = self.caches[best_index]
        if selected and isinstance(selected[0], _SharedKV):
            prompt_cache = [
                layer.restore() for layer in cast(list[_SharedKV], selected)
            ]
        else:
            prompt_cache = deepcopy(selected)
        cached_length = cache_length(self.caches[best_index])
        tokens_to_trim = cached_length - restore_pos
        if tokens_to_trim > 0:
            trim_cache(prompt_cache, tokens_to_trim, restore_snap)
            # Reset cache offset to match trimmed length
            for c in prompt_cache:
                if hasattr(c, "offset"):
                    c.offset = restore_pos  # pyright: ignore[reportAttributeAccessIssue]
                if type(c) is KVCache:
                    _compact_prefix_branch(c, max_length)

        self._access_counter += 1
        self._last_used[best_index] = self._access_counter
        remaining = prompt_tokens[restore_pos:]
        logger.info(
            f"KV cache lookup: matched_index={best_index} "
            f"matched_tokens={best_length}/{max_length} "
            f"restore_pos={restore_pos} remaining_tokens={len(remaining)} "
            f"exact_match={is_exact} "
            f"query_media_regions={len(query_regions)} "
            f"cached_media_regions={len(self._media_regions[best_index])}"
        )

        return prompt_cache, remaining, best_index

    @staticmethod
    def _validate_media_match(
        match_length: int,
        cached_regions: list["MediaRegion"],
        query_regions: list["MediaRegion"],
    ) -> int:
        cached_by_start: dict[int, "MediaRegion"] = {
            r.start_pos: r for r in cached_regions
        }
        query_by_start: dict[int, "MediaRegion"] = {
            r.start_pos: r for r in query_regions
        }

        for query_r in query_regions:
            if query_r.start_pos >= match_length:
                break
            cached_r = cached_by_start.get(query_r.start_pos)
            if cached_r is None:
                # The query expects an image span here, but the cached entry has
                # no media metadata for this region. Reusing cache past this point
                # would risk carrying over stale hidden states from a text-only or
                # pre-media-aware entry into a new multimodal request.
                logger.info(
                    f"Query media region at pos {query_r.start_pos} absent in cache — "
                    f"truncating match from {match_length} to {query_r.start_pos}"
                )
                match_length = query_r.start_pos
                break

        for cached_r in cached_regions:
            if cached_r.start_pos >= match_length:
                break
            query_r = query_by_start.get(cached_r.start_pos)
            if query_r is None:
                # Cached entry has an image here but query does not — the KV
                # cache at these positions encodes stale vision embeddings
                # that must not be reused.
                logger.info(
                    f"Media region at pos {cached_r.start_pos} absent in query — "
                    f"truncating match from {match_length} to {cached_r.start_pos}"
                )
                match_length = cached_r.start_pos
                break
            if query_r.content_hash != cached_r.content_hash:
                logger.info(
                    f"Media region mismatch at pos {cached_r.start_pos}: "
                    f"cached={cached_r.content_hash[:12]}... "
                    f"query={query_r.content_hash[:12]}... — "
                    f"truncating match from {match_length} to {cached_r.start_pos}"
                )
                match_length = cached_r.start_pos
                break

        return match_length

    def _evict_entry_cap(self, *, protect_index: int | None = None) -> int | None:
        """Enforce the single-node entry cap while preserving ``protect_index``.

        Skipped for distributed groups so differing node-local environment
        settings cannot diverge cache counts across ranks and hang collectives.
        """
        protected = protect_index
        if self._group is not None:
            return protected
        min_remaining = 1 if protected is not None else 0
        while len(self.caches) > max(min_remaining, _MAX_PREFIX_CACHE_ENTRIES):
            lru_index = min(
                (i for i in range(len(self._last_used)) if i != protected),
                key=lambda i: self._last_used[i],
            )
            evicted_tokens = len(self.prompts[lru_index])
            self.prompts.pop(lru_index)
            self.caches.pop(lru_index)
            self._snapshots.pop(lru_index)
            self._media_regions.pop(lru_index)
            self._last_used.pop(lru_index)
            if protected is not None and lru_index < protected:
                protected -= 1
            mx.clear_cache()
            logger.info(
                f"KV cache evicted LRU entry ({evicted_tokens} tokens) due to entry cap ({_MAX_PREFIX_CACHE_ENTRIES})"
            )
        return protected

    def _evict_if_needed(self, *, protect_index: int | None = None) -> int | None:
        """Evict least recently used entries while over entry cap or memory threshold."""
        protected = protect_index
        min_remaining = 1 if protected is not None else 0
        if len(self.caches) <= min_remaining:
            return protected

        if self._group is None:
            protected = self._evict_entry_cap(protect_index=protected)

        # Evict LRU entries until below threshold
        while (
            len(self.caches) > min_remaining
            and self.get_memory_used_percentage() > _MEMORY_THRESHOLD
        ):
            lru_index = min(
                (i for i in range(len(self._last_used)) if i != protected),
                key=lambda i: self._last_used[i],
            )
            evicted_tokens = len(self.prompts[lru_index])
            self.prompts.pop(lru_index)
            self.caches.pop(lru_index)
            self._snapshots.pop(lru_index)
            self._media_regions.pop(lru_index)
            self._last_used.pop(lru_index)
            if protected is not None and lru_index < protected:
                protected -= 1
            # Return freed Metal buffers before re-measuring memory pressure,
            # otherwise the loop can thrash and evict the entire prefix cache.
            mx.clear_cache()
            logger.info(
                f"KV cache evicted LRU entry ({evicted_tokens} tokens) due to memory usage"
            )
        return protected

    def get_memory_used_percentage(self) -> float:
        local_pressure: float = get_memory_used_percentage()

        if self._group is None:
            return local_pressure

        all_pressure = mx.distributed.all_gather(
            mx.array([local_pressure], dtype=mx.float32),
            group=self._group,
        )
        # .item() evals.
        max_pressure = float(mx.max(all_pressure).item())
        return max_pressure


def trim_cache(
    cache: KVCacheType,
    num_tokens: int,
    snapshot: CacheSnapshot | None = None,
) -> None:
    for i, c in enumerate(cache):
        if is_non_kv_cache_entry(c):
            snapshot_state = snapshot.states[i] if snapshot is not None else None
            if snapshot_state is not None:
                # Copy on restore too: snapshots can be restored more than
                # once (KVPrefixCache reuse), so the live cache must not BE
                # the snapshot's stored object.
                cache[i] = _copy_cache_entry(snapshot_state)  # type: ignore
            elif isinstance(c, _arrays_cache_types()):
                cache_view = cast(_MutableCacheState, c)
                cache_view.cache = [None] * len(cache_view.cache)
            else:
                # Rotating caches have no slot list; without a snapshot the
                # conservative reset is a full empty (forcing re-prefill),
                # because RotatingKVCache.trim cannot trim past a rotated
                # window and stale tokens would silently survive a reject.
                rotating = cast(_ResettableRotatingCache, c)
                rotating.keys = None
                rotating.values = None
                rotating.offset = 0
                rotating._idx = 0  # pyright: ignore[reportPrivateUsage] - upstream attr, reset with offset
        else:
            trim_fn = getattr(c, "trim", None)
            if callable(trim_fn):
                trim_fn(num_tokens)


def encode_prompt(tokenizer: TokenizerWrapper, prompt: str) -> mx.array:
    """Encode a prompt string to token array.

    For chat-templated prompts (which have their own structure markers like
    <|im_user|>, <|im_middle|>, etc.), we should NOT add BOS/EOS tokens as
    that would corrupt the prompt structure.
    """
    # Chat templates define their own structure - don't add BOS/EOS
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    return mx.array(prompt_tokens)


def _entry_length(c: object) -> int:
    # Use .offset attribute which KVCache types have (len() not implemented in older QuantizedKVCache).
    if hasattr(c, "offset"):
        return int(c.offset)  # type: ignore[attr-defined]
    # For CacheList
    if hasattr(c, "size"):
        return int(c.size())  # type: ignore
    return 0


def cache_length(cache: KVCacheType) -> int:
    """Get the number of tokens in a KV cache."""
    return max(_entry_length(c) for c in cache)


# Bound each temporary mismatch mask to 16 KiB, even for long contexts.
_PREFIX_BLOCK_TOKENS = 16_384


def get_prefix_length(prompt: mx.array, cached_prompt: mx.array) -> int:
    """Count matching leading tokens, stopping at the shorter prompt."""
    n = min(int(prompt.shape[0]), int(cached_prompt.shape[0]))
    if n == 0:
        return 0

    if (
        prompt.ndim == cached_prompt.ndim == 1
        and prompt.dtype == cached_prompt.dtype
        and mx.issubdtype(prompt.dtype, mx.integer)
    ):
        # View the token buffers directly. Launching MLX reductions and reading
        # a scalar back for every cache entry serializes the search on the GPU.
        query = np.asarray(prompt)
        cached = np.asarray(cached_prompt)
        for start in range(0, n, _PREFIX_BLOCK_TOKENS):
            end = min(start + _PREFIX_BLOCK_TOKENS, n)
            different = np.not_equal(query[start:end], cached[start:end])
            first = int(different.argmax())
            # argmax also returns zero when the whole block matches.
            if different[first]:
                return start + first
        return n

    # Preserve MLX promotion rules for mixed dtypes and non-token inputs.
    equal = mx.equal(prompt[:n], cached_prompt[:n]).astype(mx.int32)
    prefix_mask = mx.cumprod(equal)  # stays 1 until first mismatch, then 0 forever
    return int(mx.sum(prefix_mask).item())


def get_available_memory() -> Memory:
    mem: int = psutil.virtual_memory().available
    return Memory.from_bytes(mem)


def get_memory_used_percentage() -> float:
    mem = psutil.virtual_memory()
    # percent is 0-100
    return float(mem.percent / 100)


def make_kv_cache(
    model: Model, max_kv_size: int | None = None, keep: int = 0
) -> KVCacheType:
    assert hasattr(model, "layers")

    backend = get_kv_cache_backend()
    if max_kv_size is not None:
        logger.info(f"Using rotating KV cache with {max_kv_size=} with {keep=}")
        return [RotatingKVCache(max_size=max_kv_size, keep=keep) for _ in model.layers]

    if backend == "mlx_quantized":
        if KV_CACHE_BITS is None:
            raise ValueError(
                "SKULK_KV_CACHE_BACKEND=mlx_quantized requires SKULK_KV_CACHE_BITS to be set"
            )
        logger.info(
            f"Using MLX quantized KV cache with bits={KV_CACHE_BITS} group_size={CACHE_GROUP_SIZE}"
        )
        if hasattr(model, "make_cache"):
            template_cache = cast(
                list[object],
                model.make_cache(),  # type: ignore[reportUnknownMemberType]
            )
            quantized_caches: list[object] = []
            for entry in template_cache:
                if isinstance(entry, KVCache):
                    quantized_caches.append(
                        BatchableQuantizedKVCache(
                            group_size=CACHE_GROUP_SIZE,
                            bits=KV_CACHE_BITS,
                        )
                    )
                else:
                    quantized_caches.append(entry)
            return quantized_caches
        return [
            BatchableQuantizedKVCache(group_size=CACHE_GROUP_SIZE, bits=KV_CACHE_BITS)
            for _ in model.layers
        ]

    if backend in ("turboquant", "turboquant_adaptive"):
        ensure_standard_attention(model)
        key_bits = TURBOQUANT_K_BITS or DEFAULT_TURBOQUANT_K_BITS
        value_bits = TURBOQUANT_V_BITS or DEFAULT_TURBOQUANT_V_BITS
        if backend == "turboquant_adaptive":
            logger.info(
                "Using TurboQuant adaptive KV cache "
                f"with key_bits={key_bits} value_bits={value_bits} fp16_layers={TURBOQUANT_FP16_LAYERS}"
            )
            return make_turboquant_adaptive_cache(
                model,
                key_bits=key_bits,
                value_bits=value_bits,
                fp16_layers=TURBOQUANT_FP16_LAYERS,
            )
        logger.info(
            f"Using TurboQuant KV cache with key_bits={key_bits} value_bits={value_bits}"
        )
        return make_turboquant_cache_from_template(
            model,
            key_bits=key_bits,
            value_bits=value_bits,
        )

    if backend == "optiq":
        try:
            optiq_turbo_kv_cache = importlib.import_module("optiq.core.turbo_kv_cache")
            optiq_turbo_kv_cache_dict = cast(
                dict[str, object], vars(optiq_turbo_kv_cache)
            )
            optiq_kv_cache = cast(
                _OptiqKVCacheFactory,
                optiq_turbo_kv_cache_dict["TurboQuantKVCache"],
            )
            patch_attention = cast(
                Callable[[], None],
                optiq_turbo_kv_cache_dict["patch_attention"],
            )
        except ImportError as exc:
            raise RuntimeError(
                "SKULK_KV_CACHE_BACKEND=optiq requires mlx-optiq to be installed. "
                "Install with: pip install mlx-optiq"
            ) from exc

        def _is_power_of_two(n: int) -> bool:
            return n > 0 and (n & (n - 1)) == 0

        # Check model compatibility before patching attention.
        # optiq requires power-of-two head_dim and currently produces
        # incorrect output with GQA models (num_kv_heads != num_q_heads).
        if len(model.layers) > 0:
            sample_layer = model.layers[0]
            sample_attn = getattr(sample_layer, "self_attn", sample_layer)
            sample_head_dim = getattr(sample_attn, "head_dim", 128)
            n_heads = getattr(sample_attn, "n_heads", 0)
            n_kv_heads = getattr(sample_attn, "n_kv_heads", n_heads)

            incompatible = False
            if not _is_power_of_two(sample_head_dim):
                logger.warning(
                    f"mlx-optiq requires power-of-two head_dim but model has head_dim={sample_head_dim}; "
                    f"falling back to default KV cache"
                )
                incompatible = True
            elif n_kv_heads != 0 and n_kv_heads != n_heads:
                logger.warning(
                    f"mlx-optiq does not yet support GQA (n_heads={n_heads}, n_kv_heads={n_kv_heads}); "
                    f"falling back to default KV cache"
                )
                incompatible = True

            if incompatible:
                if hasattr(model, "make_cache"):
                    return model.make_cache()  # type: ignore
                return [KVCache() for _ in model.layers]

        patch_attention()
        logger.info(f"Using mlx-optiq KV cache with bits={OPTIQ_BITS}")

        if hasattr(model, "make_cache"):
            template_cache = cast(
                list[object],
                model.make_cache(),  # type: ignore[reportUnknownMemberType]
            )
            num_kv = sum(1 for entry in template_cache if isinstance(entry, KVCache))
            kv_pos = -1
            caches: list[object] = []
            for layer_i, entry in enumerate(template_cache):
                if isinstance(entry, KVCache):
                    kv_pos += 1
                    is_edge = kv_pos < OPTIQ_FP16_LAYERS or kv_pos >= max(
                        num_kv - OPTIQ_FP16_LAYERS, 0
                    )
                    if is_edge:
                        caches.append(KVCache())
                    else:
                        if 0 <= layer_i < len(model.layers):
                            attn = getattr(
                                model.layers[layer_i],
                                "self_attn",
                                model.layers[layer_i],
                            )
                            head_dim = getattr(attn, "head_dim", 128)
                        else:
                            head_dim = 128
                        caches.append(
                            optiq_kv_cache(
                                head_dim=head_dim, bits=OPTIQ_BITS, seed=42 + kv_pos
                            )
                        )
                else:
                    caches.append(entry)
            return caches

        if len(model.layers) > 0:
            first_layer = model.layers[0]
            attn = getattr(first_layer, "self_attn", first_layer)
            head_dim = getattr(attn, "head_dim", 128)
        else:
            head_dim = 128
        n_layers = len(model.layers)
        return [
            KVCache()
            if (i < OPTIQ_FP16_LAYERS or i >= n_layers - OPTIQ_FP16_LAYERS)
            else optiq_kv_cache(head_dim=head_dim, bits=OPTIQ_BITS, seed=42 + i)
            for i, _ in enumerate(model.layers)
        ]

    if hasattr(model, "make_cache"):
        logger.info("Using MLX LM's make cache")
        return model.make_cache()  # type: ignore

    logger.info("Using default KV cache")
    return [KVCache() for _ in model.layers]


def get_kv_cache_backend() -> KVCacheBackend:
    backend = KV_CACHE_BACKEND
    if backend not in VALID_KV_CACHE_BACKENDS:
        logger.warning(
            f"Unknown SKULK_KV_CACHE_BACKEND={backend!r}; falling back to {DEFAULT_KV_CACHE_BACKEND!r}"
        )
        return DEFAULT_KV_CACHE_BACKEND
    return backend
