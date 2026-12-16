"""Batched quantized KV cache for MLX continuous batching (``mlx_quantized``).

Upstream ``mlx_lm.models.cache.QuantizedKVCache`` stores single-sequence
quantized key/value tuples ``(q, scales, biases)`` but does not implement the
``merge`` / ``extend`` / ``filter`` / ``extract`` / ``prepare`` / ``finalize``
protocol required by ``mlx_lm.generate.BatchGenerator``.

``BatchableQuantizedKVCache`` subclasses ``QuantizedKVCache`` (preserving
``isinstance(..., QuantizedKVCache)`` checks everywhere) and adds ``size()``
plus ``merge()`` returning a ``BatchQuantizedKVCache``. ``BatchQuantizedKVCache``
exposes ``.bits`` and ``.group_size`` so ``mlx_lm.models.base`` dispatches
``quantized_scaled_dot_product_attention`` natively across batched sequences.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast

import mlx.core as mx
import mlx_lm.models.cache as _mlx_cache
from mlx_lm.models.cache import QuantizedKVCache

QuantizedTriple = tuple[mx.array, mx.array, mx.array]


class _CreateCausalMaskFn(Protocol):
    def __call__(
        self,
        n: int,
        offset: int = 0,
        *,
        window_size: int | None = None,
        right_padding: mx.array | None = None,
        left_padding: mx.array | None = None,
    ) -> mx.array: ...


class _DynamicRollFn(Protocol):
    def __call__(self, x: mx.array, shifts: mx.array, axis: int) -> mx.array: ...


class _QuantizedCacheView(Protocol):
    keys: QuantizedTriple | None
    values: QuantizedTriple | None
    offset: int
    group_size: int
    bits: int
    step: int


_mlx_cache_dict = cast(Mapping[str, object], cast(object, vars(_mlx_cache)))
_create_causal_mask = cast(_CreateCausalMaskFn, _mlx_cache_dict["create_causal_mask"])
_dynamic_roll = cast(_DynamicRollFn, _mlx_cache_dict["dynamic_roll"])


def _view(cache: QuantizedKVCache) -> _QuantizedCacheView:
    return cast(_QuantizedCacheView, cast(object, cache))


def _map_triple(
    fn: Callable[[mx.array], mx.array],
    triple: QuantizedTriple,
) -> QuantizedTriple:
    return (fn(triple[0]), fn(triple[1]), fn(triple[2]))


def _triple_nbytes(triple: QuantizedTriple) -> int:
    return int(triple[0].nbytes) + int(triple[1].nbytes) + int(triple[2].nbytes)


class BatchableQuantizedKVCache(QuantizedKVCache):
    """Single-sequence quantized KV cache that can be merged into a batch."""

    def size(self) -> int:
        """Return the number of valid cached tokens."""
        return int(self.offset)

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
    ) -> tuple[QuantizedTriple, QuantizedTriple]:
        """Quantize and append ``keys``/``values`` in place, returning active triples.

        Allocates packed ``uint32`` storage using ``(dim * bits) // 32`` so
        non-power-of-two bit widths (3-bit and 6-bit) match ``mx.quantize``.

        Args:
            keys: Unquantized key tensor of shape ``(B, H_kv, S, D_k)``.
            values: Unquantized value tensor of shape ``(B, H_kv, S, D_v)``.

        Returns:
            Tuple ``(q_keys, q_values)`` of quantized ``(packed, scales, biases)``
            triples sliced to ``self.offset``.
        """
        view = _view(self)
        batch_size, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        prev = int(view.offset)
        step = int(view.step)

        if view.keys is None or (prev + num_steps) > view.keys[0].shape[-2]:
            bits_per_word = 8 * mx.uint32.size
            new_steps = (step + num_steps - 1) // step * step
            shape = (batch_size, n_kv_heads, new_steps)

            def init_quant(dim: int) -> QuantizedTriple:
                packed_dim = (dim * view.bits) // bits_per_word
                return (
                    mx.zeros((*shape, packed_dim), dtype=mx.uint32),
                    mx.zeros((*shape, dim // view.group_size), dtype=keys.dtype),
                    mx.zeros((*shape, dim // view.group_size), dtype=keys.dtype),
                )

            def expand_quant(tensor: mx.array) -> mx.array:
                new_tensor = mx.zeros((*shape, tensor.shape[-1]), dtype=tensor.dtype)
                return mx.concatenate([tensor, new_tensor], axis=-2)

            if view.keys is not None and view.values is not None:
                if prev % step != 0:
                    view.keys = _map_triple(lambda x: x[..., :prev, :], view.keys)
                    view.values = _map_triple(lambda x: x[..., :prev, :], view.values)
                view.keys = _map_triple(expand_quant, view.keys)
                view.values = _map_triple(expand_quant, view.values)
            else:
                view.keys = init_quant(k_head_dim)
                view.values = init_quant(v_head_dim)

        assert view.keys is not None and view.values is not None
        view.offset = prev + num_steps
        end = view.offset
        q_keys: QuantizedTriple = mx.quantize(
            keys, group_size=view.group_size, bits=view.bits
        )
        q_values: QuantizedTriple = mx.quantize(
            values, group_size=view.group_size, bits=view.bits
        )
        for i in range(3):
            view.keys[i][..., prev:end, :] = q_keys[i]
            view.values[i][..., prev:end, :] = q_values[i]

        if end == view.keys[0].shape[2]:
            return view.keys, view.values
        return (
            _map_triple(lambda x: x[..., :end, :], view.keys),
            _map_triple(lambda x: x[..., :end, :], view.values),
        )

    @classmethod
    def merge(
        cls,
        caches: Sequence[QuantizedKVCache],
    ) -> BatchQuantizedKVCache:
        """Merge single-sequence quantized caches into a left-padded batch cache.

        Args:
            caches: Non-empty sequence of compatible single-sequence caches.

        Returns:
            A :class:`BatchQuantizedKVCache` containing all input histories.
        """
        return BatchQuantizedKVCache.merge(caches)


class BatchQuantizedKVCache:
    """Left-padded batched quantized KV cache matching ``BatchKVCache`` semantics."""

    step: int = 256

    def __init__(
        self,
        left_padding: list[int],
        *,
        group_size: int = 64,
        bits: int = 8,
    ) -> None:
        self.keys: QuantizedTriple | None = None
        self.values: QuantizedTriple | None = None
        self.left_padding: mx.array = mx.array(left_padding)
        self.offset: mx.array = mx.array([-pad for pad in left_padding])
        self._idx: int = 0
        self._right_padding: mx.array | None = None
        self.group_size: int = group_size
        self.bits: int = bits

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
    ) -> tuple[QuantizedTriple, QuantizedTriple]:
        """Quantize and append batched ``keys``/``values`` in place.

        Grows internal ``(packed, scales, biases)`` buffers in ``step``-token
        blocks, updates per-sequence ``offset`` and ``_idx``, and returns the
        active prefix sliced to ``_idx``.

        Args:
            keys: Unquantized batched keys ``(B, H_kv, S, D_k)``.
            values: Unquantized batched values ``(B, H_kv, S, D_v)``.

        Returns:
            Tuple ``(q_keys, q_values)`` of quantized triples up to ``_idx``.
        """
        batch_size, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        prev = self._idx

        if self.keys is None or (prev + num_steps) > self.keys[0].shape[-2]:
            bits_per_word = 8 * mx.uint32.size
            new_steps = (self.step + num_steps - 1) // self.step * self.step
            shape = (batch_size, n_kv_heads, new_steps)

            def init_quant(dim: int) -> QuantizedTriple:
                packed_dim = (dim * self.bits) // bits_per_word
                return (
                    mx.zeros((*shape, packed_dim), dtype=mx.uint32),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                )

            def expand_quant(tensor: mx.array) -> mx.array:
                new_tensor = mx.zeros((*shape, tensor.shape[-1]), dtype=tensor.dtype)
                return mx.concatenate([tensor, new_tensor], axis=-2)

            if self.keys is not None and self.values is not None:
                if prev % self.step != 0:
                    self.keys = _map_triple(lambda x: x[..., :prev, :], self.keys)
                    self.values = _map_triple(lambda x: x[..., :prev, :], self.values)
                self.keys = _map_triple(expand_quant, self.keys)
                self.values = _map_triple(expand_quant, self.values)
            else:
                self.keys = init_quant(k_head_dim)
                self.values = init_quant(v_head_dim)

        assert self.keys is not None and self.values is not None
        self.offset = self.offset + num_steps
        self._idx += num_steps

        q_keys: QuantizedTriple = mx.quantize(
            keys, group_size=self.group_size, bits=self.bits
        )
        q_values: QuantizedTriple = mx.quantize(
            values, group_size=self.group_size, bits=self.bits
        )
        for i in range(3):
            self.keys[i][..., prev : self._idx, :] = q_keys[i]
            self.values[i][..., prev : self._idx, :] = q_values[i]

        # Ensure offset and left_padding stay tied into the eval graph.
        self.keys = (
            mx.depends(self.keys[0], (self.offset, self.left_padding)),
            self.keys[1],
            self.keys[2],
        )
        return self.keys_and_values()

    def keys_and_values(self) -> tuple[QuantizedTriple, QuantizedTriple]:
        """Return active quantized key/value triples sliced to ``_idx``."""
        assert self.keys is not None and self.values is not None
        idx = self._idx
        return (
            _map_triple(lambda x: x[..., :idx, :], self.keys),
            _map_triple(lambda x: x[..., :idx, :], self.values),
        )

    def prepare(
        self,
        *,
        left_padding: list[int] | None = None,
        lengths: list[int] | None = None,
        right_padding: list[int] | None = None,
    ) -> None:
        """Configure left or right padding before a batched prompt pass.

        Mutates ``left_padding``/``offset`` for empty caches when ``left_padding``
        is supplied, and records ``right_padding`` for :meth:`finalize`.

        Args:
            left_padding: Optional per-sequence left-padding counts (empty cache only).
            lengths: Unused hook parameter kept for upstream cache protocol parity.
            right_padding: Optional per-sequence right-padding counts to roll after prefill.
        """
        del lengths
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchQuantizedKVCache"
                )
            lp = mx.array(left_padding)
            self.left_padding += lp
            self.offset = self.offset - lp

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self) -> None:
        """Convert pending right-padded prefill tokens into left padding in place.

        Rolls all quantized key/value tensors along the sequence axis so valid
        tokens are right-aligned at ``_idx``, updates ``offset``/``left_padding``,
        and clears ``_right_padding``.
        """
        if self._right_padding is not None:
            padding = self._right_padding
            if self.keys is not None and self.values is not None:
                shifts = padding[:, None]
                self.keys = _map_triple(
                    lambda x: _dynamic_roll(x, shifts, axis=2), self.keys
                )
                self.values = _map_triple(
                    lambda x: _dynamic_roll(x, shifts, axis=2), self.values
                )
                self.offset = self.offset - padding
                self.left_padding += padding
            self._right_padding = None

    @property
    def state(
        self,
    ) -> tuple[
        QuantizedTriple | None,
        QuantizedTriple | None,
        mx.array,
        mx.array,
        int,
        int,
        int,
    ]:
        """Return serializable/evaluatable cache state tuple."""
        return (
            self.keys,
            self.values,
            self.offset,
            self.left_padding,
            self._idx,
            self.group_size,
            self.bits,
        )

    @state.setter
    def state(
        self,
        v: tuple[
            QuantizedTriple | None,
            QuantizedTriple | None,
            mx.array,
            mx.array,
            int,
            int,
            int,
        ],
    ) -> None:
        (
            self.keys,
            self.values,
            self.offset,
            self.left_padding,
            self._idx,
            self.group_size,
            self.bits,
        ) = v

    def is_trimmable(self) -> bool:
        """Return ``True`` because quantized KV caches support positional trimming."""
        return True

    def trim(self, n: int) -> int:
        """Trim up to ``n`` tokens from the end of the batch cache in place.

        Args:
            n: Maximum number of trailing tokens to discard.

        Returns:
            Actual number of tokens trimmed.
        """
        n = min(self._idx, n)
        self._idx -= n
        self.offset = self.offset - n
        return n

    def make_mask(
        self,
        N: int,  # noqa: N803 - matches upstream mlx-lm BatchKVCache.make_mask signature
        return_array: bool = False,
        window_size: int | None = None,
        right_padding: mx.array | None = None,
    ) -> mx.array:
        """Build a causal attention mask honoring per-sequence ``left_padding``.

        Args:
            N: Number of new query tokens in this forward step.
            return_array: Unused hook flag kept for upstream protocol parity.
            window_size: Optional sliding-window attention bound.
            right_padding: Optional per-sequence right-padding mask counts.

        Returns:
            Boolean causal attention mask array for quantized SDPA.
        """
        del return_array
        return _create_causal_mask(
            N,
            offset=self._idx,
            window_size=window_size,
            right_padding=right_padding,
            left_padding=self.left_padding,
        )

    def filter(self, batch_indices: list[int]) -> None:
        """In-place filter to keep just the given batch indices."""
        if not batch_indices:
            self.keys = None
            self.values = None
            self.offset = mx.array([], dtype=self.offset.dtype)
            self.left_padding = mx.array([], dtype=self.left_padding.dtype)
            self._idx = 0
            return

        if self.keys is not None and self.values is not None:
            self.keys = _map_triple(lambda x: x[batch_indices], self.keys)
            self.values = _map_triple(lambda x: x[batch_indices], self.values)
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]

        min_left_pad = min(cast(list[int], self.left_padding.tolist()))
        if min_left_pad > 0:
            if self.keys is not None and self.values is not None:
                self.keys = _map_triple(
                    lambda x: x[..., min_left_pad:, :], self.keys
                )
                self.values = _map_triple(
                    lambda x: x[..., min_left_pad:, :], self.values
                )
            self._idx -= min_left_pad
            self.left_padding -= min_left_pad

    def extend(self, other: BatchQuantizedKVCache) -> None:
        """In-place extend this batch cache with ``other``."""
        if self.bits != other.bits or self.group_size != other.group_size:
            raise ValueError(
                "Cannot extend BatchQuantizedKVCache with mismatched quantization settings "
                f"(bits={self.bits} vs {other.bits}, group_size={self.group_size} vs {other.group_size})"
            )

        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        ref = self if self.keys is not None else other
        assert ref.keys is not None and ref.values is not None
        ref_keys = ref.keys
        ref_values = ref.values
        l1 = self.keys[0].shape[2] if self.keys is not None else 0
        l2 = other.keys[0].shape[2] if other.keys is not None else 0
        max_size = max(l1, l2)

        def pad_side(
            cache: BatchQuantizedKVCache,
        ) -> tuple[QuantizedTriple, QuantizedTriple, mx.array, mx.array]:
            left = max_idx - cache._idx
            if cache.keys is None or cache.values is None:
                bc = int(cache.offset.shape[0])
                k: QuantizedTriple = (
                    mx.zeros(
                        (bc, ref_keys[0].shape[1], max_size, ref_keys[0].shape[3]),
                        dtype=ref_keys[0].dtype,
                    ),
                    mx.zeros(
                        (bc, ref_keys[1].shape[1], max_size, ref_keys[1].shape[3]),
                        dtype=ref_keys[1].dtype,
                    ),
                    mx.zeros(
                        (bc, ref_keys[2].shape[1], max_size, ref_keys[2].shape[3]),
                        dtype=ref_keys[2].dtype,
                    ),
                )
                v: QuantizedTriple = (
                    mx.zeros(
                        (bc, ref_values[0].shape[1], max_size, ref_values[0].shape[3]),
                        dtype=ref_values[0].dtype,
                    ),
                    mx.zeros(
                        (bc, ref_values[1].shape[1], max_size, ref_values[1].shape[3]),
                        dtype=ref_values[1].dtype,
                    ),
                    mx.zeros(
                        (bc, ref_values[2].shape[1], max_size, ref_values[2].shape[3]),
                        dtype=ref_values[2].dtype,
                    ),
                )
            else:
                k, v = cache.keys, cache.values
                right = max_size - k[0].shape[2] - left
                if right < 0:
                    trim = right
                    k = _map_triple(lambda x: x[..., :trim, :], k)
                    v = _map_triple(lambda x: x[..., :trim, :], v)
                    right = 0
                if left != 0 or right != 0:
                    pad_spec = [(0, 0), (0, 0), (left, right), (0, 0)]
                    k = _map_triple(lambda x: mx.pad(x, pad_spec), k)
                    v = _map_triple(lambda x: mx.pad(x, pad_spec), v)
            return k, v, cache.offset, cache.left_padding + left

        k1, v1, o1, lp1 = pad_side(self)
        k2, v2, o2, lp2 = pad_side(other)
        self.keys = (
            mx.concatenate([k1[0], k2[0]]),
            mx.concatenate([k1[1], k2[1]]),
            mx.concatenate([k1[2], k2[2]]),
        )
        self.values = (
            mx.concatenate([v1[0], v2[0]]),
            mx.concatenate([v1[1], v2[1]]),
            mx.concatenate([v1[2], v2[2]]),
        )
        self.offset = mx.concatenate([o1, o2])
        self.left_padding = mx.concatenate([lp1, lp2])
        self._idx = max_idx

    def extract(self, idx: int) -> BatchableQuantizedKVCache:
        """Extract one sequence into a standalone ``BatchableQuantizedKVCache``."""
        cache = BatchableQuantizedKVCache(group_size=self.group_size, bits=self.bits)
        if self.keys is None or self.values is None:
            return cache
        mx.eval(self.left_padding)
        padding = cast(list[int], self.left_padding.tolist())[idx]
        if padding >= self._idx:
            return cache
        end = self._idx
        extracted_k = _map_triple(
            lambda x: mx.contiguous(x[idx : idx + 1, :, padding:end, :]),
            self.keys,
        )
        extracted_v = _map_triple(
            lambda x: mx.contiguous(x[idx : idx + 1, :, padding:end, :]),
            self.values,
        )
        view = _view(cache)
        view.keys = extracted_k
        view.values = extracted_v
        view.offset = int(extracted_k[0].shape[2])
        return cache

    @classmethod
    def merge(
        cls,
        caches: Sequence[QuantizedKVCache],
    ) -> BatchQuantizedKVCache:
        """Merge single-sequence quantized caches into one left-padded batch.

        All input caches must share identical ``bits`` and ``group_size``.

        Args:
            caches: Sequence of single-sequence quantized caches to batch.

        Returns:
            A :class:`BatchQuantizedKVCache` right-aligned to the longest input.

        Raises:
            ValueError: If input caches have mismatched ``bits`` or ``group_size``.
        """
        if not caches:
            return cls([])
        views = [_view(c) for c in caches]
        bits = int(views[0].bits)
        group_size = int(views[0].group_size)
        for v in views[1:]:
            if int(v.bits) != bits or int(v.group_size) != group_size:
                raise ValueError(
                    "Cannot merge QuantizedKVCache instances with mismatched quantization settings "
                    f"(bits={bits} vs {v.bits}, group_size={group_size} vs {v.group_size})"
                )

        lengths = [int(v.offset) for v in views]
        max_length = max(lengths)
        if max_length == 0:
            return cls([0] * len(caches), group_size=group_size, bits=bits)

        padding = [max_length - length for length in lengths]
        batch_size = len(caches)
        ref = next(v for v in views if v.keys is not None and v.values is not None)
        assert ref.keys is not None and ref.values is not None

        keys: QuantizedTriple = (
            mx.zeros(
                (batch_size, ref.keys[0].shape[1], max_length, ref.keys[0].shape[3]),
                dtype=ref.keys[0].dtype,
            ),
            mx.zeros(
                (batch_size, ref.keys[1].shape[1], max_length, ref.keys[1].shape[3]),
                dtype=ref.keys[1].dtype,
            ),
            mx.zeros(
                (batch_size, ref.keys[2].shape[1], max_length, ref.keys[2].shape[3]),
                dtype=ref.keys[2].dtype,
            ),
        )
        values: QuantizedTriple = (
            mx.zeros(
                (batch_size, ref.values[0].shape[1], max_length, ref.values[0].shape[3]),
                dtype=ref.values[0].dtype,
            ),
            mx.zeros(
                (batch_size, ref.values[1].shape[1], max_length, ref.values[1].shape[3]),
                dtype=ref.values[1].dtype,
            ),
            mx.zeros(
                (batch_size, ref.values[2].shape[1], max_length, ref.values[2].shape[3]),
                dtype=ref.values[2].dtype,
            ),
        )
        for i, (pad, v) in enumerate(zip(padding, views, strict=True)):
            if v.keys is None or v.values is None or v.offset == 0:
                continue
            for j in range(3):
                keys[j][i : i + 1, :, pad : pad + v.offset, :] = v.keys[j][
                    ..., : v.offset, :
                ]
                values[j][i : i + 1, :, pad : pad + v.offset, :] = v.values[j][
                    ..., : v.offset, :
                ]

        merged = cls(padding, group_size=group_size, bits=bits)
        merged.keys = keys
        merged.values = values
        merged.offset += max_length
        merged._idx = max_length
        return merged

    def size(self) -> int:
        """Return the active sequence length ``_idx`` of the batch cache."""
        return self._idx

    def empty(self) -> bool:
        """Return ``True`` when no quantized key/value buffers are allocated."""
        return self.keys is None

    @property
    def nbytes(self) -> int:
        """Return total byte size across quantized keys, values, scales, and biases."""
        if self.keys is None or self.values is None:
            return 0
        return _triple_nbytes(self.keys) + _triple_nbytes(self.values)
