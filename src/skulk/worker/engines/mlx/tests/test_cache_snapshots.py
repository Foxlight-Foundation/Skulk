# pyright: reportPrivateUsage=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportIndexIssue=false, reportArgumentType=false
# pyright: reportMissingTypeStubs=false
"""Unit tests for the reference-snapshot semantics of SSM cache rollback.

``snapshot_ssm_states`` reference-clones ArraysCache entries instead of
deep-copying them (the MTP verify loop snapshots every round, and deepcopy
forces a recurrent-state buffer copy + GPU sync per round). That is only
correct because SSM layers *replace* cache slots wholesale and never mutate
the stored arrays in place. These tests pin that contract.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

try:
    from mlx_vlm.models.cache import ArraysCache as VlmArraysCache
except ModuleNotFoundError:
    VlmArraysCache = None

from skulk.worker.engines.mlx.cache import (
    _MAX_SSM_SNAPSHOTS,
    CacheSnapshot,
    KVPrefixCache,
    _bound_ssm_snapshots,
    snapshot_ssm_states,
    trim_cache,
)


def test_cache_module_imports_without_optional_mlx_vlm() -> None:
    """Linux text-only MLX must not require the macOS-only VLM package."""
    script = textwrap.dedent(
        """
        import builtins

        real_import = builtins.__import__

        def import_without_mlx_vlm(name, *args, **kwargs):
            if name == "mlx_vlm" or name.startswith("mlx_vlm."):
                raise ModuleNotFoundError(
                    "No module named 'mlx_vlm'",
                    name="mlx_vlm",
                )
            return real_import(name, *args, **kwargs)

        builtins.__import__ = import_without_mlx_vlm

        from skulk.worker.engines.mlx import cache

        assert cache.VlmArraysCache is cache.ArraysCache
        assert cache.VlmRotatingKVCache is cache.RotatingKVCache
        """
    )

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )


def _arrays_cache(values: list[float]) -> ArraysCache:
    cache = ArraysCache(len(values))
    for slot, value in enumerate(values):
        cache[slot] = mx.full((1, 4), value)
    return cache


def _assert_slots_equal(entry: object, values: list[float]) -> None:
    assert isinstance(entry, ArraysCache)
    for slot, value in enumerate(values):
        assert mx.allclose(entry[slot], mx.full((1, 4), value)), (
            f"slot {slot} expected {value}"
        )


class TestArraysCacheSnapshot:
    def test_restore_undoes_slot_replacement(self) -> None:
        ssm = _arrays_cache([1.0, 2.0])
        live: list[object] = [ssm]
        snapshot = snapshot_ssm_states(live)

        # SSM forward passes replace slots wholesale — simulate one.
        ssm[0] = mx.full((1, 4), 9.0)
        ssm[1] = mx.full((1, 4), 8.0)

        trim_cache(live, 1, snapshot)
        _assert_slots_equal(live[0], [1.0, 2.0])

    def test_snapshot_survives_multiple_restores(self) -> None:
        # KVPrefixCache restores the same snapshot across requests; the live
        # cache must never BE the snapshot's stored object.
        live: list[object] = [_arrays_cache([1.0, 2.0])]
        snapshot = snapshot_ssm_states(live)

        for round_value in (5.0, 6.0):
            restored = live[0]
            assert isinstance(restored, ArraysCache)
            restored[0] = mx.full((1, 4), round_value)
            trim_cache(live, 1, snapshot)
            _assert_slots_equal(live[0], [1.0, 2.0])
            assert live[0] is not snapshot.states[0]

    def test_snapshot_shares_array_references(self) -> None:
        # The point of the change: no buffer copies at snapshot time.
        ssm = _arrays_cache([1.0])
        snapshot = snapshot_ssm_states([ssm])
        snapshot_entry = snapshot.states[0]
        assert isinstance(snapshot_entry, ArraysCache)
        assert snapshot_entry[0] is ssm[0]

    def test_plain_kv_entries_are_trimmed_not_snapshotted(self) -> None:
        kv = KVCache()
        keys = mx.zeros((1, 2, 6, 4))
        values = mx.zeros((1, 2, 6, 4))
        kv.update_and_fetch(keys, values)
        live: list[object] = [kv]

        snapshot = snapshot_ssm_states(live)
        assert snapshot.states[0] is None

        trim_cache(live, 2, snapshot)
        assert kv.offset == 4

    def test_mlx_vlm_arrays_cache_is_snapshotted_and_restored(self) -> None:
        """Native hybrid VLM caches need the same rollback as MLX-LM caches."""
        if VlmArraysCache is None:
            pytest.skip("mlx-vlm is not installed on this platform")
        ssm = VlmArraysCache(2)
        ssm[0] = mx.full((1, 4), 1.0)
        ssm[1] = mx.full((1, 4), 2.0)
        live: list[object] = [ssm]
        snapshot = snapshot_ssm_states(live)

        ssm[0] = mx.full((1, 4), 9.0)
        trim_cache(live, 1, snapshot)

        restored = live[0]
        assert isinstance(restored, VlmArraysCache)
        assert mx.allclose(restored[0], mx.full((1, 4), 1.0))
        assert mx.allclose(restored[1], mx.full((1, 4), 2.0))


class TestRotatingKVCacheSnapshot:
    def test_snapshot_is_a_real_copy(self) -> None:
        # RotatingKVCache writes into preallocated buffers in place, so it
        # must NOT share references with the snapshot.
        rotating = RotatingKVCache(max_size=8)
        keys = mx.ones((1, 2, 4, 4))
        values = mx.ones((1, 2, 4, 4))
        rotating.update_and_fetch(keys, values)
        live: list[object] = [rotating]

        snapshot = snapshot_ssm_states(live)

        # In-place mutation of the live buffers must not leak into the
        # snapshot.
        rotating.update_and_fetch(
            mx.full((1, 2, 1, 4), 7.0), mx.full((1, 2, 1, 4), 7.0)
        )

        trim_cache(live, 1, snapshot)
        restored = live[0]
        assert isinstance(restored, RotatingKVCache)
        assert restored.offset == 4
        restored_keys = restored.state[0]
        assert restored_keys is not None
        assert mx.allclose(restored_keys[..., :4, :], mx.ones((1, 2, 4, 4)))


class TestRotatingCacheReset:
    def test_snapshotless_trim_resets_rotating_cache_empty(self) -> None:
        """A reject without a snapshot must empty a rotating cache, not crash.

        The reset branch used to read the ArraysCache slot list on every
        non-KV entry; RotatingKVCache has no slot list, and going through
        its state setter raises on mlx-lm 0.32 (the setter dereferences
        keys.shape). The rotating reset writes the empty shape directly.
        """
        import mlx.core as mx
        from mlx_lm.models.cache import RotatingKVCache

        entry = RotatingKVCache(max_size=8, keep=0)
        keys = mx.ones((1, 1, 4, 2))
        entry.update_and_fetch(keys, keys)
        assert entry.offset == 4

        from skulk.worker.engines.mlx.cache import trim_cache

        trim_cache([entry], num_tokens=0, snapshot=None)

        assert entry.keys is None
        assert entry.values is None
        assert entry.offset == 0
        # Configuration survives the reset.
        assert entry.max_size == 8


class TestBoundedSsmSnapshots:
    def test_bound_ssm_snapshots_deduplicates_and_downsamples(self) -> None:
        assert _bound_ssm_snapshots(None) is None
        assert _bound_ssm_snapshots([]) is None

        # Duplicate token positions keep the latest snapshot.
        first = CacheSnapshot(states=[None], token_count=512)
        second = CacheSnapshot(states=[_arrays_cache([2.0])], token_count=512)
        deduped = _bound_ssm_snapshots([first, second])
        assert deduped is not None
        assert len(deduped) == 1
        assert deduped[0] is second

        # Long sequences are bounded to _MAX_SSM_SNAPSHOTS while keeping first & newest.
        many = [
            CacheSnapshot(states=[None], token_count=(i + 1) * 512) for i in range(40)
        ]
        bounded = _bound_ssm_snapshots(many)
        assert bounded is not None
        assert len(bounded) == _MAX_SSM_SNAPSHOTS
        assert bounded[0].token_count == 512
        assert bounded[-1].token_count == 40 * 512
        assert [s.token_count for s in bounded] == sorted(
            s.token_count for s in bounded
        )

    def test_kv_prefix_cache_bounds_stored_snapshots(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = KVPrefixCache(group=None)
        monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
        kv = KVCache()
        kv.update_and_fetch(mx.zeros((1, 1, 16, 4)), mx.zeros((1, 1, 16, 4)))
        ssm = _arrays_cache([1.0])
        many = [
            CacheSnapshot(states=[None, ssm], token_count=(i + 1) * 512)
            for i in range(30)
        ]
        store.add_kv_cache(
            mx.arange(16),
            [kv, ssm],
            ssm_snapshots=many,
        )
        assert store._snapshots[0] is not None
        assert len(store._snapshots[0]) == _MAX_SSM_SNAPSHOTS
        assert store._snapshots[0][-1].token_count == 30 * 512

    def test_single_node_ssm_prefill_records_512_token_checkpoints(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Hybrid SSM prompts under 4k tokens must still get intermediate snapshots."""
        from skulk.worker.engines.mlx.generator.generate import prefill

        step_lengths: list[int] = []

        class _HybridDummyModel:
            layers: list[object] = []

            def __call__(self, tokens: mx.array, cache: list[object]) -> mx.array:
                seq_len = int(tokens.shape[1])
                step_lengths.append(seq_len)
                kv = cache[0]
                ssm = cache[1]
                assert isinstance(kv, KVCache)
                assert isinstance(ssm, ArraysCache)
                kv.update_and_fetch(
                    mx.zeros((1, 1, seq_len, 4)), mx.zeros((1, 1, seq_len, 4))
                )
                ssm[0] = mx.full((1, 4), float(kv.offset))
                return mx.zeros((1, seq_len, 8))

        from mlx_lm.tokenizer_utils import TokenizerWrapper

        class _DummyDetokenizer:
            last_segment = ""

            def reset(self) -> None:
                pass

            def add_token(self, token: int) -> None:
                del token

            def finalize(self) -> None:
                pass

        class _DummyTokenizer(TokenizerWrapper):
            def __init__(self) -> None:
                self._eos_token_ids = set()
                self._detokenizer = _DummyDetokenizer()

        cache: list[object] = [KVCache(), _arrays_cache([0.0])]
        # 1200 tokens (< 4096): prefill processes 1199 tokens in 512 + 512 + 175
        # chunks and must record intermediate checkpoints at 512 and 1024 plus
        # the final 1199 checkpoint.
        prompt = mx.arange(1200, dtype=mx.int32)
        model = _HybridDummyModel()
        _, processed, snapshots = prefill(
            model=model,
            tokenizer=_DummyTokenizer(),
            sampler=lambda logits: mx.zeros((1,), dtype=mx.int32),
            prompt_tokens=prompt,
            cache=cache,
            group=None,
            on_prefill_progress=None,
            distributed_prompt_progress_callback=None,
        )
        assert processed == 1200
        assert step_lengths[:3] == [512, 512, 175]
        assert snapshots is not None
        assert [snap.token_count for snap in snapshots] == [0, 512, 1024, 1199]

        # Storing those snapshots in KVPrefixCache must give a 512-token prefix
        # hit when a follow-up prompt diverges at token 700 (previously 0 tokens
        # when prefill_step_size=4096 left no intermediate snapshots).
        store = KVPrefixCache(group=None)
        monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
        store.add_kv_cache(prompt, cache, ssm_snapshots=snapshots)
        followup = mx.concatenate([prompt[:700], mx.full((100,), 999, dtype=mx.int32)])
        restored, remaining, matched_index = store.get_kv_cache(model, followup)
        assert matched_index == 0
        assert restored is not None
        assert len(followup) - len(remaining) == 512
