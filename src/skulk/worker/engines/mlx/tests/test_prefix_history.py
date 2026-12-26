"""Do not retain a separate copy of every turn in a local text chat."""

from typing import cast

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from skulk.shared.types.mlx import Model
from skulk.worker.engines.mlx.cache import CacheSnapshot, KVPrefixCache
from skulk.worker.engines.mlx.vision import MediaRegion


def _kv(length: int) -> KVCache:
    layer = KVCache()
    data = mx.arange(length, dtype=mx.float32).reshape(1, 1, length, 1)
    layer.state = (data, -data, length)
    return layer


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> KVPrefixCache:
    cache = KVPrefixCache(None)
    monkeypatch.setattr(cache, "get_memory_used_percentage", lambda: 0.0)
    return cache


@pytest.mark.parametrize("reserved", [1, 2])
def test_history_replaces_only_its_own_parent(
    store: KVPrefixCache, reserved: int
) -> None:
    unrelated = mx.arange(300, 370)
    store.add_kv_cache(unrelated, [_kv(68)])
    store.add_kv_cache(mx.arange(60), [_kv(60 - reserved)])
    for length in (60, 91, 148, 148, 300):
        prompt = mx.arange(length)
        _, remaining, index = store.get_kv_cache(Model(), prompt)
        assert index == 1
        store.add_kv_cache(
            prompt,
            [_kv(length - reserved)],
            matched_index=index,
            restore_pos=length - len(remaining),
        )
        assert len(store.caches) == len(store.prompts) == 2
        assert store.prompts[0] is unrelated
        assert mx.array_equal(store.prompts[1], prompt)

    # A shorter retry can still read the first turn from the latest snapshot.
    branch, suffix, index = store.get_kv_cache(Model(), mx.arange(60))
    assert index == 1 and mx.array_equal(suffix, mx.array([59]))
    layer = branch[0]
    assert isinstance(layer, KVCache)
    assert mx.array_equal(layer.keys_and_values()[0].reshape(-1), mx.arange(59))
    last = store.caches[1]
    store.add_kv_cache(mx.arange(60), branch, matched_index=index, restore_pos=59)
    assert len(store.caches) == 2 and store.caches[1] is last
    # Trimming the retry must leave the later history usable.
    _, suffix, _ = store.get_kv_cache(Model(), mx.arange(330))
    assert mx.array_equal(suffix, mx.arange(300 - reserved, 330))


@pytest.mark.parametrize("split", [30, 78, 79])
def test_edit_keeps_both_branches(store: KVPrefixCache, split: int) -> None:
    """Even an edit to a token reserved for decoding is a different history."""
    original = mx.arange(80)
    store.add_kv_cache(original, [_kv(78)])
    changed = mx.concatenate([original[:split], mx.arange(100, 140)])
    _, suffix, index = store.get_kv_cache(Model(), changed)
    store.add_kv_cache(
        changed,
        [_kv(len(changed) - 2)],
        matched_index=index,
        restore_pos=len(changed) - len(suffix),
    )
    assert len(store.caches) == 2
    assert store.prompts[0] is original and store.prompts[1] is changed


@pytest.mark.parametrize("case", ["short", "missing", "stale", "subclass", "trimmed"])
def test_incomplete_coverage_appends(store: KVPrefixCache, case: str) -> None:
    class CustomCache(KVCache):
        pass

    store.add_kv_cache(mx.arange(80), [_kv(78), _kv(78)])
    layers = [_kv(98), _kv(98)]
    if case == "short":
        layers[1] = _kv(77)
    if case == "missing":
        layers.pop()
    if case == "subclass":
        layers[1] = CustomCache()
    store.add_kv_cache(
        mx.arange(100),
        layers,
        matched_index=1 if case == "stale" else 0,
        restore_pos=77 if case == "trimmed" else 78,
    )
    assert len(store.caches) == 2


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("kind", ["media", "snapshots"])
def test_special_metadata_stays_separate(
    store: KVPrefixCache, previous: bool, kind: str
) -> None:
    regions = [MediaRegion("image", 5, 15)] if kind == "media" else None
    snapshots = [CacheSnapshot([None], 78)] if kind == "snapshots" else None
    store.add_kv_cache(
        mx.arange(80),
        [_kv(78)],
        snapshots if previous else None,
        media_regions=regions if previous else None,
    )
    store.add_kv_cache(
        mx.arange(100),
        [_kv(98)],
        None if previous else snapshots,
        media_regions=None if previous else regions,
        matched_index=0,
        restore_pos=78,
    )
    assert len(store.caches) == 2


def test_no_local_replacement_for_group(monkeypatch: pytest.MonkeyPatch) -> None:
    store = KVPrefixCache(cast(mx.distributed.Group, object()))
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
    store.add_kv_cache(mx.arange(80), [_kv(78)])
    store.add_kv_cache(mx.arange(100), [_kv(98)], matched_index=0, restore_pos=78)
    assert len(store.caches) == 2


def test_eviction_precedes_replacement(
    store: KVPrefixCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.add_kv_cache(mx.arange(80), [_kv(78)])
    survivor = mx.arange(200, 250)
    store.add_kv_cache(survivor, [_kv(48)])
    pressure = iter([1.0, 0.0])
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: next(pressure))
    latest = mx.arange(100)
    store.add_kv_cache(latest, [_kv(98)], matched_index=0, restore_pos=78)
    assert len(store.prompts) == len(store.caches) == 2
    assert store.prompts[0] is survivor and store.prompts[1] is latest


def test_add_kv_cache_returns_reused_slot_index_and_enforces_exact_single_node_cap(
    store: KVPrefixCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse returns its own slot (not the last slot), and cap never retains cap + 1."""
    import skulk.worker.engines.mlx.cache as cache_mod

    conv_a = mx.arange(60)
    conv_b = mx.arange(500, 560)
    assert store.add_kv_cache(conv_a, [_kv(58)]) == 0
    assert store.add_kv_cache(conv_b, [_kv(58)]) == 1

    # A follow-up extending conversation A (index 0) reuses index 0, NOT index 1.
    conv_a_next = mx.arange(90)
    _, suffix, matched = store.get_kv_cache(Model(), conv_a_next)
    assert matched == 0
    saved = store.add_kv_cache(
        conv_a_next,
        [_kv(88)],
        matched_index=matched,
        restore_pos=len(conv_a_next) - len(suffix),
    )
    assert saved == 0
    assert store.prompts[1] is conv_b

    # Exact cap=1 on single-node retains only the newly added entry (never 2).
    monkeypatch.setattr(cache_mod, "_MAX_PREFIX_CACHE_ENTRIES", 1)
    conv_c = mx.arange(900, 960)
    idx_c = store.add_kv_cache(conv_c, [_kv(58)])
    assert idx_c == 0
    assert len(store.caches) == 1
    assert store.prompts[0] is conv_c

    # Distributed group ignores the node-local entry cap so ranks cannot diverge.
    dist_store = KVPrefixCache(cast(mx.distributed.Group, object()))
    monkeypatch.setattr(dist_store, "get_memory_used_percentage", lambda: 0.0)
    dist_store.add_kv_cache(mx.arange(40), [_kv(38)])
    dist_store.add_kv_cache(mx.arange(200, 240), [_kv(38)])
    assert len(dist_store.caches) == 2


def test_unprotected_eviction_clears_single_entry_and_update_returns_shifted_index(
    store: KVPrefixCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unprotected memory eviction empties a 1-entry cache; update returns shifted index."""
    # 1. Single-entry cache under sustained memory pressure must evict cleanly (no ValueError).
    store.add_kv_cache(mx.arange(50), [_kv(48)])
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 1.0)
    assert store._evict_if_needed() is None  # pyright: ignore[reportPrivateUsage]
    assert len(store.caches) == 0

    # 2. update_kv_cache evicting an earlier slot returns the post-eviction shifted index.
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
    store.add_kv_cache(mx.arange(50), [_kv(48)])
    store.add_kv_cache(mx.arange(200, 260), [_kv(58)])
    pressure = iter([1.0, 0.0])
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: next(pressure))
    grown = mx.arange(200, 280)
    shifted = store.update_kv_cache(1, grown, [_kv(78)], None, restore_pos=58)
    assert shifted == 0
    assert len(store.prompts) == 1
    assert store.prompts[0] is grown
