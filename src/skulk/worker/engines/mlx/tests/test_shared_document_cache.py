"""Independent text branches can share stored KV without sharing live writes."""

from typing import cast

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from skulk.shared.types.mlx import Model
from skulk.worker.engines.mlx.cache import (
    CacheSnapshot,
    KVPrefixCache,
    _SharedKV,  # pyright: ignore[reportPrivateUsage] - inspect physical sharing
)
from skulk.worker.engines.mlx.vision import MediaRegion


def _prompt(start: int, common: int = 300, extra: int = 42) -> mx.array:
    return mx.concatenate([mx.arange(common), mx.arange(start, start + extra)])


def _layer(prompt: mx.array, heads: int = 1, missing: int = 2) -> KVCache:
    layer = KVCache()
    tokens = prompt[: len(prompt) - missing].astype(mx.float32)
    shape = (1, heads, len(tokens), 2)
    keys = mx.array(mx.broadcast_to(tokens[None, None, :, None], shape))
    layer.state = (keys, -keys[..., :1], len(tokens))
    return layer


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> KVPrefixCache:
    prefixes = KVPrefixCache(None)
    monkeypatch.setattr(prefixes, "get_memory_used_percentage", lambda: 0.0)
    return prefixes


def _check(store: KVPrefixCache, prompt: mx.array, index: int, missing: int) -> None:
    layers, suffix, matched = store.get_kv_cache(Model(), prompt)
    assert matched == index and mx.array_equal(suffix, prompt[-missing:])
    for layer in layers:
        assert type(layer) is KVCache
        keys, values = layer.keys_and_values()
        expected = prompt[:-missing][None, None, :, None]
        assert mx.array_equal(keys, mx.broadcast_to(expected, keys.shape))
        assert mx.array_equal(values, mx.broadcast_to(-expected, values.shape))
        # Editing a restored cache must never mutate the base or saved suffix.
        keys[..., 0, :] = -100
        values[..., -1, :] = 200
        mx.eval(keys, values)


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("missing", [1, 2])
def test_branches_share_base_and_replay_only_uncomputed_tokens(
    store: KVPrefixCache, heads: int, missing: int
) -> None:
    first = _prompt(500)
    second = _prompt(600)
    store.add_kv_cache(first, [_layer(first, heads, missing)])
    store.add_kv_cache(
        second, [_layer(second, heads, missing)], matched_index=0, restore_pos=300
    )
    base, branch = store.caches[0][0], store.caches[1][0]
    assert type(base) is KVCache and isinstance(branch, _SharedKV)
    assert branch.keys is base.state[0] and branch.values is base.state[1]
    assert branch.tail_keys.shape[2] == branch.tail_values.shape[2] == 42 - missing
    for _ in range(2):
        _check(store, second, 1, missing)
        _check(store, first, 0, missing)
    # A retry uses the saved branch, including its shorter physical offset.
    saved = store.caches[1]
    store.add_kv_cache(
        second,
        [_layer(second, heads, missing)],
        matched_index=1,
        restore_pos=len(second) - missing,
    )
    assert len(store.caches) == 2 and store.caches[1] is saved


def test_nested_branch_is_flat_and_survives_parent_eviction(
    store: KVPrefixCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = _prompt(500), _prompt(600)
    c = mx.concatenate([b[:320], mx.arange(800, 850)])
    store.add_kv_cache(a, [_layer(a)])
    store.add_kv_cache(b, [_layer(b)], matched_index=0, restore_pos=300)
    store.add_kv_cache(c, [_layer(c)], matched_index=1, restore_pos=320)
    root = store.caches[0][0]
    branch = store.caches[2][0]
    assert type(root) is KVCache and isinstance(branch, _SharedKV)
    assert branch.keys is root.state[0] and branch.shared == 300
    assert branch.tail_keys.shape[2] == 68
    _check(store, c, 2, 2)
    # Force eviction of both earlier entries before admitting unrelated text.
    pressure = iter([1.0, 1.0, 0.0])
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: next(pressure))
    other = mx.arange(4000, 4050)
    store.add_kv_cache(other, [_layer(other)])
    assert len(store.caches) == 2
    _check(store, c, 0, 2)
    store.clear()
    assert not store.caches and not store.prompts


def test_extending_and_trimming_a_shared_branch(store: KVPrefixCache) -> None:
    first, second = _prompt(500), _prompt(600)
    extended = mx.concatenate([second, mx.arange(700, 800)])
    store.add_kv_cache(first, [_layer(first)])
    store.add_kv_cache(second, [_layer(second)], matched_index=0, restore_pos=300)
    store.add_kv_cache(extended, [_layer(extended)], matched_index=1, restore_pos=340)
    assert len(store.caches) == 2 and isinstance(store.caches[1][0], _SharedKV)
    _check(store, second, 1, 1)
    _check(store, extended, 1, 2)
    _check(store, first, 0, 2)


@pytest.mark.parametrize("changed", ["keys", "values"])
def test_different_computed_values_keep_all_layers_independent(
    store: KVPrefixCache, changed: str
) -> None:
    a, b = _prompt(500), _prompt(600)
    store.add_kv_cache(a, [_layer(a), _layer(a)])
    last = _layer(b)
    keys, values, offset = last.state
    assert keys is not None and values is not None
    if changed == "keys":
        keys = keys + 1
    else:
        values = values - 1
    last.state = (keys, values, offset)
    store.add_kv_cache(b, [_layer(b), last], matched_index=0, restore_pos=300)
    assert all(type(layer) is KVCache for layer in store.caches[1])
    restored, _, _ = store.get_kv_cache(Model(), b)
    assert isinstance(restored[1], KVCache)
    actual_k, actual_v = restored[1].keys_and_values()
    assert mx.array_equal(actual_k, keys) and mx.array_equal(actual_v, values)


@pytest.mark.parametrize(
    "scenario", ["small", "large", "group", "media", "ssm", "custom"]
)
def test_unsupported_or_low_benefit_cases_stay_plain(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Custom(KVCache):
        pass

    group = cast(mx.distributed.Group, object()) if scenario == "group" else None
    store = KVPrefixCache(group)
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
    common = 255 if scenario == "small" else 300
    first = _prompt(500, common, 800 if scenario == "large" else 42)
    second = _prompt(1500, common)
    store.add_kv_cache(first, [_layer(first)])
    child = _layer(second)
    if scenario == "custom":
        custom = Custom()
        custom.state = child.state
        child = custom
    store.add_kv_cache(
        second,
        [child],
        [CacheSnapshot([None], 20)] if scenario == "ssm" else None,
        [MediaRegion("x", 20, 30)] if scenario == "media" else None,
        matched_index=0,
        restore_pos=common,
    )
    assert isinstance(store.caches[1][0], KVCache)
