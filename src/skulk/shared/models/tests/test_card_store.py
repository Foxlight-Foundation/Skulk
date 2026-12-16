"""Tests for disk-backed, bounded-RAM CompactModelCardMap."""

from __future__ import annotations

import base64
import tracemalloc
from typing import final

import pytest

from skulk.shared.models.card_store import CompactModelCardMap
from skulk.shared.types.common import ModelId
from skulk.utils.pydantic_ext import FrozenModel


@final
class _StubCard(FrozenModel):
    model_id: ModelId
    registry_card_id: str | None = None
    is_custom: bool = False
    artifact_repository: ModelId
    payload: str = "x" * 2048


def _card(
    idx: int,
    *,
    is_custom: bool = False,
    with_registry_id: bool = True,
    repo: str | None = None,
) -> _StubCard:
    cid = (
        "card_"
        + base64.b32encode(idx.to_bytes(32, "big")).decode().lower().rstrip("=")[:52]
        if with_registry_id
        else None
    )
    return _StubCard(
        model_id=ModelId(f"org/model-{idx:05d}"),
        registry_card_id=cid,
        is_custom=is_custom,
        artifact_repository=ModelId(repo or f"org/repo-{idx % 10}"),
    )


def _new_store(lru_maxsize: int = 16) -> CompactModelCardMap[_StubCard]:
    return CompactModelCardMap(
        _StubCard.model_validate_json,
        lru_maxsize=lru_maxsize,
    )


def test_compact_card_map_mutable_mapping_and_lru_bound() -> None:
    store = _new_store(lru_maxsize=8)
    try:
        for i in range(40):
            c = _card(i)
            store[c.model_id] = c
        assert len(store) == 40
        assert store.lru_size == 8
        assert ModelId("org/model-00000") in store
        assert ModelId("org/missing") not in store

        # Reading a cold key hydrates it and keeps LRU bounded.
        cold = store[ModelId("org/model-00000")]
        assert cold == _card(0)
        assert store.lru_size == 8

        # Deletion removes from both SQLite and LRU.
        del store[ModelId("org/model-00000")]
        assert ModelId("org/model-00000") not in store
        assert len(store) == 39
        with pytest.raises(KeyError):
            _ = store[ModelId("org/model-00000")]
        with pytest.raises(KeyError):
            del store[ModelId("org/model-00000")]

        # Snapshot hydrates all without polluting LRU beyond its cap.
        snap = store.values_snapshot()
        assert len(snap) == 39
        assert store.lru_size <= 8

        store.clear()
        assert len(store) == 0
        assert store.lru_size == 0
    finally:
        store.close()


def test_compact_card_map_bulk_copy_delete_and_indexed_lookups() -> None:
    staged = _new_store(lru_maxsize=0)
    target = _new_store(lru_maxsize=16)
    try:
        custom = _card(1, is_custom=True, with_registry_id=False, repo="org/custom")
        installed_no_reg = _card(
            2, is_custom=False, with_registry_id=False, repo="org/local"
        )
        target[custom.model_id] = custom
        target[installed_no_reg.model_id] = installed_no_reg

        n = staged.bulk_put_cold((_card(i) for i in range(1, 25)), clear_first=True)
        assert n == 24
        assert staged.lru_size == 0

        # Copying with preserve_custom keeps the custom override for model-00001.
        copied = target.copy_blobs_from(staged, preserve_custom=True)
        assert copied == 23
        assert target[custom.model_id].is_custom is True
        assert target[ModelId("org/model-00005")].is_custom is False

        # O(1) indexed lookups by registry_card_id and artifact_repository.
        c7 = _card(7)
        assert c7.registry_card_id is not None
        assert target.get_by_registry_card_id(c7.registry_card_id) == c7
        assert target.get_by_registry_card_id("card_" + "a" * 52) is None

        repo3 = target.find_by_artifact_repository(ModelId("org/repo-3"))
        assert {c.model_id for c in repo3} == {
            ModelId("org/model-00003"),
            ModelId("org/model-00013"),
            ModelId("org/model-00023"),
        }

        # delete_non_custom(registry_only=True) preserves custom and non-registry cards.
        target[installed_no_reg.model_id] = installed_no_reg
        target.delete_non_custom(registry_only=True)
        assert custom.model_id in target
        assert installed_no_reg.model_id in target
        assert ModelId("org/model-00005") not in target

        # delete_non_custom(registry_only=False) removes non-custom local cards too.
        target.delete_non_custom(registry_only=False)
        assert list(target) == [custom.model_id]
    finally:
        staged.close()
        target.close()


def test_compact_card_map_stays_bounded_ram_at_scale() -> None:
    """Ingesting, copying, and scanning 2,000 cards stays strictly O(1) in RAM."""
    staged = _new_store(lru_maxsize=0)
    store = _new_store(lru_maxsize=32)
    try:
        tracemalloc.start()
        n = staged.bulk_put_cold((_card(i) for i in range(2000)), clear_first=True)
        copied = store.copy_blobs_from(staged, clear_first=True, batch_size=128)
        scanned = 0
        for batch in store.iter_batches(batch_size=64):
            assert len(batch) <= 64
            scanned += len(batch)
        cur_bytes, _peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert n == 2000
        assert copied == 2000
        assert scanned == 2000
        assert len(store) == 2000
        assert store.lru_size == 0
        # 2,000 cards x 2 KB payload = >4 MB raw, yet retained Python heap is <1 MB.
        assert cur_bytes < 1024 * 1024
        # Cold lookup still returns exact card.
        assert store[ModelId("org/model-01999")] == _card(1999)
        assert store.lru_size == 1
    finally:
        staged.close()
        store.close()


def test_batched_iteration_stays_consistent_across_concurrent_refresh() -> None:
    """Mid-traversal refresh swaps to a new generation without tearing active readers."""
    store = _new_store(lru_maxsize=8)
    staged1 = _new_store(lru_maxsize=0)
    staged2 = _new_store(lru_maxsize=0)
    try:
        a, b, c, d = _card(1), _card(2), _card(3), _card(4)
        staged1.bulk_put_cold([a, b, c, d], clear_first=True)
        store.copy_blobs_from(staged1, replace_non_custom=True, preserve_custom=True)

        it = store.iter_batches(batch_size=2)
        first_batch = next(it)
        assert [card.model_id for card in first_batch] == [a.model_id, b.model_id]

        # Concurrent refresh replaces non-custom catalog in reversed order [c, d, a, b].
        staged2.bulk_put_cold([c, d, a, b], clear_first=True)
        store.copy_blobs_from(staged2, replace_non_custom=True, preserve_custom=True)

        # Active reader finishes its pinned generation cleanly: [c, d] (no duplicates or skips).
        second_batch = next(it)
        assert [card.model_id for card in second_batch] == [c.model_id, d.model_id]
        assert list(it) == []

        # New reader observes the new generation atomically: [c, d, a, b].
        assert [card.model_id for card in store.values_snapshot()] == [
            c.model_id,
            d.model_id,
            a.model_id,
            b.model_id,
        ]
    finally:
        staged1.close()
        staged2.close()
        store.close()
