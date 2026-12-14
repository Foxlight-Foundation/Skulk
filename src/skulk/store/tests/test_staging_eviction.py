"""Tests for staging-cache recency and free-space enforcement.

Not-in-use staged models are retained newest-first up to the grace budget,
while pre-download capacity pressure may evict the oldest retained copies.
The grace budget keeps node crashes, restarts, and repeated place/delete
cycles from re-paying the staging copy every time.
"""

import os
import time
from pathlib import Path

import pytest

from skulk.shared.models.model_cards import ModelId
from skulk.store.staging_eviction import (
    LAST_USED_MARKER_FILENAME,
    MINIMUM_STAGING_FREE_DISK_BYTES,
    StagedModelInfo,
    enforce_staging_budget,
    list_staged_models,
    model_id_from_staging_directory_name,
    staged_model_size_bytes,
    touch_last_used,
)

_GIB = 1024**3


def _stage_model(
    root: Path, model_id: str, size_bytes: int, last_used_age_seconds: float
) -> Path:
    directory = root / model_id.replace("/", "--")
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"\0" * size_bytes)
    marker = directory / LAST_USED_MARKER_FILENAME
    marker.touch()
    stamp = time.time() - last_used_age_seconds
    os.utime(marker, (stamp, stamp))
    return directory


def test_directory_name_round_trip() -> None:
    assert (
        model_id_from_staging_directory_name("mlx-community--Qwen3.5-9B-MLX-4bit")
        == "mlx-community/Qwen3.5-9B-MLX-4bit"
    )


def test_budget_retains_newest_and_evicts_oldest(tmp_path: Path) -> None:
    _stage_model(tmp_path, "org/newest", size_bytes=100, last_used_age_seconds=10)
    _stage_model(tmp_path, "org/middle", size_bytes=100, last_used_age_seconds=100)
    _stage_model(tmp_path, "org/oldest", size_bytes=100, last_used_age_seconds=1000)

    report = enforce_staging_budget(tmp_path, keep_recent_bytes=250)

    assert report.evicted_model_ids == ["org/oldest"]
    assert report.retained_candidate_bytes == 200
    assert (tmp_path / "org--newest").exists()
    assert (tmp_path / "org--middle").exists()
    assert not (tmp_path / "org--oldest").exists()


def test_zero_budget_is_strict_eviction(tmp_path: Path) -> None:
    _stage_model(tmp_path, "org/a", size_bytes=10, last_used_age_seconds=10)
    _stage_model(tmp_path, "org/b", size_bytes=10, last_used_age_seconds=20)

    report = enforce_staging_budget(tmp_path, keep_recent_bytes=0)

    assert sorted(report.evicted_model_ids) == ["org/a", "org/b"]
    assert list(tmp_path.iterdir()) == []


def test_eviction_unregisters_deleted_installed_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_directory = _stage_model(
        tmp_path, "org/model", size_bytes=10, last_used_age_seconds=10
    )
    installed_model = StagedModelInfo(
        model_id="org/model",
        directory=str(model_directory),
        size_bytes=10,
        last_used_epoch_seconds=time.time() - 10,
        installed_identity="local_test",
    )
    unregistered: list[str] = []

    def _staged_models(
        _root: Path,
        _in_use: frozenset[str] = frozenset(),
    ) -> list[StagedModelInfo]:
        return [installed_model]

    def _unregister(model_id: ModelId) -> None:
        unregistered.append(str(model_id))

    monkeypatch.setattr(
        "skulk.store.staging_eviction.list_staged_models",
        _staged_models,
    )
    monkeypatch.setattr(
        "skulk.store.staging_eviction.unregister_installed_card_record",
        _unregister,
    )

    enforce_staging_budget(tmp_path, keep_recent_bytes=0)

    assert unregistered == ["org/model"]


def test_unresolved_eviction_preserves_installed_truth_from_other_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrelated unassociated directory cannot clear a resolved alias."""

    _stage_model(tmp_path, "org/model", size_bytes=10, last_used_age_seconds=10)
    unregistered: list[str] = []

    def _unregister(model_id: ModelId) -> None:
        unregistered.append(str(model_id))

    monkeypatch.setattr(
        "skulk.store.staging_eviction.unregister_installed_card_record",
        _unregister,
    )

    enforce_staging_budget(tmp_path, keep_recent_bytes=0)

    assert unregistered == []


def test_companion_eviction_unregisters_only_companion_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evicting a sidecar cannot discard its surviving base-card truth."""

    companion = _stage_model(
        tmp_path,
        "org/model-mtp",
        size_bytes=10,
        last_used_age_seconds=10,
    )
    staged_companion = StagedModelInfo(
        model_id="org/model-mtp",
        directory=str(companion),
        size_bytes=10,
        last_used_epoch_seconds=time.time() - 10,
        installed_identity="local_companion_test",
        artifact_role="mtp_sidecar",
        owner_model_id="org/model",
    )
    unregistered: list[str] = []

    def _staged_models(
        _root: Path,
        _in_use: frozenset[str] = frozenset(),
    ) -> list[StagedModelInfo]:
        return [staged_companion]

    def _unregister(model_id: ModelId) -> None:
        unregistered.append(str(model_id))

    monkeypatch.setattr(
        "skulk.store.staging_eviction.list_staged_models",
        _staged_models,
    )
    monkeypatch.setattr(
        "skulk.store.staging_eviction.unregister_installed_card_record",
        _unregister,
    )

    enforce_staging_budget(tmp_path, keep_recent_bytes=0)

    assert unregistered == ["org/model-mtp"]


def test_in_use_models_are_never_evicted(tmp_path: Path) -> None:
    """The crash-recovery and live-runner cases: in-use models survive a
    zero budget, including companions named only by the card."""
    _stage_model(tmp_path, "org/base", size_bytes=10, last_used_age_seconds=10)
    _stage_model(tmp_path, "FoxlightAI/base-mtp", size_bytes=5, last_used_age_seconds=10)
    _stage_model(tmp_path, "org/idle", size_bytes=10, last_used_age_seconds=10)

    report = enforce_staging_budget(
        tmp_path,
        keep_recent_bytes=0,
        in_use_model_ids=frozenset({"org/base", "FoxlightAI/base-mtp"}),
    )

    assert report.evicted_model_ids == ["org/idle"]
    assert (tmp_path / "org--base").exists()
    assert (tmp_path / "FoxlightAI--base-mtp").exists()


def test_recently_used_models_survive_whatever_their_size(tmp_path: Path) -> None:
    """The startup case: a model used within the window is kept even when it
    alone exceeds the budget, while older models still compete for it."""
    _stage_model(tmp_path, "org/serving", size_bytes=300, last_used_age_seconds=60)
    _stage_model(tmp_path, "org/recent-idle", size_bytes=50, last_used_age_seconds=3000)
    _stage_model(tmp_path, "org/old-idle", size_bytes=50, last_used_age_seconds=9000)

    report = enforce_staging_budget(
        tmp_path,
        keep_recent_bytes=60,
        protect_used_since=time.time() - 1800,
    )

    assert report.evicted_model_ids == ["org/old-idle"]
    assert report.retained_candidate_bytes == 50
    assert (tmp_path / "org--serving").exists()
    assert (tmp_path / "org--recent-idle").exists()


def test_touch_last_used_refreshes_lru_position(tmp_path: Path) -> None:
    """A model staged long ago but used just now must sort newest.

    The genuinely OLD model (age 1000s) sorts behind the newer one until
    touched — so a broken touch_last_used cannot pass this test."""
    old_dir = _stage_model(
        tmp_path, "org/stale", size_bytes=10, last_used_age_seconds=1000
    )
    _stage_model(tmp_path, "org/fresh", size_bytes=10, last_used_age_seconds=10)

    staged_before = list_staged_models(tmp_path)
    assert [info.model_id for info in staged_before] == ["org/fresh", "org/stale"]

    touch_last_used(old_dir)
    staged = list_staged_models(tmp_path)

    assert [info.model_id for info in staged] == ["org/stale", "org/fresh"]


def test_staged_model_size_walks_only_requested_directory(tmp_path: Path) -> None:
    _stage_model(tmp_path, "org/requested", size_bytes=17, last_used_age_seconds=10)
    _stage_model(tmp_path, "org/unrelated", size_bytes=29, last_used_age_seconds=10)

    assert staged_model_size_bytes(tmp_path, "org/requested") == 17
    assert staged_model_size_bytes(tmp_path, "org/missing") == 0


def test_missing_staging_root_is_empty(tmp_path: Path) -> None:
    assert list_staged_models(tmp_path / "does-not-exist") == []
    report = enforce_staging_budget(tmp_path / "does-not-exist", keep_recent_bytes=0)
    assert report.evicted_model_ids == []


def test_budget_counts_only_candidates_not_in_use_bytes(tmp_path: Path) -> None:
    """In-use models must not consume the grace budget — a giant live model
    would otherwise force-evict every idle candidate."""
    _stage_model(tmp_path, "org/live-giant", size_bytes=1000, last_used_age_seconds=5)
    _stage_model(tmp_path, "org/idle-small", size_bytes=50, last_used_age_seconds=50)

    report = enforce_staging_budget(
        tmp_path,
        keep_recent_bytes=100,
        in_use_model_ids=frozenset({"org/live-giant"}),
    )

    assert report.evicted_model_ids == []
    assert report.retained_candidate_bytes == 50


def test_free_space_pressure_overrides_warm_cache_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model launch reclaims the oldest idle cache even below the grace budget."""
    _stage_model(tmp_path, "org/newest", size_bytes=40, last_used_age_seconds=10)
    _stage_model(tmp_path, "org/middle", size_bytes=40, last_used_age_seconds=100)
    _stage_model(tmp_path, "org/oldest", size_bytes=40, last_used_age_seconds=1000)

    def _free_bytes(_path: Path) -> int:
        reclaimed = sum(
            40
            for model_id in ("org--newest", "org--middle", "org--oldest")
            if not (tmp_path / model_id).exists()
        )
        return 50 + reclaimed

    monkeypatch.setattr(
        "skulk.store.staging_eviction._filesystem_free_bytes", _free_bytes
    )

    report = enforce_staging_budget(
        tmp_path,
        keep_recent_bytes=200,
        required_free_bytes=120,
    )

    assert report.evicted_model_ids == ["org/oldest", "org/middle"]
    assert report.free_bytes_before == 50
    assert report.free_bytes_after == 130
    assert report.capacity_satisfied
    assert report.retained_candidate_bytes == 40
    assert (tmp_path / "org--newest").exists()


def test_pressure_only_pass_does_not_apply_recency_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Download preflight preserves a healthy warm cache despite a zero budget."""
    _stage_model(tmp_path, "org/idle", size_bytes=40, last_used_age_seconds=100)

    def _free_bytes(_path: Path) -> int:
        return 1_000

    monkeypatch.setattr(
        "skulk.store.staging_eviction._filesystem_free_bytes",
        _free_bytes,
    )

    report = enforce_staging_budget(
        tmp_path,
        keep_recent_bytes=0,
        required_free_bytes=100,
        enforce_recent_budget=False,
    )

    assert report.evicted_model_ids == []
    assert report.capacity_satisfied
    assert (tmp_path / "org--idle").exists()


def test_satisfied_pressure_pass_skips_staging_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Healthy capacity admission does not recursively size the warm cache."""

    def _ample_free_bytes(_path: Path) -> int:
        return 1_000

    monkeypatch.setattr(
        "skulk.store.staging_eviction._filesystem_free_bytes",
        _ample_free_bytes,
    )

    def _unexpected_inventory(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("capacity-only healthy path must not inventory staging")

    monkeypatch.setattr(
        "skulk.store.staging_eviction.list_staged_models",
        _unexpected_inventory,
    )

    report = enforce_staging_budget(
        tmp_path,
        keep_recent_bytes=0,
        required_free_bytes=100,
        enforce_recent_budget=False,
    )

    assert report.capacity_satisfied
    assert report.free_bytes_before == 1_000
    assert report.free_bytes_after == 1_000


def test_pressure_never_evicts_protected_model_and_reports_shortfall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage_model(tmp_path, "org/incoming", size_bytes=40, last_used_age_seconds=1000)
    _stage_model(tmp_path, "org/idle", size_bytes=10, last_used_age_seconds=100)

    def _free_bytes(_path: Path) -> int:
        reclaimed = 10 if not (tmp_path / "org--idle").exists() else 0
        return 5 + reclaimed

    monkeypatch.setattr(
        "skulk.store.staging_eviction._filesystem_free_bytes", _free_bytes
    )

    report = enforce_staging_budget(
        tmp_path,
        keep_recent_bytes=100,
        in_use_model_ids=frozenset({"org/incoming"}),
        required_free_bytes=100,
        enforce_recent_budget=False,
    )

    assert report.evicted_model_ids == ["org/idle"]
    assert not report.capacity_satisfied
    assert report.free_bytes_after == 15
    assert (tmp_path / "org--incoming").exists()


def test_staging_preserves_ten_gib_operating_system_reserve() -> None:
    assert MINIMUM_STAGING_FREE_DISK_BYTES == 10 * _GIB


def test_store_host_direct_load_is_never_evicted(tmp_path: Path) -> None:
    """SEV-5 guard (codex, #215): a store host whose node_cache_path IS the
    canonical store directory must never run eviction there — the budget
    pass would delete the cluster's only copy of every model beyond it.
    Exercised at the worker layer via the path-equality guard; this test
    pins the comparison semantics it relies on (expanduser + resolve)."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    alias = tmp_path / "alias" / ".." / "store"
    (tmp_path / "alias").mkdir()

    assert store_dir.resolve() == alias.resolve()


def _mark_as_store(root: Path) -> None:
    (root / "registry.json").write_text('{"schema_version": 1, "entries": {}}')


def test_a_store_used_as_staging_is_never_evicted(tmp_path: Path) -> None:
    """A staging root that is a model store evicts nothing, even over budget.

    A node that is not the store host can point its staging folder at a shared
    store mount; it has no local store root to compare against, so the store's
    own index is what keeps its canonical copies.
    """
    store = tmp_path / "store"
    store.mkdir()
    _mark_as_store(store)
    _stage_model(store, "org/old", size_bytes=100, last_used_age_seconds=1000)

    report = enforce_staging_budget(store, keep_recent_bytes=0)

    assert report.evicted_model_ids == []
    assert (store / "org--old" / "model.safetensors").exists()


def test_capacity_pressure_on_a_store_fails_instead_of_evicting(
    tmp_path: Path,
) -> None:
    """A capacity request on a store reports the shortfall and evicts nothing."""
    store = tmp_path / "store"
    store.mkdir()
    _mark_as_store(store)
    _stage_model(store, "org/old", size_bytes=100, last_used_age_seconds=1000)

    report = enforce_staging_budget(
        store,
        keep_recent_bytes=0,
        required_free_bytes=2**62,
        enforce_recent_budget=False,
    )

    assert not report.capacity_satisfied
    assert report.evicted_model_ids == []
    assert (store / "org--old" / "model.safetensors").exists()


def test_a_staged_folder_holding_a_store_is_skipped(tmp_path: Path) -> None:
    """An ordinary copy is evicted; a folder with a store inside it is kept."""
    ordinary = _stage_model(
        tmp_path, "org/ordinary", size_bytes=100, last_used_age_seconds=1000
    )
    holder = _stage_model(
        tmp_path, "org/holder", size_bytes=100, last_used_age_seconds=2000
    )
    nested_store = holder / "mirror"
    nested_store.mkdir()
    _mark_as_store(nested_store)

    report = enforce_staging_budget(tmp_path, keep_recent_bytes=0)

    assert report.evicted_model_ids == ["org/ordinary"]
    assert not ordinary.exists()
    assert (nested_store / "registry.json").is_file()
