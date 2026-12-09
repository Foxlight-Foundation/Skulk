"""Per-model engine options storage, bounds, control-plane events and failover carryover (OP2, AC10)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from pydantic import JsonValue, ValidationError

from skulk.engines import options_record
from skulk.engines.options_record import (
    ModelEngineOptionsRecorder,
    options_are_writable,
    read_model_engine_options,
    write_model_engine_options,
)
from skulk.shared.apply import apply
from skulk.shared.session_carryover import seed_state_for_new_session
from skulk.shared.types.commands import SetModelEngineOptions
from skulk.shared.types.common import ModelId
from skulk.shared.types.engine_options import (
    MAX_ENGINE_OPTIONS_BYTES,
    model_engine_options_for_backend,
)
from skulk.shared.types.events import IndexedEvent, ModelEngineOptionsSet
from skulk.shared.types.state import State

MODEL = ModelId("org/qwen3-custom")


def _caught_up(
    options: dict[ModelId, dict[str, dict[str, JsonValue]]],
) -> State:
    return State(model_engine_options=options, last_event_applied_idx=0)


def test_no_file_reads_as_nothing_saved(tmp_path: Path) -> None:
    assert read_model_engine_options(tmp_path / "options.json") is None


def test_saved_options_round_trip_atomically(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "options.json"
    saved: dict[ModelId, dict[str, dict[str, JsonValue]]] = {
        MODEL: {
            "strata": {"expert_cache": 64},
            "strata-rocm": {"expert_cache": 128},
        }
    }

    write_model_engine_options(path, saved)

    assert read_model_engine_options(path) == saved
    assert not list(path.parent.glob(".*.tmp"))


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"formatVersion": 2, "options": {}}',
        '{"formatVersion": 1, "options": {"org/m": {"Bad Key": {"x": 1}}}}',
        '{"formatVersion": 1, "options": {"org/m": {"strata": {}}}}',
        '{"formatVersion": 1, "options": {"org/m": {}}}',
        '{"formatVersion": 1, "options": {}, "extra": true}',
    ],
)
def test_damaged_or_malformed_options_file_is_ignored(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "options.json"
    path.write_text(content, encoding="utf-8")

    assert read_model_engine_options(path) is None


def test_options_command_enforces_key_depth_and_size_bounds() -> None:
    valid = SetModelEngineOptions(
        model_id=MODEL,
        backend_key="strata-rocm",
        engine_options={"expert_cache": 64},
    )
    assert valid.engine_options == {"expert_cache": 64}

    with pytest.raises(ValidationError):
        SetModelEngineOptions(
            model_id=MODEL,
            backend_key="Invalid Key!",
            engine_options={"expert_cache": 64},
        )

    # Nesting depth > 4 is refused where the command is built.
    too_deep: dict[str, JsonValue] = {"a": {"b": {"c": {"d": {"e": 1}}}}}
    with pytest.raises(ValidationError, match="nesting depth"):
        SetModelEngineOptions(
            model_id=MODEL,
            backend_key="strata",
            engine_options=too_deep,
        )

    # Canonical payload > 16 KiB is refused where the command is built.
    oversized: dict[str, JsonValue] = {"blob": "x" * (MAX_ENGINE_OPTIONS_BYTES + 1)}
    with pytest.raises(ValidationError, match="canonical bytes"):
        SetModelEngineOptions(
            model_id=MODEL,
            backend_key="strata",
            engine_options=oversized,
        )


def test_apply_and_failover_carryover_preserve_model_engine_options() -> None:
    state = State()
    set_event = IndexedEvent(
        idx=0,
        event=ModelEngineOptionsSet(
            model_id=MODEL,
            backend_key="strata",
            engine_options={"expert_cache": 32},
        ),
    )
    state = apply(state, set_event)
    assert state.model_engine_options == {MODEL: {"strata": {"expert_cache": 32}}}

    # Lane-specific options overlay bare engine options cleanly.
    lane_event = IndexedEvent(
        idx=1,
        event=ModelEngineOptionsSet(
            model_id=MODEL,
            backend_key="strata-rocm",
            engine_options={"expert_cache": 96},
        ),
    )
    state = apply(state, lane_event)
    assert model_engine_options_for_backend(
        state.model_engine_options, MODEL, "strata-rocm"
    ) == {"expert_cache": 96}
    assert model_engine_options_for_backend(
        state.model_engine_options, MODEL, "strata-cuda"
    ) == {"expert_cache": 32}

    # Session carryover preserves per-model engine options across master failover.
    carried = seed_state_for_new_session(state)
    assert carried.model_engine_options == state.model_engine_options

    # Clearing removes only the named backend key, then drops empty models.
    state = apply(
        state,
        IndexedEvent(
            idx=2,
            event=ModelEngineOptionsSet(
                model_id=MODEL, backend_key="strata-rocm", engine_options=None
            ),
        ),
    )
    assert state.model_engine_options == {MODEL: {"strata": {"expert_cache": 32}}}

    state = apply(
        state,
        IndexedEvent(
            idx=3,
            event=ModelEngineOptionsSet(
                model_id=MODEL, backend_key="strata", engine_options=None
            ),
        ),
    )
    assert state.model_engine_options == {}


async def test_options_recorder_follows_caught_up_state_and_guards_empty_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not options_are_writable(None)
    assert not options_are_writable(State())
    assert options_are_writable(State(last_event_applied_idx=0))

    path = tmp_path / "model-engine-options.json"
    saved_map: dict[ModelId, dict[str, dict[str, JsonValue]]] = {
        MODEL: {"strata": {"expert_cache": 48}}
    }
    view = _caught_up(saved_map)
    recorder = ModelEngineOptionsRecorder(state_provider=lambda: view, path=path)

    assert await recorder.record_once() is True
    assert read_model_engine_options(path) == saved_map
    assert await recorder.record_once() is False

    # A node still catching up (idx=-1) must never overwrite saved options.
    catching_up = ModelEngineOptionsRecorder(state_provider=State, path=path)
    assert await catching_up.record_once() is False
    assert read_model_engine_options(path) == saved_map

    # Disk write failures never crash the recorder and retry on the next tick.
    def refuse(_path: Path, _opts: object) -> None:
        raise OSError("read-only filesystem")

    monkeypatch.setattr(options_record, "write_model_engine_options", refuse)
    view = _caught_up({})
    assert await recorder.record_once() is False
    monkeypatch.undo()
    assert await recorder.record_once() is True
    assert read_model_engine_options(path) == {}
    assert cast(object, view) is not None
