#!/usr/bin/env python3
"""Offline Skulk performance and memory scorecard.

Captures reproducible, hardware-independent baselines and before/after diffs
without needing a live cluster or fleet lease:
- Cold and active-schema subprocess RSS & import latency across key Skulk
  entrypoints (bare Python, events, state, runner bootstrap, skulk.main, MLX).
- Wire serialization/deserialization latency for ``GLOBAL_EVENTS``, ``DATA``,
  and ``TELEMETRY``.
- State ``apply()`` and ``Topology.get_cycles()`` scaling latency.
- ``DiskEventLog`` append, read, and ``compact()`` latency & RSS impact.
- Optional MLX local hot-path probes (prefix lookup & ``eval_with_timeout``).

Usage::

    uv run python bench/perf_scorecard.py --json-out /tmp/baseline.json
    uv run python bench/perf_scorecard.py --compare /tmp/baseline.json
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

_MB = 1024.0 * 1024.0

_PROBE_SCRIPT = """
import json
import os
import resource
import sys
import time
import psutil

def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)

def peak_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return raw / divisor

mode = sys.argv[1]
t0 = time.perf_counter()

if mode == "bare_python":
    pass
elif mode == "events_import":
    import skulk.shared.types.events  # noqa: F401
elif mode == "events_active":
    import skulk.shared.types.events as ev
    ev.IndexedEvent.model_rebuild()
    ev.GlobalForwarderEvent.model_rebuild()
    ev.LocalForwarderEvent.model_rebuild()
elif mode == "state_import":
    import skulk.shared.types.state  # noqa: F401
elif mode == "state_active":
    from skulk.shared.types.state import State
    s = State()
    raw = s.model_dump_json()
    State.model_validate_json(raw)
elif mode == "runner_bootstrap":
    import skulk.worker.runner.bootstrap  # noqa: F401
elif mode == "skulk_main_import":
    import skulk.main  # noqa: F401
elif mode == "skulk_main_active":
    import skulk.main  # noqa: F401
    import skulk.shared.types.commands as cmds
    import skulk.shared.types.events as ev
    from skulk.shared.types.state import State
    s = State()
    State.model_validate_json(s.model_dump_json())
    ev.IndexedEvent.model_rebuild()
    ev.GlobalForwarderEvent.model_rebuild()
    ev.LocalForwarderEvent.model_rebuild()
    cmds.ForwarderCommand.model_rebuild()
elif mode == "mlx_core":
    import mlx.core  # noqa: F401
elif mode == "mlx_lm":
    import mlx_lm  # noqa: F401
else:
    raise ValueError(f"Unknown probe mode: {mode}")

elapsed_ms = (time.perf_counter() - t0) * 1000.0
print(json.dumps({
    "rss_mb": round(rss_mb(), 2),
    "peak_mb": round(peak_mb(), 2),
    "elapsed_ms": round(elapsed_ms, 2),
}))
"""


@dataclass(frozen=True, slots=True)
class MetricRow:
    """One comparable numeric metric in the scorecard."""

    name: str
    value: float
    unit: str
    direction: Literal["lower_is_better", "higher_is_better"] = "lower_is_better"


def _git_head_sha() -> str:
    """Return the short git commit SHA of the current working tree, if any."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _git_branch() -> str:
    """Return the active git branch name, if any."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _run_subprocess_probe(
    mode: str, *, timeout_s: float = 120.0
) -> dict[str, float] | None:
    """Run an isolated subprocess probe for clean RSS and import timing.

    Args:
        mode: Probe identifier handled by ``_PROBE_SCRIPT``.
        timeout_s: Hard timeout for the subprocess.

    Returns:
        Mapping with ``rss_mb``, ``peak_mb``, and ``elapsed_ms``, or ``None`` if
        the optional module is unavailable on this platform.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT, mode],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        if mode in ("mlx_core", "mlx_lm") and "ModuleNotFoundError" in proc.stderr:
            return None
        raise RuntimeError(
            f"Subprocess probe {mode!r} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    last_line = proc.stdout.strip().splitlines()[-1]
    raw_obj = cast(object, json.loads(last_line))
    if not isinstance(raw_obj, dict):
        raise RuntimeError(f"Unexpected probe output for {mode!r}: {last_line}")
    parsed = cast(dict[str, object], raw_obj)
    return {
        "rss_mb": float(cast(float | int, parsed["rss_mb"])),
        "peak_mb": float(cast(float | int, parsed["peak_mb"])),
        "elapsed_ms": float(cast(float | int, parsed["elapsed_ms"])),
    }


def _time_us_per_op(
    fn: Callable[[], object], *, iterations: int, warmup: int = 5
) -> float:
    """Measure average microseconds per call over ``iterations`` calls."""
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iterations):
        fn()
    elapsed_s = time.perf_counter() - t0
    return (elapsed_s * 1_000_000.0) / iterations


def _measure_wire_codecs() -> list[MetricRow]:
    """Benchmark hot-path wire serialization and deserialization."""
    from skulk.routing.topics import DATA, GLOBAL_EVENTS, TELEMETRY
    from skulk.shared.types.chunks import DataChunk, TokenChunk
    from skulk.shared.types.common import CommandId, Id, ModelId, NodeId, SessionId
    from skulk.shared.types.events import (
        GlobalForwarderEvent,
        RunnerStatusUpdated,
        TestEvent,
        TopologyEdgeCreated,
    )
    from skulk.shared.types.multiaddr import Multiaddr
    from skulk.shared.types.profiling import MemoryUsage
    from skulk.shared.types.telemetry import NodeTelemetry
    from skulk.shared.types.topology import Connection, SocketConnection
    from skulk.shared.types.worker.runners import RunnerId, RunnerReady

    origin = NodeId("node-bench-0")
    session = SessionId(master_node_id=origin, election_clock=1)

    ev_test = GlobalForwarderEvent(
        origin_idx=1, origin=origin, session=session, event=TestEvent()
    )
    ev_runner = GlobalForwarderEvent(
        origin_idx=2,
        origin=origin,
        session=session,
        event=RunnerStatusUpdated(
            runner_id=RunnerId("runner-0"), runner_status=RunnerReady()
        ),
    )
    ev_edge = GlobalForwarderEvent(
        origin_idx=3,
        origin=origin,
        session=session,
        event=TopologyEdgeCreated(
            conn=Connection(
                source=origin,
                sink=NodeId("node-bench-1"),
                edge=SocketConnection(
                    sink_multiaddr=Multiaddr(address="/ip4/127.0.0.1/tcp/52415")
                ),
            )
        ),
    )
    data_chunk = DataChunk(
        command_id=CommandId(Id("cmd-bench-0")),
        sequence=42,
        owner_node=origin,
        chunk=TokenChunk(
            model=ModelId("bench/model"),
            text=" hello",
            token_id=1234,
            usage=None,
        ),
    )
    telemetry_msg = NodeTelemetry(
        node_id=origin,
        info=MemoryUsage.from_bytes(
            ram_total=64 * 1024**3,
            ram_available=32 * 1024**3,
            swap_total=0,
            swap_available=0,
        ),
    )

    test_bytes = GLOBAL_EVENTS.serialize(ev_test)
    runner_bytes = GLOBAL_EVENTS.serialize(ev_runner)
    edge_bytes = GLOBAL_EVENTS.serialize(ev_edge)
    data_bytes = DATA.serialize(data_chunk)
    telemetry_bytes = TELEMETRY.serialize(telemetry_msg)

    return [
        MetricRow(
            "wire.global_event.test.deserialize_us",
            round(
                _time_us_per_op(
                    lambda: GLOBAL_EVENTS.deserialize(test_bytes), iterations=400
                ),
                2,
            ),
            "us",
        ),
        MetricRow(
            "wire.global_event.runner_status.deserialize_us",
            round(
                _time_us_per_op(
                    lambda: GLOBAL_EVENTS.deserialize(runner_bytes), iterations=400
                ),
                2,
            ),
            "us",
        ),
        MetricRow(
            "wire.global_event.topology_edge.deserialize_us",
            round(
                _time_us_per_op(
                    lambda: GLOBAL_EVENTS.deserialize(edge_bytes), iterations=400
                ),
                2,
            ),
            "us",
        ),
        MetricRow(
            "wire.data.token_chunk.serialize_us",
            round(
                _time_us_per_op(lambda: DATA.serialize(data_chunk), iterations=1000), 2
            ),
            "us",
        ),
        MetricRow(
            "wire.data.token_chunk.deserialize_us",
            round(
                _time_us_per_op(lambda: DATA.deserialize(data_bytes), iterations=1000),
                2,
            ),
            "us",
        ),
        MetricRow(
            "wire.telemetry.memory_usage.deserialize_us",
            round(
                _time_us_per_op(
                    lambda: TELEMETRY.deserialize(telemetry_bytes), iterations=500
                ),
                2,
            ),
            "us",
        ),
    ]


def _build_complete_mesh_state(node_count: int) -> object:
    """Construct a ``State`` containing a complete directed mesh of ``node_count`` nodes."""
    from skulk.shared.apply import apply
    from skulk.shared.types.common import NodeId
    from skulk.shared.types.events import IndexedEvent, TopologyEdgeCreated
    from skulk.shared.types.multiaddr import Multiaddr
    from skulk.shared.types.state import State
    from skulk.shared.types.topology import Connection, SocketConnection

    state = State()
    idx = 0
    nodes = [NodeId(f"mesh-node-{i}") for i in range(node_count)]
    for i, src in enumerate(nodes):
        for j, dst in enumerate(nodes):
            if i == j:
                continue
            ev = IndexedEvent(
                idx=idx,
                event=TopologyEdgeCreated(
                    conn=Connection(
                        source=src,
                        sink=dst,
                        edge=SocketConnection(
                            sink_multiaddr=Multiaddr(
                                address=f"/ip4/10.0.0.{j + 1}/tcp/52415"
                            )
                        ),
                    )
                ),
            )
            state = apply(state, ev)
            idx += 1
    return state


def _measure_state_and_topology() -> list[MetricRow]:
    """Benchmark ``apply()`` state copy overhead and ``Topology.get_cycles()``."""
    from skulk.shared.apply import apply
    from skulk.shared.types.common import NodeId
    from skulk.shared.types.events import (
        IndexedEvent,
        NodeGatheredInfo,
        TopologyEdgeCreated,
    )
    from skulk.shared.types.multiaddr import Multiaddr
    from skulk.shared.types.profiling import MemoryUsage
    from skulk.shared.types.state import State
    from skulk.shared.types.topology import Connection, SocketConnection

    state_k4 = cast(State, _build_complete_mesh_state(4))
    state_k6 = cast(State, _build_complete_mesh_state(6))
    state_k8 = cast(State, _build_complete_mesh_state(8))

    info_payload = NodeGatheredInfo(
        node_id=NodeId("mesh-node-0"),
        when="2026-12-15T00:00:00Z",
        info=MemoryUsage.from_bytes(
            ram_total=64 * 1024**3,
            ram_available=32 * 1024**3,
            swap_total=0,
            swap_available=0,
        ),
    )
    info_event_k4 = IndexedEvent(
        idx=state_k4.last_event_applied_idx + 1, event=info_payload
    )
    info_event_k8 = IndexedEvent(
        idx=state_k8.last_event_applied_idx + 1, event=info_payload
    )
    edge_event_k8 = IndexedEvent(
        idx=state_k8.last_event_applied_idx + 1,
        event=TopologyEdgeCreated(
            conn=Connection(
                source=NodeId("mesh-node-0"),
                sink=NodeId("mesh-node-1"),
                edge=SocketConnection(
                    sink_multiaddr=Multiaddr(address="/ip4/10.0.0.2/tcp/52415")
                ),
            )
        ),
    )

    return [
        MetricRow(
            "state.apply_node_info_k4_us",
            round(
                _time_us_per_op(lambda: apply(state_k4, info_event_k4), iterations=300),
                2,
            ),
            "us",
        ),
        MetricRow(
            "state.apply_node_info_k8_us",
            round(
                _time_us_per_op(lambda: apply(state_k8, info_event_k8), iterations=200),
                2,
            ),
            "us",
        ),
        MetricRow(
            "state.apply_topology_edge_k8_us",
            round(
                _time_us_per_op(lambda: apply(state_k8, edge_event_k8), iterations=200),
                2,
            ),
            "us",
        ),
        MetricRow(
            "topology.get_cycles_k4_us",
            round(
                _time_us_per_op(lambda: state_k4.topology.get_cycles(), iterations=200),
                2,
            ),
            "us",
        ),
        MetricRow(
            "topology.get_cycles_k6_us",
            round(
                _time_us_per_op(lambda: state_k6.topology.get_cycles(), iterations=50),
                2,
            ),
            "us",
        ),
        MetricRow(
            "topology.get_cycles_k8_ms",
            round(
                _time_us_per_op(
                    lambda: state_k8.topology.get_cycles(), iterations=5, warmup=1
                )
                / 1000.0,
                2,
            ),
            "ms",
        ),
    ]


def _measure_disk_event_log(*, event_count: int = 2000) -> list[MetricRow]:
    """Benchmark ``DiskEventLog`` append, read_range, and compact latency."""
    from skulk.shared.types.events import RunnerStatusUpdated
    from skulk.shared.types.worker.runners import RunnerId, RunnerReady
    from skulk.utils.disk_event_log import DiskEventLog

    sample = RunnerStatusUpdated(
        runner_id=RunnerId("runner-bench"), runner_status=RunnerReady()
    )

    with tempfile.TemporaryDirectory(prefix="skulk-scorecard-log-") as tmp:
        log = DiskEventLog(Path(tmp))
        try:
            t0 = time.perf_counter()
            for _ in range(event_count):
                log.append(sample)
            append_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            read_count = sum(1 for _ in log.read_range(0, event_count))
            read_ms = (time.perf_counter() - t1) * 1000.0
            if read_count != event_count:
                raise RuntimeError(f"Expected {event_count} events, read {read_count}")

            t2 = time.perf_counter()
            log.compact(event_count // 2)
            compact_ms = (time.perf_counter() - t2) * 1000.0
        finally:
            log.close()

    return [
        MetricRow(f"disk_log.append_{event_count}_ms", round(append_ms, 2), "ms"),
        MetricRow(f"disk_log.read_{event_count}_ms", round(read_ms, 2), "ms"),
        MetricRow(f"disk_log.compact_{event_count}_ms", round(compact_ms, 2), "ms"),
    ]


def _measure_mlx_microbenchmarks() -> list[MetricRow]:
    """Benchmark local MLX prefix lookup and ``eval_with_timeout`` if MLX is installed."""
    try:
        import mlx.core as mx

        from skulk.worker.engines.mlx.auto_parallel import eval_with_timeout
        from skulk.worker.engines.mlx.cache import get_prefix_length
    except ImportError:
        return []

    prompt_len = 8192
    base = list(range(prompt_len))
    query = mx.array(base, dtype=mx.int32)
    cached_prompts = [
        mx.array(
            base[: (i + 1) * 400] + [999_999] * (prompt_len - (i + 1) * 400),
            dtype=mx.int32,
        )
        for i in range(16)
    ]
    mx.eval(query, *cached_prompts)

    def _scan_all() -> int:
        best = 0
        for cached in cached_prompts:
            best = max(best, get_prefix_length(query, cached))
        return best

    lookup_ms = _time_us_per_op(_scan_all, iterations=20, warmup=3) / 1000.0

    scalar = mx.array([1.0], dtype=mx.float32)

    def _eval_once() -> None:
        eval_with_timeout(scalar + 1.0, timeout_seconds=10.0)

    eval_100_ms = (
        _time_us_per_op(_eval_once, iterations=100, warmup=5) * 100.0
    ) / 1000.0

    return [
        MetricRow("mlx.prefix_lookup_16x8k_ms", round(lookup_ms, 3), "ms"),
        MetricRow("mlx.eval_with_timeout_100_ms", round(eval_100_ms, 3), "ms"),
    ]


def run_scorecard(*, skip_mlx: bool = False) -> dict[str, object]:
    """Execute the full offline scorecard and return a JSON-serializable report."""
    metrics: list[MetricRow] = []

    probe_modes = (
        "bare_python",
        "events_import",
        "events_active",
        "state_import",
        "state_active",
        "runner_bootstrap",
        "skulk_main_import",
        "skulk_main_active",
        *(("mlx_core", "mlx_lm") if not skip_mlx else ()),
    )
    for mode in probe_modes:
        result = _run_subprocess_probe(mode)
        if result is None:
            continue
        metrics.append(MetricRow(f"rss.{mode}_mb", result["rss_mb"], "MB"))
        metrics.append(MetricRow(f"import.{mode}_ms", result["elapsed_ms"], "ms"))

    metrics.extend(_measure_wire_codecs())
    metrics.extend(_measure_state_and_topology())
    metrics.extend(_measure_disk_event_log())
    if not skip_mlx:
        metrics.extend(_measure_mlx_microbenchmarks())

    return {
        "schema": 1,
        "captured_at": datetime.now(UTC).isoformat(),
        "git_branch": _git_branch(),
        "git_sha": _git_head_sha(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "metrics": {
            row.name: {
                "value": row.value,
                "unit": row.unit,
                "direction": row.direction,
            }
            for row in metrics
        },
    }


def format_comparison_table(
    current: dict[str, object], baseline: dict[str, object] | None = None
) -> str:
    """Format scorecard metrics (and optional deltas vs baseline) as a Markdown table."""
    cur_metrics = cast(dict[str, dict[str, object]], current.get("metrics", {}))
    base_metrics = (
        cast(dict[str, dict[str, object]], baseline.get("metrics", {}))
        if baseline is not None
        else None
    )

    lines: list[str] = []
    if base_metrics is None:
        lines.append("| Metric | Value | Unit |")
        lines.append("| :--- | ---: | :--- |")
        for name, entry in cur_metrics.items():
            val = float(cast(float | int, entry["value"]))
            unit = str(entry["unit"])
            lines.append(f"| `{name}` | {val:.2f} | {unit} |")
        return "\n".join(lines)

    lines.append("| Metric | Baseline | Current | Delta % | Factor |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for name, entry in cur_metrics.items():
        cur_val = float(cast(float | int, entry["value"]))
        unit = str(entry["unit"])
        direction = str(entry.get("direction", "lower_is_better"))
        base_entry = base_metrics.get(name)
        if base_entry is None:
            lines.append(f"| `{name}` | — | {cur_val:.2f} {unit} | new | — |")
            continue
        base_val = float(cast(float | int, base_entry["value"]))
        if base_val == 0.0:
            delta_str = "n/a"
            factor_str = "n/a"
        else:
            pct = ((cur_val - base_val) / base_val) * 100.0
            delta_str = f"{pct:+.1f}%"
            if direction == "lower_is_better":
                factor = base_val / cur_val if cur_val > 0.0 else float("inf")
            else:
                factor = cur_val / base_val
            factor_str = f"{factor:.2f}x"
        lines.append(
            f"| `{name}` | {base_val:.2f} {unit} | {cur_val:.2f} {unit} | {delta_str} | {factor_str} |"
        )
    return "\n".join(lines)


class _ScorecardArgs(argparse.Namespace):
    """Typed CLI arguments for ``perf_scorecard``."""

    json_out: Path | None = None
    compare: Path | None = None
    skip_mlx: bool = False


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the offline performance scorecard."""
    parser = argparse.ArgumentParser(
        prog="perf-scorecard",
        description="Capture offline Skulk memory & hot-path performance baselines.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the JSON scorecard report.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional baseline JSON report to diff against.",
    )
    parser.add_argument(
        "--skip-mlx",
        action="store_true",
        help="Skip MLX import and micro-benchmark probes.",
    )
    args = parser.parse_args(argv, namespace=_ScorecardArgs())

    report = run_scorecard(skip_mlx=args.skip_mlx)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    baseline: dict[str, object] | None = None
    if args.compare is not None:
        loaded = cast(object, json.loads(args.compare.read_text(encoding="utf-8")))
        if isinstance(loaded, dict):
            baseline = cast(dict[str, object], loaded)

    print(
        f"# Skulk Offline Performance Scorecard "
        f"({report['git_branch']} @ {report['git_sha']})\n"
    )
    print(format_comparison_table(report, baseline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
