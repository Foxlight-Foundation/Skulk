"""Unit tests for the offline performance scorecard formatting and diffing."""

from __future__ import annotations

from bench.perf_scorecard import format_comparison_table


def test_format_comparison_table_computes_deltas_and_speedup() -> None:
    """Comparison table reports negative deltas and >1x factors for improvements."""
    baseline: dict[str, object] = {
        "metrics": {
            "rss.skulk_main_active_mb": {
                "value": 600.0,
                "unit": "MB",
                "direction": "lower_is_better",
            },
            "wire.global_event.runner_status.deserialize_us": {
                "value": 120.0,
                "unit": "us",
                "direction": "lower_is_better",
            },
        }
    }
    current: dict[str, object] = {
        "metrics": {
            "rss.skulk_main_active_mb": {
                "value": 150.0,
                "unit": "MB",
                "direction": "lower_is_better",
            },
            "wire.global_event.runner_status.deserialize_us": {
                "value": 12.0,
                "unit": "us",
                "direction": "lower_is_better",
            },
            "new.metric_ms": {
                "value": 5.0,
                "unit": "ms",
                "direction": "lower_is_better",
            },
        }
    }

    table = format_comparison_table(current, baseline)
    assert "-75.0%" in table
    assert "4.00x" in table
    assert "-90.0%" in table
    assert "10.00x" in table
    assert "`new.metric_ms`" in table
