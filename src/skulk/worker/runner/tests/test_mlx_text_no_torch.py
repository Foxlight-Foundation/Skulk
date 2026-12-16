"""Regression tests keeping PyTorch and mlx_vlm out of text-only MLX runners."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import cast

_PROBE = """
import json
import sys
from skulk.worker.runner.bootstrap import suppress_torch_discovery_for_mlx_text

suppress_torch_discovery_for_mlx_text()
import skulk.worker.runner.llm_inference.runner  # noqa: F401

print(json.dumps({
    "has_torch": "torch" in sys.modules,
    "has_mlx_vlm": "mlx_vlm" in sys.modules,
    "has_cv2": "cv2" in sys.modules,
}))
"""


def test_mlx_text_runner_does_not_import_torch_or_vision() -> None:
    """Text-only MLX runner startup must not pull PyTorch, mlx_vlm, or cv2 into RSS."""
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    payload = cast(dict[str, bool], json.loads(proc.stdout.strip().splitlines()[-1]))
    assert payload["has_torch"] is False
    assert payload["has_mlx_vlm"] is False
    assert payload["has_cv2"] is False
