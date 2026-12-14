"""Import checks for the MLX image runner and the mflux modules it loads.

The image runner imports mflux only when a runner process starts, so a
dependency combination that breaks those imports passes every other test and
then crashes each image placement at load. mflux 0.22.0 with Pillow 13 did
exactly that: mflux imported Pillow's private ``PIL._typing``, which Pillow 13
only makes importable on Python 3.15+, and every FLUX runner died on start.
"""

import importlib
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="mflux and the MLX image engine are installed only on macOS",
)

IMAGE_RUNNER_MODULES = (
    "skulk.worker.runner.image_models.runner",
    "skulk.worker.engines.image",
    "skulk.worker.engines.image.distributed_model",
    "skulk.worker.engines.image.generate",
    "mflux.utils.image_util",
    "mflux.utils.exif_orientation",
)


@pytest.mark.parametrize("module_name", IMAGE_RUNNER_MODULES)
def test_image_runner_module_imports(module_name: str) -> None:
    """Every module the image runner loads at start imports cleanly."""
    importlib.import_module(module_name)
