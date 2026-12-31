# -*- mode: python ; coding: utf-8 -*-

import importlib.util
import shutil
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

from skulk._pyinstaller import native_installer_data_files

PROJECT_ROOT = Path.cwd()
SOURCE_ROOT = PROJECT_ROOT / "src"
ENTRYPOINT = SOURCE_ROOT / "skulk" / "__main__.py"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard" / "build"
RESOURCES_DIR = PROJECT_ROOT / "resources"
SKULK_SHARED_MODELS_DIR = SOURCE_ROOT / "skulk" / "shared" / "models"
# The post-quantum feed roots are read through importlib.resources.
SKULK_PQ_ROOTS_DIR = SOURCE_ROOT / "skulk" / "security" / "pq_roots"
# The test video engine reads its card from beside its module.
TEST_VIDEO_CARD = SOURCE_ROOT / "skulk" / "worker" / "runner" / "test_video" / "foxlight--test-video.toml"

if not ENTRYPOINT.is_file():
    raise SystemExit(f"Unable to locate Skulk entrypoint: {ENTRYPOINT}")

if not DASHBOARD_DIR.is_dir():
    raise SystemExit(f"Dashboard assets are missing: {DASHBOARD_DIR}")

if not RESOURCES_DIR.is_dir():
    raise SystemExit(f"Resource assets are missing: {RESOURCES_DIR}")

if not SKULK_SHARED_MODELS_DIR.is_dir():
    raise SystemExit(f"Shared model assets are missing: {SKULK_SHARED_MODELS_DIR}")

if not (SKULK_PQ_ROOTS_DIR / "registry.json").is_file() or not (
    SKULK_PQ_ROOTS_DIR / "store.json"
).is_file():
    raise SystemExit(f"Post-quantum feed roots are missing: {SKULK_PQ_ROOTS_DIR}")

block_cipher = None


def _module_directory(module_name: str) -> Path:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        raise SystemExit(f"Module '{module_name}' is not available in the current environment.")
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))).resolve()
    if spec.origin:
        return Path(spec.origin).resolve().parent
    raise SystemExit(f"Unable to determine installation directory for '{module_name}'.")


MLX_PACKAGE_DIR = _module_directory("mlx")
MLX_LIB_DIR = MLX_PACKAGE_DIR / "lib"
if not MLX_LIB_DIR.is_dir():
    raise SystemExit(f"mlx Metal libraries are missing: {MLX_LIB_DIR}")


def _safe_collect(package_name: str) -> list[str]:
    try:
        return collect_submodules(package_name)
    except ImportError:
        return []


HIDDEN_IMPORTS = sorted(
    set(
        collect_submodules("mlx")
        + _safe_collect("mlx_lm")
        + _safe_collect("transformers")
    )
)

DATAS: list[tuple[str, str]] = [
    (str(DASHBOARD_DIR), "dashboard"),
    (str(RESOURCES_DIR), "resources"),
    (str(MLX_LIB_DIR), "mlx/lib"),
    (str(SKULK_SHARED_MODELS_DIR), "skulk/shared/models"),
    (str(SKULK_PQ_ROOTS_DIR), "skulk/security/pq_roots"),
    (str(TEST_VIDEO_CARD), "skulk/worker/runner/test_video"),
    *native_installer_data_files(),
]

MACTOP_PATH = shutil.which("mactop")
if MACTOP_PATH is None:
    raise SystemExit(
        "mactop binary not found in PATH. "
        "Install it via: brew install mactop"
    )

BINARIES: list[tuple[str, str]] = [
    (MACTOP_PATH, "."),
]

a = Analysis(
    [str(ENTRYPOINT)],
    pathex=[str(SOURCE_ROOT)],
    binaries=BINARIES,
    datas=DATAS,
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="skulk",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="skulk",
)

