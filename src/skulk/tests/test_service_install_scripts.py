# Copyright 2026 Foxlight Foundation
"""Regression contracts for the documented supervised-service installers."""

import os
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).parents[3]


def _llama_wheel_self_heal(tmp_path: Path, system: str) -> tuple[str, list[str]]:
    """Run the startup script's llama.cpp wheel step on a stand-in host.

    The step is cut out of the real script and run by bash with ``uname``,
    ``uv`` and ``log`` replaced, so no package is installed. ``uv`` records
    each call and fails, which is a node whose wheel is missing.

    Args:
        tmp_path: Working directory for the run.
        system: What ``uname -s`` answers, for example ``Darwin``.

    Returns:
        The step's log lines and the ``uv`` calls it made.
    """
    script = (_REPO_ROOT / "deployment/install/skulk-startup.sh").read_text()
    start = script.index("    # GPU llama.cpp wheel self-heal (#568).")
    end = script.index("    # Explicitly headless nodes intentionally serve", start)
    calls = tmp_path / "uv-calls"
    calls.touch()
    (tmp_path / "uv.lock").write_text('name = "llama-cpp-python"\nversion = "0.3.30"\n')
    harness = "\n".join(
        [
            "set -u",
            'log() { echo "LOG: $*"; }',
            f'uname() {{ echo "{system}"; }}',
            f'uv() {{ echo "$*" >> "{calls}"; return 1; }}',
            "PREP_LOG=/dev/null",
            'SYNC_FLAGS="--inexact"',
            'DECLARED_BACKENDS=""',
            script[start:end],
        ]
    )
    result = subprocess.run(
        ["bash", "-c", harness],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return result.stdout, calls.read_text().splitlines()


@pytest.mark.skipif(os.name == "nt", reason="the supervised startup script is POSIX only")
def test_supervised_startup_skips_the_llama_wheel_rebuild_on_macos(tmp_path: Path) -> None:
    """A Mac that keeps venv extras must not try a CUDA or Vulkan rebuild."""

    log, uv_calls = _llama_wheel_self_heal(tmp_path, "Darwin")

    assert "macOS: skipping the GPU llama.cpp wheel check" in log
    assert uv_calls == []


@pytest.mark.skipif(os.name == "nt", reason="the supervised startup script is POSIX only")
def test_supervised_startup_still_rebuilds_a_missing_llama_wheel_on_linux(
    tmp_path: Path,
) -> None:
    """Linux keeps the self-heal: a missing wheel is rebuilt at the locked version."""

    log, uv_calls = _llama_wheel_self_heal(tmp_path, "Linux")

    assert "rebuilding llama-cpp-python==0.3.30 from source" in log
    assert any(
        call.startswith("pip install --force-reinstall") and "llama-cpp-python==0.3.30" in call
        for call in uv_calls
    )


@pytest.mark.parametrize(
    "relative_path",
    [
        "deployment/install/install-launchd.sh",
        "deployment/install/install-systemd.sh",
    ],
)
def test_service_installer_resolves_fresh_uv_location(relative_path: str) -> None:
    """A just-installed uv must be visible before the installer rejects PATH."""

    script = (_REPO_ROOT / relative_path).read_text()
    path_resolution = script.index('for candidate_dir in "$HOME/.local/bin"')
    uv_guard = script.index("if ! command -v uv")

    assert path_resolution < uv_guard
    assert "PATH=\"$candidate_dir:$PATH\"" in script
    assert "export PATH" in script[path_resolution:uv_guard]


def test_systemd_runner_oom_does_not_stop_skulk_node() -> None:
    """An OOM-killed runner child must not take down the API and model store."""

    unit = (_REPO_ROOT / "deployment/systemd/skulk.service").read_text()

    assert "OOMPolicy=continue" in unit


def test_supervised_startup_uses_bundled_npm_before_system_fallback() -> None:
    """A Linux service without host npm must still refresh its dashboard."""

    script = (_REPO_ROOT / "deployment/install/skulk-startup.sh").read_text()

    assert '"$REPO_ROOT/scripts/run_bundled_npm.py" "$@"' in script
    bundled_probe = script.index("if run_bundled_npm --version")
    bundled_install = script.index(
        "run_bundled_npm install --no-fund --no-audit", bundled_probe
    )
    bundled_build = script.index("run_bundled_npm run build", bundled_install)
    system_fallback = script.index("command -v npm", bundled_build)
    system_install = script.index(
        "npm install --no-fund --no-audit", system_fallback
    )

    assert bundled_probe < bundled_install < bundled_build < system_fallback
    assert system_fallback < system_install



def test_supervised_startup_restores_the_rewritten_lock_before_pulling() -> None:
    """Boot-time updates must not stall on the lock file the dashboard build rewrites.

    `git pull --ff-only` refuses any update that changes a locally modified
    file, and the startup wrapper only warns, so a supervised node silently
    stayed on its old version.
    """

    script = (_REPO_ROOT / "deployment/install/skulk-startup.sh").read_text()
    restore = script.index("git checkout HEAD -- dashboard-react/package-lock.json")
    pull = script.index("git pull --ff-only")

    assert restore < pull


def test_supervised_startup_preserves_managed_engine_wheels() -> None:
    """A restart must not prune the engine wheel installed by install.sh."""

    script = (_REPO_ROOT / "deployment/install/skulk-startup.sh").read_text()
    probe = script.index("ENGINE_WHEEL_PROBE=")
    sync = script.index('log "uv sync (non-fatal)"', probe)

    assert "skulk-llama-server-cuda" in script[probe:sync]
    assert "skulk-llama-server-vulkan" in script[probe:sync]
    assert 'SYNC_FLAGS="--inexact"' in script[probe:sync]
    assert probe < sync


def test_vector_startup_expands_home_defaults_before_vector(
    tmp_path: Path,
) -> None:
    """Vector must receive absolute user paths instead of literal shell syntax."""

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_vector = fake_bin / "vector"
    fake_vector.write_text(
        "#!/bin/sh\n"
        'printf "data=%s\\nlog=%s\\n" '
        '"$SKULK_VECTOR_DATA_DIR" "$SKULK_LOG_FILE"\n'
    )
    fake_vector.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    environment = os.environ.copy()
    environment.update(
        {
            "HOME": str(home),
            "PATH": f"{fake_bin}:{environment['PATH']}",
            "SKULK_ENV_FILE": str(tmp_path / "missing.env"),
        }
    )

    result = subprocess.run(
        [_REPO_ROOT / "deployment/install/vector-startup.sh"],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.stdout.splitlines() == [
        f"data={home}/.skulk/vector",
        f"log={home}/.skulk/logs/skulk.stdout.log",
    ]
