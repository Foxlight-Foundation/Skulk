# Copyright 2026 Foxlight Foundation
"""Regression contracts for the documented supervised-service installers."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).parents[3]


def _rebuild_supervision() -> str:
    """The rebuild supervision functions, cut out of the real startup script."""
    script = (_REPO_ROOT / "deployment/install/skulk-startup.sh").read_text()
    start = script.index("# >>> llama wheel rebuild supervision")
    end = script.index("# <<< llama wheel rebuild supervision", start)
    return script[start:end]


def _supervised(
    tmp_path: Path, installer: str, **settings: int
) -> subprocess.CompletedProcess[str]:
    """Run a stand-in installer under the real supervision functions.

    The functions are run the way the startup script runs them: inside a
    pipeline, with the limits shortened to seconds. ``installer`` is the body
    of a Python script, so that like the real installer it is one process
    unless it starts a child itself. It has ``scratch`` (its ``TMPDIR``) and
    ``attempt`` (1 for the first run) and the modules ``os``, ``subprocess``,
    ``sys`` and ``time``.

    Args:
        tmp_path: Working directory for the run.
        installer: Body of the stand-in installer script, in Python.
        **settings: Limits to set, for example ``REBUILD_STALL_SECONDS=2``.

    Returns:
        The finished run; stdout carries the supervision's notes and a final
        ``status=<exit status>`` line.
    """
    fake = tmp_path / "installer.sh"
    fake.write_text(
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"count = Path({str(tmp_path / 'attempts')!r})\n"
        "attempt = int(count.read_text()) + 1 if count.exists() else 1\n"
        "count.write_text(str(attempt))\n"
        'scratch = Path(os.environ["TMPDIR"])\n' + installer
    )
    limits = {"REBUILD_POLL_SECONDS": 1, **settings}
    harness = "\n".join(
        [
            "set -u",
            "set -o pipefail",
            *(f"{name}={value}" for name, value in limits.items()),
            _rebuild_supervision(),
            f'supervised_rebuild "{sys.executable}" "{fake}" 2>&1 | cat',
            'echo "status=${PIPESTATUS[0]}"',
        ]
    )
    return subprocess.run(
        ["bash", "-c", harness],
        cwd=tmp_path,
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )


def _leftovers(tmp_path: Path) -> list[str]:
    """Scratch directories and stamps a run left behind."""
    return sorted(path.name for path in tmp_path.glob("skulk-llama-rebuild.*"))


_POSIX_ONLY = pytest.mark.skipif(
    os.name == "nt", reason="the supervised startup script is POSIX only"
)


@_POSIX_ONLY
def test_rebuild_supervision_lets_a_healthy_rebuild_finish(tmp_path: Path) -> None:
    """A rebuild that keeps writing and compiling runs once and keeps its status."""

    run = _supervised(
        tmp_path,
        "for part in range(3):\n"
        '    (scratch / f"part{part}").write_bytes(bytes(400_000))\n'
        "    time.sleep(1)\n"
        "sys.exit(7)\n",
        REBUILD_STALL_SECONDS=3,
        REBUILD_CRAWL_SECONDS=30,
    )

    assert "status=7" in run.stdout
    assert "stopped" not in run.stdout
    assert (tmp_path / "attempts").read_text().strip() == "1"
    assert _leftovers(tmp_path) == []


@_POSIX_ONLY
def test_rebuild_supervision_stops_a_rebuild_that_makes_no_progress(tmp_path: Path) -> None:
    """Nothing written and no CPU used for the stall limit ends the rebuild."""

    run = _supervised(
        tmp_path,
        "time.sleep(60)\n",
        REBUILD_STALL_SECONDS=3,
        REBUILD_CRAWL_SECONDS=30,
    )

    assert "status=124" in run.stdout
    assert "wrote no file and used no CPU for 3s" in run.stdout
    assert (tmp_path / "attempts").read_text().strip() == "1"
    assert _leftovers(tmp_path) == []


@_POSIX_ONLY
def test_rebuild_supervision_starts_a_crawling_download_over(tmp_path: Path) -> None:
    """A slow first attempt is replaced by a fresh one, which finishes."""

    run = _supervised(
        tmp_path,
        "while attempt == 1:\n"
        '    with (scratch / "trickle").open("a") as trickle:\n'
        '        trickle.write("x")\n'
        "    time.sleep(1)\n"
        '(scratch / "archive").write_bytes(bytes(2_000_000))\n',
        REBUILD_STALL_SECONDS=20,
        REBUILD_CRAWL_SECONDS=3,
        REBUILD_CRAWL_MIN_KB=1024,
    )

    assert "status=0" in run.stdout
    assert "attempt 1: stopped" in run.stdout and "starting over" in run.stdout
    assert (tmp_path / "attempts").read_text().strip() == "2"
    assert _leftovers(tmp_path) == []


@_POSIX_ONLY
def test_rebuild_supervision_leaves_the_last_attempt_to_a_slow_link(tmp_path: Path) -> None:
    """Every attempt crawls: the last one is not judged and finishes in its own time."""

    run = _supervised(
        tmp_path,
        "for second in range(8):\n"
        '    with (scratch / "trickle").open("a") as trickle:\n'
        '        trickle.write("x")\n'
        "    time.sleep(1)\n",
        REBUILD_STALL_SECONDS=20,
        REBUILD_CRAWL_SECONDS=3,
        REBUILD_CRAWL_MIN_KB=1024,
        REBUILD_ATTEMPTS=2,
    )

    assert "status=0" in run.stdout
    assert run.stdout.count("starting over") == 1
    assert "attempt 2: stopped" not in run.stdout
    assert (tmp_path / "attempts").read_text().strip() == "2"


@_POSIX_ONLY
def test_rebuild_supervision_does_not_take_a_running_build_for_a_crawl(tmp_path: Path) -> None:
    """With a compiler-like child running, little written is not a slow download."""

    run = _supervised(
        tmp_path,
        'compiler = subprocess.Popen(["sleep", "6"])\n'
        "for second in range(6):\n"
        '    with (scratch / "object").open("a") as built:\n'
        '        built.write("x")\n'
        "    time.sleep(1)\n"
        "compiler.wait()\n",
        REBUILD_STALL_SECONDS=20,
        REBUILD_CRAWL_SECONDS=3,
        REBUILD_CRAWL_MIN_KB=1024,
    )

    assert "status=0" in run.stdout
    assert "stopped" not in run.stdout
    assert (tmp_path / "attempts").read_text().strip() == "1"


@_POSIX_ONLY
def test_rebuild_supervision_ends_at_the_total_time(tmp_path: Path) -> None:
    """A rebuild that never finishes is stopped when the total time is up."""

    run = _supervised(
        tmp_path,
        "while True:\n"
        '    with (scratch / "archive").open("ab") as archive:\n'
        "        archive.write(bytes(2_000_000))\n"
        "    time.sleep(1)\n",
        REBUILD_STALL_SECONDS=20,
        REBUILD_CRAWL_SECONDS=30,
        SKULK_LLAMA_WHEEL_REBUILD_MAX_SECONDS=4,
    )

    assert "status=124" in run.stdout
    assert "all attempts together reached the time allowed" in run.stdout
    assert _leftovers(tmp_path) == []


@_POSIX_ONLY
def test_rebuild_supervision_ignores_a_time_limit_that_is_not_a_number(tmp_path: Path) -> None:
    """A mistyped limit falls back to the default; it never disables the rebuild."""

    script = (_REPO_ROOT / "deployment/install/skulk-startup.sh").read_text()
    assert "REBUILD_TOTAL_DEFAULT_SECONDS=2700" in script
    harness = "\n".join(
        [
            "set -u",
            _rebuild_supervision(),
            "SKULK_LLAMA_WHEEL_REBUILD_MAX_SECONDS=soon supervised_rebuild true",
            'echo "status=$?"',
        ]
    )
    run = subprocess.run(
        ["bash", "-c", harness],
        cwd=tmp_path,
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert "status=0" in run.stdout
    assert "is not a whole number of seconds; using 2700" in run.stderr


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
            _rebuild_supervision(),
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


@_POSIX_ONLY
def test_supervised_startup_skips_the_llama_wheel_rebuild_on_macos(tmp_path: Path) -> None:
    """A Mac that keeps venv extras must not try a CUDA or Vulkan rebuild."""

    log, uv_calls = _llama_wheel_self_heal(tmp_path, "Darwin")

    assert "macOS: skipping the GPU llama.cpp wheel check" in log
    assert uv_calls == []


@_POSIX_ONLY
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
