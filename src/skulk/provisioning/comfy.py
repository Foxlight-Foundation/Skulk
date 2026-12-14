"""Managed ComfyUI provisioning for the ``comfy`` video engine.

ComfyUI ships as a git repository, not a wheel, and needs a torch build that
matches the node's GPU stack, so this is the first provisioner that creates
its own environment: a checkout at the pinned commit, a virtual environment
on the pinned interpreter, the pinned torch wheel set installed by hash, and
ComfyUI's own requirements resolved against constraints that keep that wheel
set in place. Everything lands under one directory keyed by pin and variant,
built in a staging directory and renamed into place, so a half-finished
install is never adopted.

The same gates as the llama-server provisioner apply (opt-out, explicit
override wins, Linux and Windows NVIDIA). Because the torch wheel set is several gigabytes
and most nodes never render video, a node does not install ComfyUI when it
starts: it advertises that it can install the engine, and the worker installs
it the first time a video model is placed there (``install_comfy_on_demand``),
alongside the model download. Node startup only wires an install already on
disk.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform as platform_module
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Final, cast
from weakref import WeakKeyDictionary

import httpx
from loguru import logger

from skulk.provisioning.llama_server import AUTOPROVISION_OPT_OUT_ENV
from skulk.provisioning.manifest import (
    COMFY_ARCHIVE_SHA256,
    COMFY_ARCHIVE_URL,
    COMFY_INSTALL_FREE_BYTES,
    COMFY_PIN,
    COMFY_PYTHON,
    COMFY_REPOSITORY,
    COMFY_ROCM_PCI_DEVICE_IDS,
    EngineVariant,
    PinnedWheel,
    comfy_torch_wheels_for_platform,
    normalize_comfy_machine,
    wheel_set_digest,
)
from skulk.shared.backends import (
    COMFY_BIN_ENV,
    COMFY_ROOT_ENV,
    _is_executable_file,  # pyright: ignore[reportPrivateUsage]
)
from skulk.shared.constants import SKULK_ENABLE_VIDEO_MODELS, SKULK_ENGINES_DIR
from skulk.shared.types.node_facts import NodeFacts
from skulk.utils.process_groups import (
    WINDOWS_CREATE_SUSPENDED,
    attach_windows_process_job,
    release_windows_process_job,
)

_CLONE_TIMEOUT_SECONDS: Final = 600.0
_VENV_TIMEOUT_SECONDS: Final = 300.0
# The torch wheel set is several gigabytes and ComfyUI's requirements pull a
# large transitive set. An on-demand install also shares the link with the
# video model's own download (tens of gigabytes), so the one-time install gets
# a budget that a slow connection can still meet.
_INSTALL_TIMEOUT_SECONDS: Final = 14400.0
_GPU_CHECK_TIMEOUT_SECONDS: Final = 300.0
# Older than any live install could be: two pip-install budgets.
_ABANDONED_STAGING_SECONDS: Final = 2 * _INSTALL_TIMEOUT_SECONDS
_PYPI_INDEX: Final = "https://pypi.org/simple/"
_DIGEST_KEY_LENGTH: Final = 12

CHECKOUT_DIRNAME: Final = "ComfyUI"
VENV_DIRNAME: Final = "venv"
RECORD_FILENAME: Final = "provisioned.json"
"""Written last; its presence is what marks an install complete."""

Runner = Callable[..., "subprocess.CompletedProcess[str]"]
"""Shape of ``subprocess.run`` as the provisioner calls it (injectable for tests)."""


def sanitized_index_environment() -> dict[str, str]:
    """The process environment without any package-index overrides.

    A host-level mirror configured through uv or pip variables could serve a
    different torch build despite the explicit pins, so resolution must use
    exactly the indexes named on the command line (the same discipline as
    the CUDA engine wheel install).
    """
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("UV_INDEX", "UV_EXTRA_INDEX", "UV_DEFAULT_INDEX"))
        and key
        not in (
            "UV_FIND_LINKS",
            "UV_NO_INDEX",
            "UV_CONFIG_FILE",
            "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL",
            "PIP_FIND_LINKS",
            "PIP_NO_INDEX",
        )
    }


def select_comfy_variant_chain(facts: NodeFacts) -> tuple[EngineVariant, ...]:
    """Managed ComfyUI variants to try, most capable first.

    Only variants with a recorded wheel set for this machine count: an AMD
    node returns nothing until the ROCm wheel set is recorded, rather than
    provisioning an environment that cannot drive its GPU.
    """
    if facts.platform not in ("linux", "win32"):
        return ()
    machine = normalize_comfy_machine(platform_module.machine())
    wheel_table = comfy_torch_wheels_for_platform(facts.platform)
    wanted: tuple[EngineVariant, ...]
    if facts.gpus_of("nvidia"):
        wanted = ("cuda",)
    elif facts.platform == "linux" and any(
        gpu.pci_device_id in COMFY_ROCM_PCI_DEVICE_IDS for gpu in facts.gpus_of("amd")
    ):
        # The ROCm wheel set is built for one GPU architecture on Linux;
        # another AMD GPU would install gigabytes it cannot use.
        wanted = ("rocm",)
    else:
        return ()
    return tuple(variant for variant in wanted if (machine, variant) in wheel_table)


def managed_comfy_root(
    variant: EngineVariant,
    machine: str | None = None,
    *,
    platform_name: str | None = None,
) -> Path:
    """Directory holding one managed install (checkout plus environment).

    Keyed by the ComfyUI pin, the variant, and the wheel set's digest, so an
    install built on other torch wheels is never reused for this set.
    Returns ``None``-free paths only for recorded wheel sets; an unrecorded
    machine and variant pair keys under the variant alone, where nothing is
    ever provisioned.
    """
    normalized = normalize_comfy_machine(machine or platform_module.machine())
    wheel_table = comfy_torch_wheels_for_platform(platform_name or sys.platform)
    wheels = wheel_table.get((normalized, variant))
    key = (
        variant
        if wheels is None
        else f"{variant}-{wheel_set_digest(wheels)[:_DIGEST_KEY_LENGTH]}"
    )
    return SKULK_ENGINES_DIR / "comfy" / COMFY_PIN / key


def comfy_interpreter(root: Path, *, platform_name: str | None = None) -> Path:
    """The managed environment's interpreter under ``root``."""
    if (platform_name or sys.platform) == "win32":
        return root / VENV_DIRNAME / "Scripts" / "python.exe"
    return root / VENV_DIRNAME / "bin" / "python"


def comfy_checkout(root: Path) -> Path:
    """The ComfyUI checkout under ``root``."""
    return root / CHECKOUT_DIRNAME


def _install_complete(root: Path, *, platform_name: str | None = None) -> bool:
    interpreter = comfy_interpreter(root, platform_name=platform_name)
    return (
        (root / RECORD_FILENAME).is_file()
        and (comfy_checkout(root) / "main.py").is_file()
        and _is_executable_file(str(interpreter), platform_name=platform_name)
    )


def _legacy_comfy_root(variant: EngineVariant) -> Path:
    """The pre-digest layout, ``<pin>/<variant>``, that earlier installs used."""
    return SKULK_ENGINES_DIR / "comfy" / COMFY_PIN / variant


def _record_matches(root: Path, wheels: Sequence[PinnedWheel]) -> bool:
    """Whether an install's record names exactly this wheel set by hash."""
    try:
        loaded = cast(object, json.loads((root / RECORD_FILENAME).read_text()))
    except (OSError, ValueError):
        return False
    if not isinstance(loaded, dict):
        return False
    record = cast(dict[str, object], loaded)
    recorded = record.get("wheels")
    if not isinstance(recorded, list):
        return False
    hashes: set[object] = set()
    for entry in cast(list[object], recorded):
        if isinstance(entry, dict):
            hashes.add(cast(dict[str, object], entry).get("sha256"))
    return hashes == {wheel.sha256 for wheel in wheels}


def _existing_install(
    variant: EngineVariant,
    machine: str,
    *,
    platform_name: str | None = None,
) -> Path | None:
    """A complete install for this wheel set: the digest-keyed root, or a legacy
    root whose record proves it was built on exactly these wheels. An install
    made before roots carried the digest is reused rather than rebuilt, so an
    upgraded node keeps the engine it already has without downloading it."""
    effective_platform = platform_name or sys.platform
    normalized = normalize_comfy_machine(machine)
    root = managed_comfy_root(variant, normalized, platform_name=effective_platform)
    if _install_complete(root, platform_name=effective_platform):
        return root
    wheels = comfy_torch_wheels_for_platform(effective_platform).get(
        (normalized, variant)
    )
    legacy = _legacy_comfy_root(variant)
    if (
        wheels is not None
        and legacy != root
        and _install_complete(legacy, platform_name=effective_platform)
        and _record_matches(legacy, wheels)
    ):
        return legacy
    return None


def managed_comfy_install(facts: NodeFacts) -> Path | None:
    """The complete managed install this node would use, if one is on disk."""
    machine = normalize_comfy_machine(platform_module.machine())
    for variant in select_comfy_variant_chain(facts):
        existing = _existing_install(
            variant, machine, platform_name=facts.platform
        )
        if existing is not None:
            return existing
    return None


def _uv_executable() -> str | None:
    """Locate uv: on PATH, from the ``uv`` package Skulk depends on, or beside Python.

    A packaged runtime has no uv on PATH, but its environment carries the
    ``uv`` distribution, whose ``find_uv_bin`` names the bundled binary.
    """
    found = shutil.which("uv")
    if found is not None:
        return found
    try:
        module = importlib.import_module("uv")
        find_uv_bin = cast(Callable[[], str], module.find_uv_bin)
        located = find_uv_bin()
    except (ImportError, AttributeError, FileNotFoundError):
        located = None
    if located is not None and _is_executable_file(located):
        return located
    sibling = Path(sys.executable).parent / (
        "uv.exe" if os.name == "nt" else "uv"
    )
    return str(sibling) if _is_executable_file(str(sibling)) else None


def _tool_path(name: str) -> str | None:
    return _uv_executable() if name == "uv" else shutil.which(name)


def _require_tool(name: str) -> str:
    path = _tool_path(name)
    if path is None:
        raise RuntimeError(f"{name} is not on PATH; it is required to provision ComfyUI")
    return path


def runtime_install_tool(name: str) -> str:
    """Locate an installer executable, including uv bundled in packaged Skulk.

    Raises RuntimeError when the requested prerequisite is unavailable.
    """
    return _require_tool(name)


def runtime_install_tool_available(name: str) -> bool:
    """Return whether an installer executable is available without downloading it."""
    return _tool_path(name) is not None


def run_runtime_install_command(run: Runner, args: Sequence[str], *, timeout: float, what: str, env: dict[str, str]) -> str:
    """Execute an injected installer command with bounded time and diagnostics.

    Returns stdout or raises RuntimeError with the failed installation step.
    """
    return _run(run, args, timeout=timeout, what=what, env=env)


def _run(run: Runner, args: Sequence[str], *, timeout: float, what: str, env: dict[str, str] | None = None) -> str:
    try:
        completed = run(
            list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{what} timed out after {timeout:.0f}s") from error
    except OSError as error:
        raise RuntimeError(f"{what} could not start: {error}") from error
    if completed.returncode != 0:
        raise RuntimeError(f"{what} failed (exit {completed.returncode}): {completed.stderr.strip()[-800:]}")
    return completed.stdout


def _write_requirements(root: Path, wheels: Sequence[PinnedWheel]) -> tuple[Path, Path]:
    """Write the hashed torch requirement file and the matching constraints."""
    requirements = root / "torch-requirements.txt"
    constraints = root / "torch-constraints.txt"
    requirements.write_text("".join(f"{wheel.requirement()}\n" for wheel in wheels))
    constraints.write_text("".join(f"{wheel.constraint()}\n" for wheel in wheels))
    return requirements, constraints


_MAX_COMFY_ARCHIVE_BYTES: Final = 64 * 1024**2


def _stage_comfy_archive(
    checkout: Path, *, stop: threading.Event | None = None
) -> None:
    """Download, verify by SHA-256, and extract the pinned ComfyUI source archive.

    Used when ``git`` is absent (such as a clean Windows MSI installation).
    Stamps ``.git/HEAD`` with :data:`COMFY_PIN` so :func:`read_checkout_head`
    reports the exact commit without requiring a ``git`` executable.
    """
    archive_path = checkout.parent / f"comfy-{COMFY_PIN[:12]}.tar.gz"
    digest = hashlib.sha256()
    total = 0
    with (
        httpx.Client(timeout=httpx.Timeout(60.0, read=60.0)) as client,
        client.stream("GET", COMFY_ARCHIVE_URL, follow_redirects=True) as response,
        archive_path.open("wb") as output,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes(65536):
            if stop is not None and stop.is_set():
                raise ComfyInstallCancelledError(
                    "the worker that asked for the install is shutting down"
                )
            total += len(chunk)
            if total > _MAX_COMFY_ARCHIVE_BYTES:
                raise RuntimeError("ComfyUI archive download exceeded its 64 MiB bound")
            digest.update(chunk)
            _ = output.write(chunk)
    if digest.hexdigest() != COMFY_ARCHIVE_SHA256:
        raise RuntimeError(
            "ComfyUI archive SHA-256 differs from the pinned source digest; refusing to install"
        )
    prefix = f"ComfyUI-{COMFY_PIN}"
    extract_root = checkout.parent / "_archive_extract"
    extract_root.mkdir()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if stop is not None and stop.is_set():
                raise ComfyInstallCancelledError(
                    "the worker that asked for the install is shutting down"
                )
            rel = PurePosixPath(member.name)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] != prefix:
                raise RuntimeError("ComfyUI archive contains an unexpected member path")
            archive.extract(member, extract_root, filter="data")
    extracted = extract_root / prefix
    git_dir = extracted / ".git"
    git_dir.mkdir(exist_ok=True)
    _ = (git_dir / "HEAD").write_text(f"{COMFY_PIN}\n")
    extracted.rename(checkout)
    archive_path.unlink(missing_ok=True)
    shutil.rmtree(extract_root, ignore_errors=True)


def provision_comfy(
    variant: EngineVariant,
    *,
    run: Runner = subprocess.run,
    platform_name: str | None = None,
) -> Path:
    """Provision the pinned ComfyUI install for ``variant``; returns its root.

    Idempotent: a complete install returns immediately. Otherwise the checkout,
    environment, hashed torch wheels, and ComfyUI requirements are built in a
    staging directory beside the target and renamed into place, with the
    record file written last. Any failure leaves the target absent.
    """
    effective_platform = platform_name or sys.platform
    machine = normalize_comfy_machine(platform_module.machine())
    wheels = comfy_torch_wheels_for_platform(effective_platform).get(
        (machine, variant)
    )
    if wheels is None:
        raise RuntimeError(f"no ComfyUI torch wheel set is recorded for {machine}/{variant}")
    # The resolver pass for ComfyUI's requirements sees the channel the wheel
    # set came from, so its constraints resolve there.
    torch_index = wheels[0].channel or wheels[0].index
    existing = _existing_install(variant, machine, platform_name=effective_platform)
    if existing is not None:
        return existing
    target = managed_comfy_root(variant, machine, platform_name=effective_platform)
    git = _tool_path("git")
    uv = _require_tool("uv")
    stop_event = _RUNNER_STOPS.get(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    env = sanitized_index_environment()
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as staging:
        root = Path(staging) / target.name
        root.mkdir()
        checkout = comfy_checkout(root)
        if git is not None:
            _run(
                run,
                [git, "clone", "--quiet", "--no-checkout", "--filter=blob:none", COMFY_REPOSITORY, str(checkout)],
                timeout=_CLONE_TIMEOUT_SECONDS,
                what="ComfyUI clone",
            )
            _run(
                run,
                [git, "-C", str(checkout), "checkout", "--quiet", "--detach", COMFY_PIN],
                timeout=_CLONE_TIMEOUT_SECONDS,
                what="ComfyUI checkout at the pinned commit",
            )
            head = _run(run, [git, "-C", str(checkout), "rev-parse", "HEAD"], timeout=60, what="ComfyUI HEAD check").strip()
            if head != COMFY_PIN:
                raise RuntimeError(f"ComfyUI checkout is at {head}, not the pinned {COMFY_PIN}; refusing to install")
        else:
            _stage_comfy_archive(checkout, stop=stop_event)
        if not (checkout / "main.py").is_file():
            raise RuntimeError("ComfyUI checkout has no main.py; refusing to install")
        venv = root / VENV_DIRNAME
        _run(
            run,
            [uv, "venv", "--quiet", "--python", COMFY_PYTHON, str(venv)],
            timeout=_VENV_TIMEOUT_SECONDS,
            what="ComfyUI virtual environment",
            env=env,
        )
        interpreter = comfy_interpreter(root, platform_name=effective_platform)
        requirements, constraints = _write_requirements(root, wheels)
        # The torch wheel set goes in first, by exact URL and hash, with no
        # resolution: this is the supply-chain pin. Its own dependencies
        # arrive with ComfyUI's requirements below, constrained so the
        # resolver keeps exactly these torch builds.
        _run(
            run,
            [uv, "pip", "install", "--no-config", "--quiet", "--python", str(interpreter), "--no-deps", "--require-hashes", "-r", str(requirements)],
            timeout=_INSTALL_TIMEOUT_SECONDS,
            what="pinned torch wheel install",
            env=env,
        )
        _run(
            run,
            [
                uv, "pip", "install", "--no-config", "--quiet", "--python", str(interpreter),
                "--index-url", _PYPI_INDEX, "--extra-index-url", torch_index,
                "-c", str(constraints), "-r", str(checkout / "requirements.txt"),
            ],
            timeout=_INSTALL_TIMEOUT_SECONDS,
            what="ComfyUI requirements install",
            env=env,
        )
        freeze = _run(
            run,
            [uv, "pip", "freeze", "--no-config", "--python", str(interpreter)],
            timeout=_VENV_TIMEOUT_SECONDS,
            what="ComfyUI environment freeze",
            env=env,
        )
        (root / "freeze.txt").write_text(freeze)
        (root / RECORD_FILENAME).write_text(
            json.dumps(
                {
                    "pin": COMFY_PIN,
                    "variant": variant,
                    "machine": machine,
                    "python": COMFY_PYTHON,
                    "wheelSetDigest": wheel_set_digest(wheels),
                    "wheels": [{"filename": wheel.filename, "sha256": wheel.sha256} for wheel in wheels],
                },
                indent=2,
            )
        )
        try:
            root.rename(target)
        except OSError:
            # Two provisioners racing (node startup and doctor --fix): the
            # loser falls through to the winner's completed install.
            if not _install_complete(target):
                raise
    return target


def _video_models_enabled() -> bool:
    return SKULK_ENABLE_VIDEO_MODELS


def _gates_pass(facts: NodeFacts, environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    if env.get(AUTOPROVISION_OPT_OUT_ENV, "").strip() == "1":
        return False
    if facts.comfy_binary.state != "not_configured" or facts.comfy_root is not None:
        # An explicit override (valid, invalid, or half-set) wins; broken ones
        # stay loud through the invalid_engine_binary conflict rather than
        # being papered over by a managed install.
        return False
    if not _video_models_enabled():
        return False
    return bool(select_comfy_variant_chain(facts))


def dormant_comfy(facts: NodeFacts) -> Path | None:
    """The managed install startup would wire, without wiring it (doctor)."""
    if not _gates_pass(facts):
        return None
    return managed_comfy_install(facts)


def _export(root: Path, *, platform_name: str | None = None) -> Path:
    os.environ[COMFY_BIN_ENV] = str(
        comfy_interpreter(root, platform_name=platform_name)
    )
    os.environ[COMFY_ROOT_ENV] = str(comfy_checkout(root))
    return root


def ensure_comfy(facts: NodeFacts) -> Path | None:
    """Wire the managed ComfyUI install already on disk, honoring the gates.

    Exports ``SKULK_COMFY_BIN`` and ``SKULK_COMFY_ROOT`` for this process
    when a complete managed install exists. Returns its root, or ``None``
    when nothing applies (override present, opted out, video models
    disabled, unsupported OS or no wheel set for this hardware, or nothing on
    disk). Never downloads: the engine is installed by
    ``install_comfy_on_demand`` when a video model is placed on the node or
    when ``skulk doctor --fix`` runs.
    """
    existing = dormant_comfy(facts)
    return (
        None
        if existing is None
        else _export(existing, platform_name=facts.platform)
    )


def comfy_on_demand_variants(
    facts: NodeFacts,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[EngineVariant, ...]:
    """Variants this node may install when a video model is placed on it.

    Empty unless every gate holds: the node fully participates, managed
    provisioning is not opted out, no explicit ``SKULK_COMFY_BIN`` or
    ``SKULK_COMFY_ROOT`` override is set, video models are enabled, git and
    uv are available, and a recorded wheel set matches this
    hardware. A node advertises the video engine before installing it only
    when this is non-empty, so it never promises an install it cannot do.

    Args:
        facts: This node's facts.
        environ: Environment to read (the process environment by default).

    Returns:
        The installable variants, most capable first.
    """
    env = os.environ if environ is None else environ
    if env.get("SKULK_NODE_PARTICIPATION", "").strip().lower() not in ("", "full"):
        return ()
    if not _gates_pass(facts, environ=env):
        return ()
    if _tool_path("uv") is None:
        return ()
    if facts.platform != "win32" and _tool_path("git") is None:
        return ()
    return select_comfy_variant_chain(facts)


class ComfyInstallError(RuntimeError):
    """An on-demand ComfyUI install failed at a named step.

    ``step`` is a fixed phrase safe to show an operator; ``detail`` may carry
    installer output and belongs in logs only.
    """

    def __init__(self, step: str, detail: str) -> None:
        super().__init__(f"{step}: {detail}")
        self.step = step
        self.detail = detail


class ComfyInstallCancelledError(Exception):
    """The on-demand install stopped because the worker that asked for it is
    shutting down (a node stop or a master change); the next worker asks again."""


_INSTALL_LOCK: Final = threading.Lock()
_RUNNER_STOPS: Final[WeakKeyDictionary[Runner, threading.Event]] = (
    WeakKeyDictionary()
)
_STOP_POLL_SECONDS: Final = 0.5
_STOP_GRACE_SECONDS: Final = 5.0


def _end_process_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate a command's whole process group, then kill what remains."""
    if sys.platform == "win32":
        from skulk.utils.process_groups import terminate_process_group

        if process.returncode is None:
            with suppress(OSError, ValueError, subprocess.SubprocessError):
                terminate_process_group(process, confirm_members=True)
        return
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=_STOP_GRACE_SECONDS)
    # pip and git start helpers of their own; the group outlives its leader.
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=_STOP_GRACE_SECONDS)


def stoppable_runner(stop: threading.Event) -> Runner:
    """A ``subprocess.run`` stand-in whose commands end when ``stop`` is set.

    The installer's commands can run for hours on a slow link, so a worker
    that is shutting down sets ``stop`` instead of waiting: each command runs
    in its own session, a stop terminates its whole process group (pip's
    build helpers, git's transport) and kills what has not exited after a
    short grace, and the caller sees ``ComfyInstallCancelledError``. Output goes
    to temporary files rather than pipes, so a chatty command never blocks on
    a full pipe while it is polled.

    Args:
        stop: Set by the worker when the install must end now.

    Returns:
        A runner accepting the keyword arguments the installer passes to
        ``subprocess.run``.
    """

    def run(
        args: Sequence[str],
        *,
        capture_output: bool = False,
        text: bool = True,
        timeout: float | None = None,
        check: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del text  # Output is always decoded; the installer asks for text.
        if stop.is_set():
            raise ComfyInstallCancelledError("the install was stopped before its next command")
        command = list(args)
        deadline = None if timeout is None else time.monotonic() + timeout
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            if sys.platform == "win32":
                process = subprocess.Popen(
                    command,
                    stdout=stdout_file if capture_output else None,
                    stderr=stderr_file if capture_output else None,
                    env=None if env is None else dict(env),
                    creationflags=(
                        subprocess.CREATE_NEW_PROCESS_GROUP | WINDOWS_CREATE_SUSPENDED
                    ),
                )
                attach_windows_process_job(
                    process, kill_on_close=True, resume=True
                )
            else:
                process = subprocess.Popen(
                    command,
                    stdout=stdout_file if capture_output else None,
                    stderr=stderr_file if capture_output else None,
                    env=None if env is None else dict(env),
                    start_new_session=True,
                )
            try:
                while True:
                    try:
                        returncode = process.wait(timeout=_STOP_POLL_SECONDS)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    if stop.is_set():
                        _end_process_group(process)
                        raise ComfyInstallCancelledError(
                            "the worker that asked for the install is shutting down"
                        ) from None
                    if deadline is not None and time.monotonic() >= deadline:
                        _end_process_group(process)
                        raise subprocess.TimeoutExpired(command, timeout or 0.0)
            finally:
                release_windows_process_job(process, terminate=True)
            _ = stdout_file.seek(0)
            _ = stderr_file.seek(0)
            stdout = stdout_file.read().decode(errors="replace") if capture_output else ""
            stderr = stderr_file.read().decode(errors="replace") if capture_output else ""
        completed = subprocess.CompletedProcess(command, returncode, stdout, stderr)
        if check:
            completed.check_returncode()
        return completed

    _RUNNER_STOPS[run] = stop
    return run


def _remove_abandoned_staging(
    variants: Sequence[EngineVariant], *, platform_name: str | None = None
) -> None:
    """Delete staging trees an interrupted install left beside its target.

    A node restarted mid-install leaves a staging tree of several gigabytes.
    Only trees older than any live install could be are removed, so a
    concurrent install in another process (``skulk doctor --fix``) keeps its own.
    """
    machine = normalize_comfy_machine(platform_module.machine())
    cutoff = time.time() - _ABANDONED_STAGING_SECONDS
    for variant in variants:
        target = managed_comfy_root(
            variant, machine, platform_name=platform_name
        )
        if not target.parent.is_dir():
            continue
        for staging in target.parent.glob(f".{target.name}-*"):
            try:
                abandoned = staging.is_dir() and staging.stat().st_mtime < cutoff
            except OSError:
                continue
            if abandoned:
                logger.info(f"Removing an interrupted video engine install at {staging}")
                shutil.rmtree(staging, ignore_errors=True)


def _verify_gpu(
    root: Path, run: Runner, *, platform_name: str | None = None
) -> None:
    """Fail an install whose torch cannot see this node's GPU (an old driver)."""
    probe = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"
    _run(
        run,
        [str(comfy_interpreter(root, platform_name=platform_name)), "-c", probe],
        timeout=_GPU_CHECK_TIMEOUT_SECONDS,
        what="ComfyUI GPU check",
    )


def install_comfy_on_demand(
    facts: NodeFacts,
    *,
    run: Runner = subprocess.run,
) -> Path:
    """Install the managed ComfyUI engine because a video model was placed here.

    Serialized per process, so concurrent placements share one install. An
    install already on disk is wired without downloading. Otherwise the node's
    eligibility is checked again, free disk space is required, each eligible
    variant is provisioned in turn, and the new environment must see the GPU
    before ``SKULK_COMFY_BIN`` and ``SKULK_COMFY_ROOT`` are exported; an
    install that fails the GPU check is removed. ``skulk doctor --fix`` uses
    the same path.

    Args:
        facts: This node's current facts.
        run: Subprocess runner; the worker passes ``stoppable_runner``.

    Returns:
        The install root.

    Raises:
        ComfyInstallError: The install could not complete; ``step`` names where.
        ComfyInstallCancelledError: ``run`` was stopped; nothing is left installed.
    """
    with _INSTALL_LOCK:
        existing = managed_comfy_install(facts)
        if existing is not None:
            return _export(existing, platform_name=facts.platform)
        variants = comfy_on_demand_variants(facts)
        if not variants:
            raise ComfyInstallError(
                "the eligibility check", "this node cannot install the video engine"
            )
        SKULK_ENGINES_DIR.mkdir(parents=True, exist_ok=True)
        _remove_abandoned_staging(variants, platform_name=facts.platform)
        free = shutil.disk_usage(SKULK_ENGINES_DIR).free
        if free < COMFY_INSTALL_FREE_BYTES:
            raise ComfyInstallError(
                "the disk-space check",
                f"{free / 1024**3:.1f} GB free, "
                f"{COMFY_INSTALL_FREE_BYTES / 1024**3:.0f} GB needed",
            )
        last_error: Exception | None = None
        for variant in variants:
            logger.info(
                f"Installing the video engine (ComfyUI {COMFY_PIN[:8]}, {variant}) "
                "because a video model was placed on this node"
            )
            try:
                root = provision_comfy(
                    variant, run=run, platform_name=facts.platform
                )
            except ComfyInstallCancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - try the next variant
                logger.warning(f"ComfyUI {variant} install failed: {error}")
                last_error = error
                continue
            try:
                _verify_gpu(root, run, platform_name=facts.platform)
            except ComfyInstallCancelledError:
                # An unchecked install must not stay: startup would wire it.
                shutil.rmtree(root, ignore_errors=True)
                raise
            except RuntimeError as error:
                # Startup wires any complete install on disk without checking
                # it again, so an engine that cannot see the GPU must not stay.
                shutil.rmtree(root, ignore_errors=True)
                raise ComfyInstallError(
                    "the GPU check",
                    "the installed engine cannot use this node's GPU",
                ) from error
            logger.info(f"Video engine installed at {root}")
            return _export(root, platform_name=facts.platform)
        raise ComfyInstallError(
            "the engine download and install",
            str(last_error) if last_error is not None else "no variant installed",
        ) from last_error


def installed_managed_comfy(resolved_backend: str | None) -> tuple[Path, Path] | None:
    """The interpreter and checkout of a managed install already on disk.

    The comfy runner process starts before an on-demand install finishes, so
    it cannot rely on the worker's exported environment and looks the install
    up on disk instead. ``comfy-cuda`` and ``comfy-rocm`` name their variant;
    any other value tries both.

    Args:
        resolved_backend: The shard's stamped backend tag, if any.

    Returns:
        ``(interpreter, checkout)`` of a complete install, or ``None``.
    """
    machine = normalize_comfy_machine(platform_module.machine())
    variants: tuple[EngineVariant, ...]
    if resolved_backend == "comfy-cuda":
        variants = ("cuda",)
    elif resolved_backend == "comfy-rocm":
        variants = ("rocm",)
    else:
        variants = ("cuda", "rocm")
    for variant in variants:
        root = _existing_install(variant, machine)
        if root is not None:
            return comfy_interpreter(root), comfy_checkout(root)
    return None
