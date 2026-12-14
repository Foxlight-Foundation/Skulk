# pyright: reportPrivateUsage=false, reportAny=false
"""ComfyUI provisioning: variant selection, staged install, gates, wiring."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import types
from pathlib import Path

import psutil
import pytest

import skulk.provisioning.comfy as comfy
from skulk.facts.testing import AMD_STRIX, NVIDIA_A40, make_facts, ok_bin
from skulk.provisioning.comfy import (
    RECORD_FILENAME,
    ComfyInstallCancelledError,
    ComfyInstallError,
    comfy_interpreter,
    comfy_on_demand_variants,
    dormant_comfy,
    ensure_comfy,
    install_comfy_on_demand,
    installed_managed_comfy,
    managed_comfy_install,
    provision_comfy,
    select_comfy_variant_chain,
    stoppable_runner,
)
from skulk.provisioning.manifest import (
    COMFY_PIN,
    COMFY_TORCH_WHEELS,
    WINDOWS_COMFY_TORCH_WHEELS,
    EngineVariant,
    PinnedWheel,
    wheel_set_digest,
)
from skulk.shared.backends import COMFY_BIN_ENV, COMFY_ROOT_ENV
from skulk.shared.types.node_facts import GpuDeviceFact
from skulk.utils.git_checkout import read_checkout_head


@pytest.fixture(autouse=True)
def isolated_comfy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(comfy, "SKULK_ENGINES_DIR", tmp_path / "engines")
    monkeypatch.setattr(comfy.platform_module, "machine", lambda: "aarch64")
    monkeypatch.setattr(comfy, "_video_models_enabled", lambda: True)
    monkeypatch.delenv(COMFY_BIN_ENV, raising=False)
    monkeypatch.delenv(COMFY_ROOT_ENV, raising=False)
    monkeypatch.delenv("SKULK_NO_ENGINE_AUTOPROVISION", raising=False)
    monkeypatch.setattr(comfy, "_require_tool", _fake_tool)
    monkeypatch.setattr(comfy, "_tool_path", _fake_tool)


def _fake_tool(name: str) -> str:
    return f"/fake/bin/{name}"


def test_manifest_records_hashed_cu130_and_rocm10_wheel_sets() -> None:
    assert set(COMFY_TORCH_WHEELS) == {("aarch64", "cuda"), ("x86_64", "cuda"), ("x86_64", "rocm")}
    assert len(COMFY_PIN) == 40
    for (_machine, variant), wheels in COMFY_TORCH_WHEELS.items():
        for wheel in wheels:
            assert len(wheel.sha256) == 64
            assert wheel.requirement().endswith(f"--hash=sha256:{wheel.sha256}")
            assert wheel.constraint() == f"{wheel.name}=={wheel.version}"
        if variant == "cuda":
            assert [wheel.name for wheel in wheels] == ["torch", "torchvision", "torchaudio"]
            for wheel in wheels:
                assert wheel.version.endswith("+cu130") and wheel.channel is None
                assert wheel.filename.startswith(f"{wheel.name}-") and "cp313" in wheel.filename
                assert wheel.url().startswith("https://download.pytorch.org/whl/cu130/")
        else:
            # AMD's channel: the rocm runtime packages first, then torch with its
            # gfx1151 device packages, one directory per package, one channel root.
            names = [wheel.name for wheel in wheels]
            assert names[:5] == ["rocm", "rocm-bootstrap", "rocm-sdk-core", "rocm-sdk-libraries", "rocm-sdk-device-gfx1151"]
            assert {"torch", "amd-torch-device-gfx1151", "amd-torch-device-gfx115x", "torchvision", "torchaudio", "triton"} <= set(names)
            for wheel in wheels:
                assert wheel.url() == f"https://stable.repo.amd.com/rocm/whl-next/{wheel.name}/{wheel.filename}"
                assert wheel.channel == "https://stable.repo.amd.com/rocm/whl-next"
            torch = next(wheel for wheel in wheels if wheel.name == "torch")
            assert torch.version == "2.13.0+rocm10.0.0" and "cp313" in torch.filename
    digests = {key: wheel_set_digest(wheels) for key, wheels in COMFY_TORCH_WHEELS.items()}
    assert len(set(digests.values())) == 3 and all(len(digest) == 64 for digest in digests.values())


def _root(tmp_path: Path, machine: str, variant: EngineVariant) -> Path:
    digest = wheel_set_digest(COMFY_TORCH_WHEELS[(machine, variant)])[:12]
    return tmp_path / "engines" / "comfy" / COMFY_PIN / f"{variant}-{digest}"


def test_variant_chain_needs_linux_a_gpu_and_a_recorded_wheel_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert select_comfy_variant_chain(make_facts(gpus=(NVIDIA_A40,))) == ("cuda",)
    # The ROCm wheel set is published for x86_64 only, so an aarch64 AMD node
    # is offered nothing rather than an environment that cannot drive its GPU.
    assert select_comfy_variant_chain(make_facts(gpus=(AMD_STRIX,))) == ()
    monkeypatch.setattr(comfy.platform_module, "machine", lambda: "x86_64")
    assert select_comfy_variant_chain(make_facts(gpus=(AMD_STRIX,))) == ("rocm",)
    assert select_comfy_variant_chain(make_facts(gpus=(NVIDIA_A40,))) == ("cuda",)
    monkeypatch.setattr(comfy.platform_module, "machine", lambda: "aarch64")
    assert select_comfy_variant_chain(make_facts()) == ()
    assert select_comfy_variant_chain(make_facts(platform="darwin", gpus=(NVIDIA_A40,))) == ()
    monkeypatch.setattr(comfy.platform_module, "machine", lambda: "riscv64")
    assert select_comfy_variant_chain(make_facts(gpus=(NVIDIA_A40,))) == ()


class _FakeRun:
    """Stands in for subprocess.run: records commands and fakes their effects."""

    def __init__(
        self,
        *,
        head: str = COMFY_PIN,
        fail_on: str | None = None,
        platform_name: str | None = None,
    ) -> None:
        self.commands: list[list[str]] = []
        self.head = head
        self.fail_on = fail_on
        self.platform_name = platform_name

    def __call__(self, args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(args)
        joined = " ".join(args)
        if self.fail_on is not None and self.fail_on in joined:
            return subprocess.CompletedProcess(args, 1, "", "boom")
        if args[1] == "clone":
            checkout = Path(args[-1])
            checkout.mkdir(parents=True)
            (checkout / "requirements.txt").write_text("torch\naiohttp\n")
        elif args[1] == "-C" and args[3] == "checkout":
            (Path(args[2]) / "main.py").write_text("# comfy\n")
        elif args[1] == "-C" and args[3] == "rev-parse":
            return subprocess.CompletedProcess(args, 0, self.head + "\n", "")
        elif args[1] == "venv":
            effective = self.platform_name or sys.platform
            binary = (
                Path(args[-1]) / "Scripts" / "python.exe"
                if effective == "win32"
                else Path(args[-1]) / "bin" / "python"
            )
            binary.parent.mkdir(parents=True)
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)
        elif args[1:3] == ["pip", "freeze"]:
            return subprocess.CompletedProcess(args, 0, "torch==2.14.0+cu130\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")


def test_provision_builds_the_install_in_order_and_records_it(tmp_path: Path) -> None:
    run = _FakeRun(platform_name="linux")
    root = provision_comfy("cuda", run=run, platform_name="linux")
    assert root == _root(tmp_path, "aarch64", "cuda")
    assert (root / "ComfyUI" / "main.py").is_file()
    assert (root / "venv" / "bin" / "python").is_file()
    record = json.loads((root / RECORD_FILENAME).read_text())
    assert record["pin"] == COMFY_PIN and record["variant"] == "cuda"
    assert record["wheelSetDigest"] == wheel_set_digest(COMFY_TORCH_WHEELS[("aarch64", "cuda")])
    assert [entry["filename"] for entry in record["wheels"]] == [
        wheel.filename for wheel in COMFY_TORCH_WHEELS[("aarch64", "cuda")]
    ]
    assert (root / "freeze.txt").read_text().startswith("torch==")
    verbs = [tuple(command[1:4]) for command in run.commands]
    assert verbs[0][0] == "clone" and "--filter=blob:none" in run.commands[0]
    assert verbs[1][1:] == ("checkout",) or verbs[1][2] == "checkout"
    assert run.commands[2][3] == "rev-parse"
    assert run.commands[3][1] == "venv" and "3.13" in run.commands[3]
    torch_install = run.commands[4]
    assert "--require-hashes" in torch_install and "--no-deps" in torch_install
    # The staging tree was renamed into place, so the files the commands named
    # now live under the final root.
    requirements = (root / "torch-requirements.txt").read_text()
    assert all(f"--hash=sha256:{wheel.sha256}" in requirements for wheel in COMFY_TORCH_WHEELS[("aarch64", "cuda")])
    comfy_install = run.commands[5]
    assert "--extra-index-url" in comfy_install and "-c" in comfy_install
    assert comfy_install[comfy_install.index("--extra-index-url") + 1] == "https://download.pytorch.org/whl/cu130"
    assert "torch==2.14.0+cu130" in (root / "torch-constraints.txt").read_text()
    assert run.commands[6][1:3] == ["pip", "freeze"]
    # Idempotent: a complete install runs nothing.
    again = _FakeRun(platform_name="linux")
    assert provision_comfy("cuda", run=again, platform_name="linux") == root and again.commands == []


def test_provision_refuses_a_checkout_off_the_pin(tmp_path: Path) -> None:
    run = _FakeRun(head="0" * 40, platform_name="linux")
    with pytest.raises(RuntimeError, match="not the pinned"):
        provision_comfy("cuda", run=run, platform_name="linux")
    assert not _root(tmp_path, "aarch64", "cuda").exists()
    assert list((tmp_path / "engines" / "comfy" / COMFY_PIN).iterdir()) == []


def test_provision_leaves_nothing_behind_when_an_install_step_fails(tmp_path: Path) -> None:
    run = _FakeRun(fail_on="--require-hashes", platform_name="linux")
    with pytest.raises(RuntimeError, match="pinned torch wheel install failed"):
        provision_comfy("cuda", run=run, platform_name="linux")
    assert list((tmp_path / "engines" / "comfy" / COMFY_PIN).iterdir()) == []


def test_provision_needs_a_recorded_wheel_set() -> None:
    # The fixture machine is aarch64, which has no ROCm wheel set.
    with pytest.raises(RuntimeError, match="no ComfyUI torch wheel set"):
        provision_comfy("rocm", run=_FakeRun(platform_name="linux"), platform_name="linux")


def test_provision_rocm_uses_the_amd_channel_and_its_own_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(comfy.platform_module, "machine", lambda: "x86_64")
    run = _FakeRun(platform_name="linux")
    root = provision_comfy("rocm", run=run, platform_name="linux")
    assert root == _root(tmp_path, "x86_64", "rocm")
    assert root != _root(tmp_path, "x86_64", "cuda")
    comfy_install = run.commands[5]
    assert comfy_install[comfy_install.index("--extra-index-url") + 1] == "https://stable.repo.amd.com/rocm/whl-next"
    requirements = (root / "torch-requirements.txt").read_text()
    assert "rocm10.0.0" in requirements and "cu130" not in requirements
    assert "rocm @ https://stable.repo.amd.com/rocm/whl-next/rocm/rocm-10.0.0.tar.gz --hash=sha256:" in requirements
    assert "torch==2.13.0+rocm10.0.0" in (root / "torch-constraints.txt").read_text()
    record = json.loads((root / RECORD_FILENAME).read_text())
    assert record["variant"] == "rocm" and record["machine"] == "x86_64"


def test_install_root_changes_with_the_wheel_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wheel-set change without a pin change keys a fresh install."""
    before = comfy.managed_comfy_root("cuda", "aarch64", platform_name="linux")
    wheels = COMFY_TORCH_WHEELS[("aarch64", "cuda")]
    changed = (wheels[0].model_copy(update={"sha256": "f" * 64}), *wheels[1:])
    monkeypatch.setitem(COMFY_TORCH_WHEELS, ("aarch64", "cuda"), changed)
    after = comfy.managed_comfy_root("cuda", "aarch64", platform_name="linux")
    assert before != after and before.parent == after.parent
    assert after.name.startswith("cuda-") and len(after.name) == len("cuda-") + 12


def test_ensure_honors_override_opt_out_and_the_video_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = make_facts(gpus=(NVIDIA_A40,))
    provision_comfy("cuda", run=_FakeRun(platform_name="linux"), platform_name="linux")
    # Even with an install on disk, an override or a closed gate wins.
    assert ensure_comfy(facts.model_copy(update={"comfy_binary": ok_bin(COMFY_BIN_ENV)})) is None
    # A half-set override is an operator decision too; never overwrite it.
    assert ensure_comfy(facts.model_copy(update={"comfy_root": "/opt/ComfyUI", "comfy_root_state": "ok"})) is None
    monkeypatch.setenv("SKULK_NO_ENGINE_AUTOPROVISION", "1")
    assert ensure_comfy(facts) is None
    monkeypatch.delenv("SKULK_NO_ENGINE_AUTOPROVISION")
    monkeypatch.setattr(comfy, "_video_models_enabled", lambda: False)
    assert ensure_comfy(facts) is None
    assert COMFY_BIN_ENV not in os.environ


def test_ensure_wires_only_an_existing_install(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_provision(variant: str, *, run: object = None) -> Path:
        calls.append(variant)
        raise AssertionError("startup must never download the video engine")

    facts = make_facts(gpus=(NVIDIA_A40,))
    monkeypatch.setattr(comfy, "provision_comfy", fake_provision)
    assert ensure_comfy(facts) is None
    # The module-level name is the real provisioner, imported before the patch.
    root = provision_comfy("cuda", run=_FakeRun(platform_name="linux"), platform_name="linux")
    assert dormant_comfy(facts) == root and managed_comfy_install(facts) == root
    assert COMFY_BIN_ENV not in os.environ
    assert ensure_comfy(facts) == root and calls == []
    assert os.environ[COMFY_BIN_ENV] == str(root / "venv" / "bin" / "python")
    assert os.environ[COMFY_ROOT_ENV] == str(root / "ComfyUI")


def test_sanitized_environment_drops_index_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UV_INDEX_URL", "https://mirror.example")
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://mirror.example")
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("KEEP_ME", "1")
    env = comfy.sanitized_index_environment()
    assert "UV_INDEX_URL" not in env and "PIP_EXTRA_INDEX_URL" not in env
    assert "UV_NO_INDEX" not in env and "PIP_NO_INDEX" not in env
    assert env["KEEP_ME"] == "1"


def test_pinned_wheel_requirement_shape() -> None:
    wheel = PinnedWheel(name="torch", version="1.0+cu130", filename="torch-1.0.whl", sha256="a" * 64, index="https://x/")
    assert wheel.url() == "https://x/torch-1.0.whl"
    assert wheel.requirement() == "torch @ https://x/torch-1.0.whl --hash=sha256:" + "a" * 64


def test_legacy_layout_install_is_reused_when_its_record_matches(tmp_path: Path) -> None:
    """An install made before roots carried the digest keeps serving after an upgrade."""
    legacy = tmp_path / "engines" / "comfy" / COMFY_PIN / "cuda"
    (legacy / "ComfyUI").mkdir(parents=True)
    (legacy / "ComfyUI" / "main.py").write_text("# comfy\n")
    binary = legacy / "venv" / "bin" / "python"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    wheels = COMFY_TORCH_WHEELS[("aarch64", "cuda")]
    (legacy / RECORD_FILENAME).write_text(
        json.dumps({"pin": COMFY_PIN, "variant": "cuda", "wheels": [{"filename": w.filename, "sha256": w.sha256} for w in wheels]})
    )
    assert managed_comfy_install(make_facts(gpus=(NVIDIA_A40,))) == legacy
    run = _FakeRun(platform_name="linux")
    assert provision_comfy("cuda", run=run, platform_name="linux") == legacy and run.commands == []
    # A legacy install built on other wheels is not this wheel set and is ignored.
    (legacy / RECORD_FILENAME).write_text(json.dumps({"pin": COMFY_PIN, "variant": "cuda", "wheels": [{"filename": "torch-old.whl", "sha256": "0" * 64}]}))
    assert managed_comfy_install(make_facts(gpus=(NVIDIA_A40,))) is None
    assert provision_comfy("cuda", run=_FakeRun(platform_name="linux"), platform_name="linux") == _root(tmp_path, "aarch64", "cuda")


def test_variant_chain_skips_amd_gpus_the_rocm_wheels_cannot_drive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comfy.platform_module, "machine", lambda: "x86_64")
    other_amd = AMD_STRIX.model_copy(update={"pci_device_id": "1002:744c"})
    assert select_comfy_variant_chain(make_facts(gpus=(other_amd,))) == ()
    assert select_comfy_variant_chain(make_facts(gpus=(AMD_STRIX,))) == ("rocm",)


def _no_uv(name: str) -> str | None:
    return None if name == "uv" else _fake_tool(name)


def test_on_demand_variants_require_every_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = make_facts(gpus=(NVIDIA_A40,))
    assert comfy_on_demand_variants(facts, environ={}) == ("cuda",)
    assert (
        comfy_on_demand_variants(
            facts, environ={"SKULK_NODE_PARTICIPATION": "management"}
        )
        == ()
    )
    assert (
        comfy_on_demand_variants(
            facts, environ={"SKULK_NO_ENGINE_AUTOPROVISION": "1"}
        )
        == ()
    )
    overridden = facts.model_copy(update={"comfy_binary": ok_bin(COMFY_BIN_ENV)})
    assert comfy_on_demand_variants(overridden, environ={}) == ()
    assert comfy_on_demand_variants(make_facts(), environ={}) == ()
    monkeypatch.setattr(comfy, "_tool_path", _no_uv)
    assert comfy_on_demand_variants(facts, environ={}) == ()
    monkeypatch.setattr(comfy, "_tool_path", _fake_tool)
    monkeypatch.setattr(comfy, "_video_models_enabled", lambda: False)
    assert comfy_on_demand_variants(facts, environ={}) == ()


def _eligible(monkeypatch: pytest.MonkeyPatch, *, free_bytes: int = 10**15) -> None:
    def disk_usage(_path: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(free=free_bytes)

    monkeypatch.setattr(comfy.shutil, "disk_usage", disk_usage)


def test_on_demand_install_provisions_checks_the_gpu_and_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _eligible(monkeypatch)
    run = _FakeRun(platform_name="linux")
    root = install_comfy_on_demand(make_facts(gpus=(NVIDIA_A40,)), run=run)
    assert os.environ[COMFY_BIN_ENV] == str(root / "venv" / "bin" / "python")
    assert os.environ[COMFY_ROOT_ENV] == str(root / "ComfyUI")
    assert any(
        len(args) > 2 and args[1] == "-c" and "torch.cuda.is_available" in args[2]
        for args in run.commands
    )


def test_on_demand_install_wires_an_existing_install_without_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _eligible(monkeypatch)
    root = provision_comfy("cuda", run=_FakeRun(platform_name="linux"), platform_name="linux")
    untouched = _FakeRun(fail_on="", platform_name="linux")
    assert install_comfy_on_demand(make_facts(gpus=(NVIDIA_A40,)), run=untouched) == root
    assert untouched.commands == []


@pytest.mark.parametrize(
    ("gpus", "free_bytes", "step"),
    [
        ((), 10**15, "the eligibility check"),
        ((NVIDIA_A40,), 1024**3, "the disk-space check"),
    ],
)
def test_on_demand_install_refuses_with_a_named_step(
    monkeypatch: pytest.MonkeyPatch,
    gpus: tuple[GpuDeviceFact, ...],
    free_bytes: int,
    step: str,
) -> None:
    _eligible(monkeypatch, free_bytes=free_bytes)
    with pytest.raises(ComfyInstallError) as raised:
        install_comfy_on_demand(
            make_facts(gpus=gpus),
            run=_FakeRun(),
        )
    assert raised.value.step == step
    assert COMFY_BIN_ENV not in os.environ


def test_on_demand_install_fails_the_gpu_check_on_an_unusable_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _eligible(monkeypatch)
    facts = make_facts(gpus=(NVIDIA_A40,))
    with pytest.raises(ComfyInstallError) as raised:
        install_comfy_on_demand(
            facts,
            run=_FakeRun(fail_on="torch.cuda.is_available", platform_name="linux"),
        )
    assert raised.value.step == "the GPU check"
    assert COMFY_BIN_ENV not in os.environ
    # Startup would wire a complete install without checking it again.
    assert managed_comfy_install(facts) is None


def test_on_demand_install_reports_a_failed_download(monkeypatch: pytest.MonkeyPatch) -> None:
    _eligible(monkeypatch)
    with pytest.raises(ComfyInstallError) as raised:
        install_comfy_on_demand(
            make_facts(gpus=(NVIDIA_A40,)),
            run=_FakeRun(fail_on="pip install", platform_name="linux"),
        )
    assert raised.value.step == "the engine download and install"


def test_on_demand_install_removes_only_abandoned_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _eligible(monkeypatch)
    target = comfy.managed_comfy_root("cuda", "aarch64", platform_name="linux")
    target.parent.mkdir(parents=True)
    abandoned = target.parent / f".{target.name}-interrupted"
    live = target.parent / f".{target.name}-running"
    for staging in (abandoned, live):
        (staging / "venv").mkdir(parents=True)
    stale = abandoned.stat().st_mtime - comfy._ABANDONED_STAGING_SECONDS - 60
    os.utime(abandoned, (stale, stale))

    install_comfy_on_demand(
        make_facts(gpus=(NVIDIA_A40,)), run=_FakeRun(platform_name="linux")
    )

    assert not abandoned.exists()
    assert live.is_dir()


def test_installed_managed_comfy_finds_the_install_for_its_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform == "win32":
        monkeypatch.setattr(comfy.platform_module, "machine", lambda: "AMD64")
    assert installed_managed_comfy("comfy-cuda") is None
    root = provision_comfy("cuda", run=_FakeRun())
    expected = (comfy_interpreter(root), root / "ComfyUI")
    assert installed_managed_comfy("comfy-cuda") == expected
    assert installed_managed_comfy(None) == expected
    assert installed_managed_comfy("comfy-rocm") is None


def test_uv_falls_back_to_the_bundled_package(monkeypatch: pytest.MonkeyPatch) -> None:
    def not_on_path(_name: str) -> None:
        return None

    monkeypatch.setattr(comfy.shutil, "which", not_on_path)
    bundled = types.ModuleType("uv")
    monkeypatch.setattr(bundled, "find_uv_bin", lambda: sys.executable, raising=False)
    monkeypatch.setitem(sys.modules, "uv", bundled)
    assert comfy._uv_executable() == sys.executable


class _StoppedRun(_FakeRun):
    """A fake runner whose command matching ``on`` is stopped mid-install."""

    def __init__(self, on: str) -> None:
        super().__init__(platform_name="linux")
        self.on = on

    def __call__(self, args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if self.on in " ".join(args):
            raise ComfyInstallCancelledError("stopped")
        return super().__call__(args, **kwargs)


def _staging_left(variant: EngineVariant = "cuda") -> list[Path]:
    target = comfy.managed_comfy_root(variant, "aarch64", platform_name="linux")
    return sorted(target.parent.glob(f".{target.name}-*")) if target.parent.is_dir() else []


def test_a_stopped_install_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    _eligible(monkeypatch)
    facts = make_facts(gpus=(NVIDIA_A40,))
    with pytest.raises(ComfyInstallCancelledError):
        install_comfy_on_demand(facts, run=_StoppedRun("pip install"))
    assert managed_comfy_install(facts) is None
    assert _staging_left() == []
    assert COMFY_BIN_ENV not in os.environ


def test_a_stop_during_the_gpu_check_removes_the_install(monkeypatch: pytest.MonkeyPatch) -> None:
    _eligible(monkeypatch)
    facts = make_facts(gpus=(NVIDIA_A40,))
    with pytest.raises(ComfyInstallCancelledError):
        install_comfy_on_demand(facts, run=_StoppedRun("torch.cuda.is_available"))
    assert managed_comfy_install(facts) is None


def test_stoppable_runner_runs_a_command_and_captures_its_output() -> None:
    run = stoppable_runner(threading.Event())
    completed = run(
        [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=None,
    )
    assert completed.returncode == 3
    assert completed.stdout == f"out{os.linesep}" and completed.stderr == f"err{os.linesep}"


def _process_gone(pid: int, within_seconds: float) -> bool:
    deadline = time.monotonic() + within_seconds
    while time.monotonic() < deadline:
        try:
            proc = psutil.Process(pid)
            if proc.status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.1)
    return False


def test_stoppable_runner_ends_the_whole_command_group_when_stopped(tmp_path: Path) -> None:
    stop = threading.Event()
    child_pid_file = tmp_path / "child.pid"
    script = (
        "import pathlib, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid)); "
        "time.sleep(120)"
    )
    timer = threading.Timer(1.0, stop.set)
    timer.start()
    began = time.monotonic()
    try:
        with pytest.raises(ComfyInstallCancelledError):
            stoppable_runner(stop)([sys.executable, "-c", script], capture_output=True, timeout=300)
    finally:
        timer.cancel()
    assert time.monotonic() - began < 30
    assert _process_gone(int(child_pid_file.read_text()), within_seconds=10)


def test_stoppable_runner_times_out_and_refuses_once_stopped() -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        stoppable_runner(threading.Event())(
            [sys.executable, "-c", "import time; time.sleep(120)"], capture_output=True, timeout=0.5
        )
    stopped = threading.Event()
    stopped.set()
    with pytest.raises(ComfyInstallCancelledError):
        stoppable_runner(stopped)([sys.executable, "-c", "print('never')"], capture_output=True)


def test_windows_manifest_and_gitless_archive_provisioning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert set(WINDOWS_COMFY_TORCH_WHEELS) == {("x86_64", "cuda")}
    win_wheels = WINDOWS_COMFY_TORCH_WHEELS[("x86_64", "cuda")]
    assert [wheel.name for wheel in win_wheels] == ["torch", "torchvision", "torchaudio"]
    assert all("win_amd64.whl" in wheel.filename and "cp313" in wheel.filename for wheel in win_wheels)
    assert wheel_set_digest(win_wheels) != wheel_set_digest(COMFY_TORCH_WHEELS[("x86_64", "cuda")])

    monkeypatch.setattr(comfy.platform_module, "machine", lambda: "AMD64")
    win_nvidia = make_facts(platform="win32", gpus=(NVIDIA_A40,))
    win_amd = make_facts(platform="win32", gpus=(AMD_STRIX,))
    assert select_comfy_variant_chain(win_nvidia) == ("cuda",)
    assert select_comfy_variant_chain(win_amd) == ()

    # Windows MSI nodes frequently lack git.exe; uv alone suffices and falls back
    # to the SHA-256-verified source archive while stamping .git/HEAD.
    def no_git(name: str) -> str | None:
        return None if name == "git" else "/fake/bin/uv.exe"

    monkeypatch.setattr(comfy, "_tool_path", no_git)
    assert comfy_on_demand_variants(win_nvidia, environ={}) == ("cuda",)
    assert comfy_on_demand_variants(make_facts(platform="linux", gpus=(NVIDIA_A40,)), environ={}) == ()

    buffer = io.BytesIO()
    prefix = f"ComfyUI-{COMFY_PIN}"
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for rel, content in (("main.py", b"# comfy\n"), ("requirements.txt", b"torch\n")):
            info = tarfile.TarInfo(f"{prefix}/{rel}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    archive_bytes = buffer.getvalue()
    archive_digest = hashlib.sha256(archive_bytes).hexdigest()
    monkeypatch.setattr(comfy, "COMFY_ARCHIVE_SHA256", archive_digest)
    def respond(_request: comfy.httpx.Request) -> comfy.httpx.Response:
        return comfy.httpx.Response(200, content=archive_bytes)

    transport = comfy.httpx.MockTransport(respond)
    original_client = comfy.httpx.Client

    def mock_client(*, timeout: comfy.httpx.Timeout) -> comfy.httpx.Client:
        return original_client(transport=transport, timeout=timeout)

    monkeypatch.setattr(comfy.httpx, "Client", mock_client)
    _eligible(monkeypatch)
    run = _FakeRun(platform_name="win32")
    root = install_comfy_on_demand(win_nvidia, run=run)
    assert os.environ[COMFY_BIN_ENV] == str(root / "venv" / "Scripts" / "python.exe")
    assert os.environ[COMFY_ROOT_ENV] == str(root / "ComfyUI")
    assert read_checkout_head(root / "ComfyUI") == COMFY_PIN


def test_packaged_windows_and_linux_bundle_uv_dependency() -> None:
    import tomllib
    from typing import cast

    from packaging.requirements import Requirement

    repo_root = Path(__file__).resolve().parents[4]
    with (repo_root / "pyproject.toml").open("rb") as stream:
        dependencies = cast(
            list[str],
            cast(dict[str, dict[str, object]], tomllib.load(stream))["project"][
                "dependencies"
            ],
        )
    uv_reqs = [
        Requirement(item) for item in dependencies if Requirement(item).name == "uv"
    ]
    assert len(uv_reqs) == 1
    marker = uv_reqs[0].marker
    assert marker is not None
    assert marker.evaluate({"sys_platform": "linux"})
    assert marker.evaluate({"sys_platform": "win32"})
    assert not marker.evaluate({"sys_platform": "darwin"})



