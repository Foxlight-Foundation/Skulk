# pyright: reportPrivateUsage=false, reportAny=false
"""Long prompts must not trip the Windows graphics timeout on Intel graphics."""

import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from skulk.shared.types.common import ModelId
from skulk.utils.info_gatherer.windows_gpu import DxgiAdapterReading
from skulk.worker.runner.llama_server import runner as runner_module
from skulk.worker.runner.llama_server.runner import Runner

_INTEL = 0x8086
_NVIDIA = 0x10DE
_AMD = 0x1002
_JOB_LIMIT = "GGML_VK_MAX_NODES_PER_SUBMIT"


def _adapter(vendor: int, dedicated: int = 0) -> DxgiAdapterReading:
    return DxgiAdapterReading(
        description="GPU",
        vendor_id=vendor,
        device_id=1,
        flags=0,
        dedicated_video_memory_bytes=dedicated,
        shared_system_memory_bytes=8 << 30,
        non_local_budget_bytes=(8 << 30) if dedicated else 0,
    )


def _launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    adapters: tuple[DxgiAdapterReading, ...],
    backend: str = "llama_server-vulkan",
) -> tuple[list[str], dict[str, str]]:
    """Spawn the chat server through the real launch path; return what it ran."""
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(runner_module.LLAMA_SERVER_BIN_ENV, str(binary))
    monkeypatch.setattr(runner_module, "read_dxgi_adapters", lambda: adapters)
    # Windows has no os.uname, and the runner tells the platforms apart by that.
    monkeypatch.delattr(runner_module.os, "uname", raising=False)

    def unbound(_process: object) -> None:
        return None

    monkeypatch.setattr(runner_module, "bind_server_to_runner_lifetime", unbound)
    ran: list[tuple[list[str], dict[str, str]]] = []

    class _Process:
        def __init__(self, cmd: list[str], **options: Any) -> None:
            ran.append((cmd, options["env"]))

    monkeypatch.setattr(runner_module.subprocess, "Popen", _Process)
    monkeypatch.setattr(runner_module.tempfile, "gettempdir", lambda: str(tmp_path))
    runner = Runner.__new__(Runner)
    runner.runner_id = cast(Any, "r1")
    runner._max_concurrency = 16
    runner._rpc_donor_endpoints = {}
    runner.shard_metadata = cast(
        Any,
        SimpleNamespace(
            model_card=SimpleNamespace(model_id=ModelId("org/chat-GGUF"), runtime=None),
            resolved_backend=backend,
            llama_server_settings=None,
        ),
    )
    runner._spawn_server(Path("/models/chat.gguf"), 32768, None, False)
    return ran[0]


def test_built_in_intel_graphics_get_small_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(_JOB_LIMIT, raising=False)
    cmd, env = _launch(monkeypatch, tmp_path, (_adapter(_INTEL),))
    assert cmd[cmd.index("--ubatch-size") + 1] == "128"
    assert env[_JOB_LIMIT] == "20"


def test_an_operator_job_limit_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(_JOB_LIMIT, "7")
    _, env = _launch(monkeypatch, tmp_path, (_adapter(_INTEL),))
    assert env[_JOB_LIMIT] == "7"


@pytest.mark.parametrize(
    ("adapters", "backend"),
    [
        # A dedicated card does the work, so the built-in graphics do not matter.
        ((_adapter(_INTEL), _adapter(_NVIDIA, 8 << 30)), "llama_server-vulkan"),
        ((_adapter(_INTEL, 12 << 30),), "llama_server-vulkan"),
        # llama.cpp already sizes jobs for slow AMD graphics.
        ((_adapter(_AMD),), "llama_server-vulkan"),
        # Off Windows there are no adapters to read.
        ((), "llama_server-vulkan"),
        ((_adapter(_INTEL),), "llama_server-cpu"),
        ((_adapter(_INTEL),), "llama_server-cuda"),
    ],
)
def test_every_other_machine_launches_as_before(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    adapters: tuple[DxgiAdapterReading, ...],
    backend: str,
) -> None:
    monkeypatch.delenv(_JOB_LIMIT, raising=False)
    cmd, env = _launch(monkeypatch, tmp_path, adapters, backend)
    assert "--ubatch-size" not in cmd
    assert _JOB_LIMIT not in env
