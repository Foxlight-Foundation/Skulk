# pyright: reportAny=false
"""Tests for TailscaleStatus JSON parsing."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from skulk.connectivity import tailscale as tailscale_module
from skulk.connectivity.tailscale import parse_status_json

_FULL_STATUS: dict[str, Any] = {
    "Version": "1.66.1-t82d4e3b99-g7b76cfb8f",
    "BackendState": "Running",
    "Self": {
        "HostName": "my-node",
        "DNSName": "my-node.tailnet-abc.ts.net.",
        "TailscaleIPs": ["100.101.102.103", "fd7a:115c:a1e0::1"],
    },
}


def test_running_status_parses_correctly() -> None:
    status = parse_status_json(_FULL_STATUS)
    assert status.running is True
    assert status.self_ip == "100.101.102.103"
    assert status.hostname == "my-node"
    assert status.dns_name == "my-node.tailnet-abc.ts.net"
    assert status.tailnet == "tailnet-abc.ts.net"
    assert status.version == "1.66.1-t82d4e3b99-g7b76cfb8f"


def test_dns_name_trailing_dot_stripped() -> None:
    self_override: dict[str, Any] = {**_FULL_STATUS["Self"], "DNSName": "my-node.tailnet-abc.ts.net."}
    raw: dict[str, Any] = {**_FULL_STATUS, "Self": self_override}
    status = parse_status_json(raw)
    assert status.dns_name == "my-node.tailnet-abc.ts.net"
    assert status.dns_name is not None and not status.dns_name.endswith(".")


def test_tailnet_derived_from_dns_name() -> None:
    self_override: dict[str, Any] = {**_FULL_STATUS["Self"], "DNSName": "myhost.example-corp.ts.net"}
    raw: dict[str, Any] = {**_FULL_STATUS, "Self": self_override}
    status = parse_status_json(raw)
    assert status.tailnet == "example-corp.ts.net"


def test_not_running_returns_running_false() -> None:
    raw: dict[str, Any] = {"BackendState": "Stopped", "Self": {}}
    status = parse_status_json(raw)
    assert status.running is False


def test_missing_self_returns_nones() -> None:
    raw: dict[str, Any] = {"BackendState": "Running"}
    status = parse_status_json(raw)
    assert status.running is True
    assert status.self_ip is None
    assert status.hostname is None
    assert status.dns_name is None
    assert status.tailnet is None


def test_peer_ips_collected_from_peer_map() -> None:
    raw: dict[str, Any] = {
        "BackendState": "Running",
        "Self": {"TailscaleIPs": ["100.64.0.1"]},
        "Peer": {
            "keyA": {"TailscaleIPs": ["100.64.0.2", "fd7a::2"]},
            "keyB": {"TailscaleIPs": ["100.64.0.3"]},
        },
    }
    status = parse_status_json(raw)
    assert status.peer_ips == ["100.64.0.2", "100.64.0.3"]


def test_peer_ips_empty_when_no_peers() -> None:
    raw: dict[str, Any] = {"BackendState": "Running", "Self": {}}
    assert parse_status_json(raw).peer_ips == []


class _HungProcess:
    """Stand-in for a ``tailscale status`` child whose communicate() hangs.

    Raising TimeoutError from communicate() models the probe's wait_for
    expiring while the child is still alive (returncode None).
    """

    def __init__(self) -> None:
        self.killed = False
        self.returncode: int | None = None

    async def communicate(self) -> tuple[bytes, bytes]:
        raise TimeoutError

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return -9


async def test_hung_probe_child_is_killed_and_reaped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A probe timeout must not orphan the child: the TTL-polled diagnostics
    path would otherwise leak one stuck subprocess per cache expiry."""
    process = _HungProcess()

    async def fake_exec(*_args: object, **_kwargs: object) -> _HungProcess:
        return process

    monkeypatch.setattr(tailscale_module, "_resolve_tailscale_binary", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await tailscale_module.query_tailscale_status()

    assert status.running is False
    assert process.killed is True


class _CompletedProcess:
    """Completed subprocess fixture with one deterministic JSON payload."""

    def __init__(self, payload: object, *, returncode: int = 0) -> None:
        self.returncode = returncode
        self._stdout = json.dumps(payload).encode()

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, b""


async def test_tailscale_peer_requires_exact_whois_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful whois must bind the exact socket address to its node."""

    payload = {
        "Node": {
            "MachineAuthorized": True,
            "Addresses": ["100.101.102.103/32", "fd7a:115c:a1e0::1/128"],
        }
    }

    async def fake_exec(*args: object, **_kwargs: object) -> _CompletedProcess:
        assert args[1:4] == ("whois", "--json", "100.101.102.103")
        return _CompletedProcess(payload)

    monkeypatch.setattr(tailscale_module, "_resolve_tailscale_binary", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    assert await tailscale_module.is_tailscale_peer("100.101.102.103") is True


async def test_tailscale_peer_rejects_cgnat_address_not_owned_by_whois_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CGNAT address membership alone never grants dashboard authority."""

    async def fake_exec(*_args: object, **_kwargs: object) -> _CompletedProcess:
        return _CompletedProcess(
            {
                "Node": {
                    "MachineAuthorized": True,
                    "Addresses": ["100.101.102.103/32"],
                }
            }
        )

    monkeypatch.setattr(tailscale_module, "_resolve_tailscale_binary", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    assert await tailscale_module.is_tailscale_peer("100.64.0.9") is False


async def test_tailscale_peer_accepts_whois_schema_without_machine_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Current whois schemas omit MachineAuthorized for valid peers."""

    async def fake_exec(*_args: object, **_kwargs: object) -> _CompletedProcess:
        return _CompletedProcess(
            {
                "Node": {
                    "Addresses": ["100.101.102.103/32"],
                }
            }
        )

    monkeypatch.setattr(tailscale_module, "_resolve_tailscale_binary", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    assert await tailscale_module.is_tailscale_peer("100.101.102.103") is True


async def test_tailscale_peer_rejects_explicitly_unauthorized_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit negative authorization result always fails closed."""

    async def fake_exec(*_args: object, **_kwargs: object) -> _CompletedProcess:
        return _CompletedProcess(
            {
                "Node": {
                    "MachineAuthorized": False,
                    "Addresses": ["100.101.102.103/32"],
                }
            }
        )

    monkeypatch.setattr(tailscale_module, "_resolve_tailscale_binary", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    assert await tailscale_module.is_tailscale_peer("100.101.102.103") is False


def test_resolve_tailscale_binary_includes_windows_default_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows MSI installs place tailscale.exe under Program Files."""
    win_path = r"C:\Program Files\Tailscale\tailscale.exe"
    assert win_path in tailscale_module._TAILSCALE_BINARY_CANDIDATES  # pyright: ignore[reportPrivateUsage]

    def no_which(_name: str) -> str | None:
        return None

    def is_win_file(path: str) -> bool:
        return path == win_path

    def can_exec(path: str, _mode: int) -> bool:
        return path == win_path

    monkeypatch.setattr(tailscale_module.shutil, "which", no_which)
    monkeypatch.setattr(tailscale_module.os.path, "isfile", is_win_file)
    monkeypatch.setattr(tailscale_module.os, "access", can_exec)
    assert tailscale_module._resolve_tailscale_binary() == win_path  # pyright: ignore[reportPrivateUsage]
