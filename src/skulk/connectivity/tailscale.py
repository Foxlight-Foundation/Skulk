# pyright: reportAny=false
"""Tailscale connectivity helpers.

Queries the local ``tailscale status --json`` output to discover whether
tailscaled is running, the node's Tailscale IP, and tailnet membership.  The
module is intentionally thin — it does not manage Tailscale, only reads its
state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from ipaddress import ip_address
from typing import Any, cast, final

from loguru import logger
from pydantic import Field

from skulk.utils.pydantic_ext import FrozenModel

# Common locations of the `tailscale` CLI. We resolve the binary explicitly
# rather than relying on PATH, because Skulk is frequently launched from a
# context with a minimal PATH (launchd agent, ssh, systemd) that does not
# include /usr/local/bin where the standalone macOS installer puts it.
_TAILSCALE_BINARY_CANDIDATES = (
    "/usr/local/bin/tailscale",
    "/opt/homebrew/bin/tailscale",
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    "/usr/bin/tailscale",  # common on Linux
    r"C:\Program Files\Tailscale\tailscale.exe",  # standard Windows MSI install
)


def _resolve_tailscale_binary() -> str | None:
    """Return a path to the ``tailscale`` CLI, or ``None`` if not found.

    Prefers a PATH lookup (honours a user's custom install) and falls back to
    well-known install locations.
    """
    found = shutil.which("tailscale")
    if found:
        return found
    return next(
        (
            path
            for path in _TAILSCALE_BINARY_CANDIDATES
            if os.path.isfile(path) and os.access(path, os.X_OK)
        ),
        None,
    )


@final
class TailscaleStatus(FrozenModel):
    """Snapshot of the local node's Tailscale connectivity state.

    All fields except ``running`` are ``None`` when tailscaled is not running
    or is not installed.

    Attributes:
        running: ``True`` only when tailscaled reports ``BackendState ==
            "Running"``.
        self_ip: The node's Tailscale IPv4 address (``100.x.x.x`` range).
            ``None`` when not running or not assigned.
        hostname: The node's hostname as registered in the tailnet.
        dns_name: The node's fully-qualified Tailscale MagicDNS name, e.g.
            ``my-node.tailnet-abc.ts.net``.  Trailing dot stripped.
        tailnet: The tailnet name derived from ``dns_name``, e.g.
            ``tailnet-abc.ts.net``.  ``None`` when dns_name is absent or
            cannot be parsed.
        version: The tailscale client version string.
        peer_ips: The Tailscale IPv4 (``100.x``) addresses of all other nodes
            in the tailnet. Used to auto-populate libp2p bootstrap peers so a
            Tailscale cluster needs no hand-maintained IP list — non-Skulk peers
            simply fail the private-network handshake and are ignored.
    """

    running: bool = Field(description="True when tailscaled reports BackendState == 'Running'.")
    self_ip: str | None = Field(default=None, description="Node's Tailscale IPv4 address (100.x.x.x).")
    hostname: str | None = Field(default=None, description="Node hostname in the tailnet.")
    dns_name: str | None = Field(default=None, description="Fully-qualified Tailscale MagicDNS name.")
    tailnet: str | None = Field(default=None, description="Tailnet name derived from dns_name.")
    version: str | None = Field(default=None, description="Tailscale client version string.")
    peer_ips: list[str] = Field(
        default_factory=list,
        description="Tailscale IPv4 addresses (100.x) of other tailnet nodes.",
    )


def parse_status_json(raw: dict[str, Any]) -> TailscaleStatus:
    """Parse a ``tailscale status --json`` dict into a ``TailscaleStatus``.

    Handles missing keys gracefully — any absent field produces ``None``.
    """

    running = raw.get("BackendState") == "Running"

    self_node: dict[str, Any] = raw.get("Self") or {}
    tailscale_ips: list[str] = self_node.get("TailscaleIPs") or []
    self_ip = next(
        (ip for ip in tailscale_ips if ip.startswith("100.")),
        None,
    )

    hostname: str | None = self_node.get("HostName") or None

    raw_dns = self_node.get("DNSName") or None
    dns_name = raw_dns.rstrip(".") if raw_dns else None

    tailnet: str | None = None
    if dns_name:
        # "my-node.tailnet-abc.ts.net" → strip "my-node." prefix
        parts = dns_name.split(".", 1)
        tailnet = parts[1] if len(parts) == 2 else None

    version: str | None = raw.get("Version") or None

    # Collect every peer's first Tailscale IPv4 (100.x) address. The "Peer" map
    # is keyed by node public key; each value carries that peer's TailscaleIPs.
    peers: dict[str, Any] = raw.get("Peer") or {}
    peer_ips: list[str] = []
    for key in peers:
        peer: dict[str, Any] = peers.get(key) or {}
        ips: list[str] = peer.get("TailscaleIPs") or []
        peer_ip = next((ip for ip in ips if ip.startswith("100.")), None)
        if peer_ip is not None:
            peer_ips.append(peer_ip)

    return TailscaleStatus(
        running=running,
        self_ip=self_ip,
        hostname=hostname,
        dns_name=dns_name,
        tailnet=tailnet,
        version=version,
        peer_ips=peer_ips,
    )


async def _kill_and_reap(process: asyncio.subprocess.Process | None) -> None:
    """Kill and reap a probe subprocess that outlived its timeout.

    Without this, a hung ``tailscale status`` child would linger as an orphan
    after the probe gives up — and the polled diagnostics path re-probes on a
    TTL, accumulating one stuck subprocess per expiry. The reap wait is
    bounded so an unkillable child can't stall the caller.
    """
    if process is None or process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(TimeoutError):
        _ = await asyncio.wait_for(process.wait(), timeout=1.0)


async def query_tailscale_status() -> TailscaleStatus:
    """Query tailscaled and return the node's current Tailscale state.

    Runs ``tailscale status --json`` as a subprocess.  Returns a
    ``TailscaleStatus`` with ``running=False`` on any error: tailscale not
    installed, tailscaled not running, or the command timing out.
    """

    _not_running = TailscaleStatus(running=False)

    binary = _resolve_tailscale_binary()
    if binary is None:
        logger.debug("tailscale binary not found; Tailscale not installed")
        return _not_running

    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(
                binary,
                "status",
                "--json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            ),
            timeout=3.0,
        )
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=3.0)
    except FileNotFoundError:
        logger.debug("tailscale binary not found; Tailscale not installed")
        return _not_running
    except TimeoutError:
        logger.debug("tailscale status timed out")
        await _kill_and_reap(process)
        return _not_running
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"tailscale status failed: {exc}")
        await _kill_and_reap(process)
        return _not_running

    if process.returncode != 0:
        logger.debug(f"tailscale status exited {process.returncode}")
        return _not_running

    try:
        raw = json.loads(stdout)
    except json.JSONDecodeError as exc:
        logger.debug(f"tailscale status JSON parse error: {exc}")
        return _not_running

    return parse_status_json(raw)


async def is_tailscale_peer(peer_host: str) -> bool:
    """Return whether tailscaled identifies ``peer_host`` as a tailnet node.

    The CGNAT ranges used by Tailscale are not proof of tailnet membership:
    ordinary networks may also assign RFC 6598 addresses. This helper asks the
    local tailscaled authority to resolve the exact socket peer and then
    verifies that the returned node owns that address.

    Args:
        peer_host: Numeric IPv4 or IPv6 socket peer address.

    Returns:
        ``True`` only when ``tailscale whois`` succeeds and binds the exact
        address to an authorized tailnet node. Missing or unhealthy Tailscale
        installations fail closed.
    """

    try:
        peer_address = ip_address(peer_host)
    except ValueError:
        return False

    binary = _resolve_tailscale_binary()
    if binary is None:
        logger.debug("tailscale binary not found; cannot verify dashboard peer")
        return False

    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(
                binary,
                "whois",
                "--json",
                str(peer_address),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            ),
            timeout=3.0,
        )
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=3.0)
    except (FileNotFoundError, TimeoutError):
        await _kill_and_reap(process)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"tailscale peer verification failed: {exc}")
        await _kill_and_reap(process)
        return False

    if process.returncode != 0:
        return False

    try:
        raw_object = cast(object, json.loads(stdout))
    except json.JSONDecodeError:
        return False
    if not isinstance(raw_object, dict):
        return False
    raw = cast(dict[object, object], raw_object)
    node_object = raw.get("Node")
    if not isinstance(node_object, dict):
        return False
    node = cast(dict[object, object], node_object)
    # Current Tailscale `whois --json` responses omit MachineAuthorized for
    # valid peers. A successful local-daemon whois plus an exact address match
    # is the membership proof; when the optional field is present, still fail
    # closed unless it explicitly confirms authorization.
    if "MachineAuthorized" in node and node.get("MachineAuthorized") is not True:
        return False
    addresses_object = node.get("Addresses")
    if not isinstance(addresses_object, list):
        return False
    addresses = cast(list[object], addresses_object)
    for value in addresses:
        if not isinstance(value, str):
            continue
        candidate, _, _prefix_length = value.partition("/")
        try:
            if ip_address(candidate) == peer_address:
                return True
        except ValueError:
            continue
    return False
