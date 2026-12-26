import contextlib
import os
import re
import shutil
import sys
import time
import tomllib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Self, cast

import anyio
import psutil
from anyio import (
    BrokenResourceError,
    ClosedResourceError,
    fail_after,
    open_process,
    to_thread,
)
from anyio.streams.buffered import BufferedByteReceiveStream
from loguru import logger
from pydantic import UUID4, Field, ValidationError, field_serializer, field_validator

from skulk.operator.identity import OperatorIdentityRepository
from skulk.routing.zenoh_status import ZenohPeerSampler
from skulk.shared.constants import SKULK_CONFIG_FILE, SKULK_MODELS_DIR
from skulk.shared.types.capability_nodes import (
    MAX_CAPABILITY_NODES_PER_HOST,
    CapabilityNodeSummary,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import (
    DiskUsage,
    MachMemoryCategories,
    MemoryUsage,
    NetworkInterfaceInfo,
    NodeDataTransport,
    NodeResources,
    ThunderboltBridgeStatus,
    gpu_wireable_memory_bytes,
    parse_vm_stat_output,
)
from skulk.shared.types.thunderbolt import (
    ThunderboltConnection,
    ThunderboltConnectivity,
    ThunderboltIdentifier,
)
from skulk.shared.version import get_skulk_version
from skulk.utils.channels import Sender
from skulk.utils.git_checkout import find_checkout_root, read_checkout_head
from skulk.utils.pydantic_ext import TaggedModel
from skulk.utils.task_group import TaskGroup

from .linux_accelerator import reported_amd_gpu_device
from .linux_gpu import (
    LinuxGpuMetrics,
    read_system_profile,
)
from .mactop import MacmonMetrics, MactopMetrics
from .nvidia_gpu import (
    has_nvidia_gpu,
    load_nvml,
    prefer_nvidia_telemetry,
)
from .nvidia_gpu import read_system_profile as read_nvidia_system_profile
from .system_info import (
    get_friendly_name,
    get_model_and_chip,
    get_network_interfaces,
    get_os_build_version,
    get_os_version,
)
from .windows_gpu import (
    WindowsGpuTelemetrySampler,
    dxgi_vendor,
    is_unified_dxgi_adapter,
    preferred_gpu_telemetry_vendor,
    read_dxgi_system_profile,
    select_primary_dxgi_adapter,
)

IS_DARWIN = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")
IS_WINDOWS = sys.platform == "win32"

_MACTOP_SILENCE_SECONDS = 30.0
"""Shortest silence after which a running mactop counts as stuck."""

_MACTOP_RESTART_CAP_SECONDS = 10.0
"""Longest wait before trying a failing mactop again."""

_HOMEBREW_MACTOP_PATHS: tuple[str, ...] = (
    "/opt/homebrew/bin/mactop",
    "/usr/local/bin/mactop",
)


_vm_stat_failure_logged = False


def _is_executable_file(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def find_mactop_path(
    *,
    which: Callable[[str], str | None] = shutil.which,
    is_executable: Callable[[str], bool] = _is_executable_file,
) -> str | None:
    """Return the mactop executable path, including standard Homebrew prefixes.

    Args:
        which: Executable lookup function, injectable for tests.
        is_executable: Predicate used for absolute fallback candidates.

    Returns:
        The path to an executable ``mactop`` binary, or ``None`` when unavailable.
    """
    found = which("mactop")
    if found is not None:
        return found

    # Skulk is often launched by SSH/launchd with a minimal PATH. Homebrew's
    # standard prefixes still carry mactop there, and losing it silently drops
    # the dashboard's GPU/temp/power telemetry to unknown.
    for candidate in _HOMEBREW_MACTOP_PATHS:
        if is_executable(candidate):
            return candidate
    return None


async def _psutil_memory_sample(*, override_memory: int | None) -> MemoryUsage:
    """One psutil memory sample whose ``ram_available`` matches the load guard.

    On macOS the worker's pre-spawn guard checks the GPU-wireable figure
    (``MemoryUsage.from_local_gpu_wireable``), and the mactop telemetry path
    gossips that same figure. Without mactop this psutil fallback used to
    gossip psutil's ``available`` (free + inactive), which counts inactive
    anonymous pages as free. The master then placed models the node's own
    guard refused, and the refusal re-placed them across extra nodes (seen on
    a fresh 24 GB Mac with no mactop: 15.6 GiB needed, 13.8 GiB wireable).
    Gossiping the wireable figure keeps placement, context sizing and the
    guard on one number. An explicit ``OVERRIDE_MEMORY_MB`` still wins, and a
    failed ``vm_stat`` read keeps psutil's figure rather than dropping the
    sample.

    Args:
        override_memory: Operator override for ``ram_available`` in bytes, or
            ``None`` to measure.

    Returns:
        The memory sample to gossip.
    """
    if override_memory is None and IS_DARWIN:
        categories = await _read_mach_memory_categories()
        if categories is not None:
            override_memory = gpu_wireable_memory_bytes(
                int(psutil.virtual_memory().total), categories
            )
    return MemoryUsage.from_psutil(override_memory=override_memory)


def _read_mach_memory_categories_ctypes() -> MachMemoryCategories | None:
    """Read Mach VM statistics directly via ``host_statistics64`` (zero subprocesses)."""
    if not IS_DARWIN:
        return None
    import ctypes

    class _VmStatistics64(ctypes.Structure):
        _fields_ = [
            ("free_count", ctypes.c_uint32),
            ("active_count", ctypes.c_uint32),
            ("inactive_count", ctypes.c_uint32),
            ("wire_count", ctypes.c_uint32),
            ("zero_fill_count", ctypes.c_uint64),
            ("reactivations", ctypes.c_uint64),
            ("pageins", ctypes.c_uint64),
            ("pageouts", ctypes.c_uint64),
            ("faults", ctypes.c_uint64),
            ("cow_faults", ctypes.c_uint64),
            ("lookups", ctypes.c_uint64),
            ("hits", ctypes.c_uint64),
            ("purges", ctypes.c_uint64),
            ("purgeable_count", ctypes.c_uint32),
            ("speculative_count", ctypes.c_uint32),
            ("decompressions", ctypes.c_uint64),
            ("compressions", ctypes.c_uint64),
            ("swapins", ctypes.c_uint64),
            ("swapouts", ctypes.c_uint64),
            ("compressor_page_count", ctypes.c_uint32),
            ("throttled_count", ctypes.c_uint32),
            ("external_page_count", ctypes.c_uint32),
            ("internal_page_count", ctypes.c_uint32),
            ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ]

    try:
        libc = _darwin_libc()
        if libc is None:
            return None
        host = int(cast(int, libc.mach_host_self()))  # pyright: ignore[reportAny]
        page_size = ctypes.c_size_t(0)
        if (
            int(cast(int, libc.host_page_size(host, ctypes.byref(page_size)))) != 0  # pyright: ignore[reportAny]
            or page_size.value <= 0
        ):
            return None
        stat = _VmStatistics64()
        count = ctypes.c_uint32(ctypes.sizeof(stat) // 4)
        # HOST_VM_INFO64 = 4
        if (
            int(
                cast(
                    int,
                    libc.host_statistics64(  # pyright: ignore[reportAny]
                        host, 4, ctypes.byref(stat), ctypes.byref(count)
                    ),
                )
            )
            != 0
        ):
            return None
        ps = int(page_size.value)
        internal_pages = int(cast(int, stat.internal_page_count))  # pyright: ignore[reportAny]
        purgeable_pages = int(cast(int, stat.purgeable_count))  # pyright: ignore[reportAny]
        wired_pages = int(cast(int, stat.wire_count))  # pyright: ignore[reportAny]
        compressor_pages = int(cast(int, stat.compressor_page_count))  # pyright: ignore[reportAny]
        anon_pages = max(0, internal_pages - purgeable_pages)
        return MachMemoryCategories(
            wired_bytes=wired_pages * ps,
            anonymous_bytes=anon_pages * ps,
            compressor_bytes=compressor_pages * ps,
        )
    except Exception:  # noqa: BLE001 - fall back to vm_stat subprocess on any ctypes failure
        return None


_cached_darwin_libc: object | None = None
_cached_darwin_libc_loaded: bool = False


def _darwin_libc() -> Any | None:  # pyright: ignore[reportExplicitAny]
    global _cached_darwin_libc, _cached_darwin_libc_loaded  # noqa: PLW0603
    if _cached_darwin_libc_loaded:
        return _cached_darwin_libc
    _cached_darwin_libc_loaded = True
    import ctypes

    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.mach_host_self.restype = ctypes.c_uint32
        libc.host_page_size.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        libc.host_page_size.restype = ctypes.c_int
        libc.host_statistics64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        libc.host_statistics64.restype = ctypes.c_int
        _cached_darwin_libc = libc
    except Exception:  # noqa: BLE001
        _cached_darwin_libc = None
    return _cached_darwin_libc


_HARDWARE_PORTS_CACHE_TTL_SECONDS = 60.0
_hardware_ports_cache_ifaces: frozenset[str] | None = None
_hardware_ports_cache_time: float = 0.0
_hardware_ports_cache_output: str | None = None


async def _get_cached_hardware_ports_output() -> str | None:
    """Run ``networksetup -listallhardwareports`` only when network interfaces change."""
    global _hardware_ports_cache_ifaces, _hardware_ports_cache_time, _hardware_ports_cache_output  # noqa: PLW0603
    now = time.monotonic()
    try:
        current_ifaces = frozenset(psutil.net_if_addrs().keys())
    except Exception:  # noqa: BLE001
        current_ifaces = None
    if (
        _hardware_ports_cache_output is not None
        and current_ifaces is not None
        and current_ifaces == _hardware_ports_cache_ifaces
        and (now - _hardware_ports_cache_time) < _HARDWARE_PORTS_CACHE_TTL_SECONDS
    ):
        return _hardware_ports_cache_output
    result = await anyio.run_process(
        ["networksetup", "-listallhardwareports"],
        check=False,
    )
    if result.returncode != 0:
        logger.warning(
            f"networksetup -listallhardwareports failed with code "
            f"{result.returncode}: {result.stderr.decode()}"
        )
        return None
    output = result.stdout.decode("utf-8", errors="replace")
    _hardware_ports_cache_ifaces = current_ifaces
    _hardware_ports_cache_time = now
    _hardware_ports_cache_output = output
    return output


async def _read_mach_memory_categories() -> MachMemoryCategories | None:
    """One snapshot of Mach page categories, or ``None`` on failure.

    Prefers direct ``host_statistics64`` via ctypes (zero subprocess spawns at
    1 Hz) and falls back to ``vm_stat`` if ctypes fails.
    """
    global _vm_stat_failure_logged
    direct = _read_mach_memory_categories_ctypes()
    if direct is not None:
        return direct
    try:
        result = await anyio.run_process(["vm_stat"], check=False)
    except OSError as error:
        if not _vm_stat_failure_logged:
            _vm_stat_failure_logged = True
            logger.warning(
                f"vm_stat unavailable; placement availability falls back to "
                f"mactop's cache-deflated figure: {error}"
            )
        return None
    if result.returncode != 0:
        if not _vm_stat_failure_logged:
            _vm_stat_failure_logged = True
            logger.warning(
                f"vm_stat exited {result.returncode}; placement availability "
                f"falls back to mactop's cache-deflated figure"
            )
        return None
    categories = parse_vm_stat_output(result.stdout.decode("utf-8", errors="replace"))
    if categories is None and not _vm_stat_failure_logged:
        _vm_stat_failure_logged = True
        logger.warning(
            "vm_stat output did not match the expected format; placement "
            "availability falls back to mactop's cache-deflated figure"
        )
    return categories


async def _get_thunderbolt_devices() -> set[str] | None:
    """Get Thunderbolt interface device names (e.g., en2, en3) from hardware ports.

    Returns None if the networksetup command fails.
    """
    output = await _get_cached_hardware_ports_output()
    if output is None:
        return None
    thunderbolt_devices: set[str] = set()
    current_port: str | None = None

    for line in output.splitlines():
        line = line.strip()
        if line.startswith("Hardware Port:"):
            current_port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and current_port:
            device = line.split(":", 1)[1].strip()
            if "thunderbolt" in current_port.lower():
                thunderbolt_devices.add(device)
            current_port = None

    return thunderbolt_devices


async def _get_bridge_services() -> dict[str, str] | None:
    """Get mapping of bridge device -> service name from network service order.

    Returns None if the networksetup command fails.
    """
    result = await anyio.run_process(
        ["networksetup", "-listnetworkserviceorder"],
        check=False,
    )
    if result.returncode != 0:
        logger.warning(
            f"networksetup -listnetworkserviceorder failed with code "
            f"{result.returncode}: {result.stderr.decode()}"
        )
        return None

    # Parse service order to find bridge devices and their service names
    # Format: "(1) Service Name\n(Hardware Port: ..., Device: bridge0)\n"
    service_order_output = result.stdout.decode()
    bridge_services: dict[str, str] = {}  # device -> service name
    current_service: str | None = None

    for line in service_order_output.splitlines():
        line = line.strip()
        # Match "(N) Service Name" or "(*) Service Name" (disabled)
        # but NOT "(Hardware Port: ...)" lines
        if (
            line
            and line.startswith("(")
            and ")" in line
            and not line.startswith("(Hardware Port:")
        ):
            paren_end = line.index(")")
            if paren_end + 2 <= len(line):
                current_service = line[paren_end + 2 :]
        # Match "(Hardware Port: ..., Device: bridgeX)"
        elif current_service and "Device: bridge" in line:
            # Extract device name from "..., Device: bridge0)"
            device_start = line.find("Device: ") + len("Device: ")
            device_end = line.find(")", device_start)
            if device_end > device_start:
                device = line[device_start:device_end]
                bridge_services[device] = current_service

    return bridge_services


async def _get_bridge_members(bridge_device: str) -> set[str]:
    """Get member interfaces of a bridge device via ifconfig."""
    result = await anyio.run_process(
        ["ifconfig", bridge_device],
        check=False,
    )
    if result.returncode != 0:
        logger.debug(f"ifconfig {bridge_device} failed with code {result.returncode}")
        return set()

    members: set[str] = set()
    ifconfig_output = result.stdout.decode()
    for line in ifconfig_output.splitlines():
        line = line.strip()
        if line.startswith("member:"):
            parts = line.split()
            if len(parts) > 1:
                members.add(parts[1])

    return members


async def _find_thunderbolt_bridge(
    bridge_services: dict[str, str], thunderbolt_devices: set[str]
) -> str | None:
    """Find the service name of a bridge containing Thunderbolt interfaces.

    Returns the service name if found, None otherwise.
    """
    for bridge_device, service_name in bridge_services.items():
        members = await _get_bridge_members(bridge_device)
        if members & thunderbolt_devices:  # intersection is non-empty
            return service_name
    return None


async def _is_service_enabled(service_name: str) -> bool | None:
    """Check if a network service is enabled.

    Returns True if enabled, False if disabled, None on error.
    """
    result = await anyio.run_process(
        ["networksetup", "-getnetworkserviceenabled", service_name],
        check=False,
    )
    if result.returncode != 0:
        logger.warning(
            f"networksetup -getnetworkserviceenabled '{service_name}' "
            f"failed with code {result.returncode}: {result.stderr.decode()}"
        )
        return None

    stdout = result.stdout.decode().strip().lower()
    return stdout == "enabled"


class StaticNodeInformation(TaggedModel):
    """Node information that should NEVER change, to be gathered once at startup"""

    node_install_id: UUID4 | None = Field(
        default=None,
        description=(
            "Stable per-installation operator identity, independent of the current "
            "runtime libp2p node ID."
        ),
    )
    model: str
    chip: str
    os_version: str
    os_build_version: str
    skulk_version: str
    skulk_commit: str

    @classmethod
    async def gather(cls) -> Self:
        model, chip = await get_model_and_chip()
        node_identity = OperatorIdentityRepository().load_or_create_node_identity()
        return cls(
            node_install_id=node_identity.node_install_id,
            model=model,
            chip=chip,
            os_version=get_os_version(),
            os_build_version=await get_os_build_version(),
            skulk_version=_get_exo_version(),
            skulk_commit=_running_git_commit(),
        )


def _get_exo_version() -> str:
    """Get the Skulk app version from shared package metadata."""
    return get_skulk_version()


@cache
def _running_git_commit() -> str:
    """Return the commit this process started from, read once per process.

    Static node information is re-gathered on a timer, and the checkout can
    move underneath a running node (a deploy checks out a new commit and then
    restarts each node in turn). Re-reading the checkout every time would make
    a node that was never restarted advertise the new commit while it still
    runs the old code, hiding exactly the mixed-build window that
    ``version_mismatch`` exists to report. Python imports the package at
    startup, so the first read is the code this process runs.
    """
    return _get_git_commit()


def _get_git_commit(package_dir: Path | None = None) -> str:
    """Return the short commit of the checkout this Skulk runs from, or ``unknown``.

    The commit is read from the checkout's own files, never by running git: on a
    Mac without the command line tools, running ``git`` opens a dialog offering
    to install them, and this runs on every start. The checkout is the one that
    holds the running ``skulk`` package, not the working directory, so a node
    started from inside an unrelated repository cannot report that repository's
    commit. A packaged install has no checkout; its build writes the commit to
    a ``BUILD_COMMIT`` file inside the installed package (see
    :data:`PACKAGED_BUILD_COMMIT_FILE`), and only without one is it ``unknown``.

    Args:
        package_dir: Where the ``skulk`` package lives; defaults to the running
            one. Tests point it at a fixture checkout.

    Returns:
        The first eight hex digits of the commit, or ``unknown``.
    """
    import skulk

    try:
        start = (
            package_dir
            if package_dir is not None
            else Path(skulk.__file__).resolve().parent
        )
        checkout = find_checkout_root(start)
        head = read_checkout_head(checkout) if checkout is not None else None
    except (OSError, ValueError, RuntimeError):
        # Reporting the build must never stop a node from starting: an
        # unreadable ancestor directory or malformed metadata is "unknown".
        head = None
    if head is None:
        head = _read_packaged_build_commit(
            package_dir
            if package_dir is not None
            else Path(skulk.__file__).resolve().parent
        )
    return head[:8] if head is not None else "unknown"


PACKAGED_BUILD_COMMIT_FILE = "BUILD_COMMIT"
"""File a packaged build writes into the installed ``skulk`` package.

It holds the full 40-character commit the package was built from, so the Mac
and Windows apps and the Linux packages report their build like a checkout
does. Same-version nodes on different builds are only told apart by commit."""

_FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _read_packaged_build_commit(package_dir: Path) -> str | None:
    """Return the commit a packaged build recorded, or ``None`` without one."""
    try:
        recorded = (package_dir / PACKAGED_BUILD_COMMIT_FILE).read_text(
            encoding="ascii"
        )
    except (OSError, UnicodeDecodeError):
        return None
    commit = recorded.strip().lower()
    return commit if _FULL_COMMIT.fullmatch(commit) else None


class NodeNetworkInterfaces(TaggedModel):
    ifaces: Sequence[NetworkInterfaceInfo]


class MacThunderboltIdentifiers(TaggedModel):
    idents: Sequence[ThunderboltIdentifier]


class MacThunderboltConnections(TaggedModel):
    conns: Sequence[ThunderboltConnection]


class RdmaCtlStatus(TaggedModel):
    enabled: bool
    interfaces_present: bool

    @classmethod
    async def gather(cls) -> Self | None:
        if not IS_DARWIN or _rdma_ctl_path() is None:
            return None
        try:
            with anyio.fail_after(5):
                proc = await anyio.run_process(["rdma_ctl", "status"], check=False)
        except (TimeoutError, OSError):
            return None
        if proc.returncode != 0:
            return None
        output = proc.stdout.decode("utf-8").lower().strip()
        if "enabled" in output:
            return cls(enabled=True, interfaces_present=_rdma_interfaces_exist())
        if "disabled" in output:
            return cls(enabled=False, interfaces_present=False)
        return None


@cache
def _rdma_ctl_path() -> str | None:
    return shutil.which("rdma_ctl")


def _rdma_interfaces_exist() -> bool:
    """Check if any rdma_* network interfaces actually exist at the OS level.

    On TB4 hardware, rdma_ctl may report enabled but no rdma_* interfaces
    are created because the hardware doesn't support RDMA.
    """
    import socket

    try:
        return any(name.startswith("rdma_") for _, name in socket.if_nameindex())
    except OSError:
        return False


class ThunderboltBridgeInfo(TaggedModel):
    status: ThunderboltBridgeStatus

    @classmethod
    async def gather(cls) -> Self | None:
        """Check if a Thunderbolt Bridge network service is enabled on this node.

        Detection approach:
        1. Find all Thunderbolt interface devices (en2, en3, etc.) from hardware ports
        2. Find bridge devices from network service order (not hardware ports, as
           bridges may not appear there)
        3. Check each bridge's members via ifconfig
        4. If a bridge contains Thunderbolt interfaces, it's a Thunderbolt Bridge
        5. Check if that network service is enabled
        """
        if not IS_DARWIN:
            return None

        def _no_bridge_status() -> Self:
            return cls(
                status=ThunderboltBridgeStatus(
                    enabled=False, exists=False, service_name=None
                )
            )

        try:
            tb_devices = await _get_thunderbolt_devices()
            if tb_devices is None:
                return _no_bridge_status()

            bridge_services = await _get_bridge_services()
            if not bridge_services:
                return _no_bridge_status()

            tb_service_name = await _find_thunderbolt_bridge(
                bridge_services, tb_devices
            )
            if not tb_service_name:
                return _no_bridge_status()

            enabled = await _is_service_enabled(tb_service_name)
            if enabled is None:
                return cls(
                    status=ThunderboltBridgeStatus(
                        enabled=False, exists=True, service_name=tb_service_name
                    )
                )

            return cls(
                status=ThunderboltBridgeStatus(
                    enabled=enabled,
                    exists=True,
                    service_name=tb_service_name,
                )
            )
        except Exception as e:
            logger.warning(f"Failed to gather Thunderbolt Bridge info: {e}")
            return None


class NodeConfig(TaggedModel):
    """Node configuration from SKULK_CONFIG_FILE, reloaded from the file only at startup. Other changes should come in through the API and propagate from there"""

    @classmethod
    async def gather(cls) -> Self | None:
        cfg_file = anyio.Path(SKULK_CONFIG_FILE)
        await cfg_file.parent.mkdir(parents=True, exist_ok=True)
        await cfg_file.touch(exist_ok=True)
        async with await cfg_file.open("rb") as f:
            try:
                contents = (await f.read()).decode("utf-8")
                data = tomllib.loads(contents)
                return cls.model_validate(data)
            except (tomllib.TOMLDecodeError, UnicodeDecodeError, ValidationError):
                logger.warning("Invalid config file, skipping...")
                return None


class MiscData(TaggedModel):
    """Node information that may slowly change that doesn't fall into the other categories"""

    friendly_name: str

    @classmethod
    async def gather(cls) -> Self:
        return cls(friendly_name=await get_friendly_name())


class NodeCapabilities(TaggedModel):
    """Extension-advertised capability tags a node publishes on the telemetry plane.

    First-class fabric citizenship (see :mod:`skulk.extensions.telemetry`) means
    a plugin can advertise what it offers (for example ``memory`` or
    ``embeddings:bge-m3``) so peers discover it the same way native nodes
    advertise ``backends`` (over the telemetry plane, last-write-wins). The tags
    are opaque free-form strings owned by whichever extension sets them; Skulk
    core neither interprets nor validates their meaning.

    Unlike the other telemetry readings this has no ``gather`` classmethod: its
    value is not probed from the OS but supplied by the extension surface via the
    gatherer's ``capabilities_provider`` (the API mutates the outbound set on the
    shared ``TelemetryView``; the worker's gatherer reads it here).
    """

    capabilities: frozenset[str]
    """The capability tags this node currently advertises (serialized sorted)."""

    @field_validator("capabilities", mode="before")
    @classmethod
    def _coerce_capabilities(cls, v: object) -> object:
        # The wire path (model_dump(mode="json") -> array -> model_validate) and
        # any list-shaped input arrive as a list, but strict mode rejects a list
        # where a frozenset is declared. Coerce iterables to a frozenset before
        # strict validation so the reading actually populates over gossip
        # (mirrors NodeResources.backends, without which the feature is inert).
        if isinstance(v, (list, tuple, set, frozenset)):
            return frozenset(cast("Iterable[str]", v))
        return v

    @field_serializer("capabilities")
    def _serialize_capabilities(self, value: frozenset[str]) -> list[str]:
        # Emit a sorted list so JSON wire encoding is deterministic and a
        # frozenset (which JSON/TOML cannot encode) round-trips.
        return sorted(value)


class NodePairingGateway(TaggedModel):
    """Whether a node holds the cluster's phone-pairing relay route.

    Phone pairing is managed on the node where an operator turned it on: that
    node registered the relay route, holds the pairing journal, and serves
    paired phones. Other nodes' dashboards read this reading to say where
    pairing is managed instead of offering a second, separate pairing gateway.
    Like :class:`NodeCapabilities`, the value comes from the API through the
    gatherer's provider (the API sets it on the shared ``TelemetryView``).
    """

    active: bool
    """True while this node holds a relay route for phone pairing."""


PAIRING_GATEWAY_WITHDRAWAL_REPUBLISH_SECONDS = 60.0
"""Seconds between repeats of a withdrawn pairing-gateway role."""


class PairingGatewayAdvertisement:
    """Decides when a node publishes its phone-pairing gateway role.

    While the node holds the role, every poll publishes it, so a node that
    joins later learns it. When the role ends, the withdrawal is published at
    once and then about once a minute: telemetry has no replay, so a peer that
    missed a single withdrawal would otherwise keep reporting pairing as
    managed elsewhere until it restarts. A node that never held the role stays
    silent, because almost every node is never the pairing gateway.
    """

    def __init__(
        self,
        republish_seconds: float = PAIRING_GATEWAY_WITHDRAWAL_REPUBLISH_SECONDS,
    ) -> None:
        """Create the policy for one publisher.

        Args:
            republish_seconds: Interval between repeats of a withdrawal.
        """

        self._republish_seconds = republish_seconds
        self._held = False
        self._last_withdrawal: float | None = None

    def reading(self, active: bool, now: float) -> "NodePairingGateway | None":
        """Return the reading to publish at ``now``, or ``None`` to stay silent.

        Args:
            active: Whether this node currently holds the relay route.
            now: Monotonic time in seconds.

        Returns:
            The reading to send, or ``None`` when nothing is due.
        """

        if active:
            self._held = True
            self._last_withdrawal = None
            return NodePairingGateway(active=True)
        if not self._held:
            return None
        if (
            self._last_withdrawal is not None
            and now - self._last_withdrawal < self._republish_seconds
        ):
            return None
        self._last_withdrawal = now
        return NodePairingGateway(active=False)


class NodeCapabilityNodes(TaggedModel):
    """Summaries of the capability nodes a host runs, on the telemetry plane.

    The topology-facing sibling of :class:`NodeCapabilities`: where that reading
    says which capability tags a host offers, this one describes the managed
    capability nodes behind them (status, surfaces, actions) so the dashboard
    can draw each as a satellite of its host and open its surfaces. Like the
    tag reading it is supplied by the extension surface rather than probed:
    the API publishes summaries onto the shared ``TelemetryView`` and the
    gatherer's ``capability_nodes_provider`` snapshots them. Last-write-wins,
    never indexed, gone with its host.
    """

    nodes: tuple[CapabilityNodeSummary, ...] = Field(
        default=(), max_length=MAX_CAPABILITY_NODES_PER_HOST
    )
    """Summaries in publication order, at most sixteen per host."""

    @field_validator("nodes", mode="before")
    @classmethod
    def _coerce_nodes(cls, v: object) -> object:
        # JSON arrays decode to lists, which strict mode rejects for a tuple
        # field; coerce first so the reading populates over gossip.
        if isinstance(v, list):
            return tuple(cast("Iterable[object]", v))
        return v


class NodeHeartbeat(TaggedModel):
    """Small, explicit liveness reading published on the telemetry plane.

    The reading intentionally has no payload: peers stamp their local receipt
    time, which avoids trusting wall clocks from another node. Keeping liveness
    as a named reading prevents collector cadence changes from silently changing
    the master's node-timeout behavior.
    """


class NodeDiskUsage(TaggedModel):
    """Disk space information for the models directory."""

    disk_usage: DiskUsage

    @classmethod
    async def gather(cls) -> Self:
        return cls(
            disk_usage=await to_thread.run_sync(
                lambda: DiskUsage.from_path(SKULK_MODELS_DIR)
            )
        )


async def _gather_iface_map() -> dict[str, str] | None:
    output = await _get_cached_hardware_ports_output()
    if output is None:
        return None

    ports: dict[str, str] = {}
    port = ""
    for line in output.split("\n"):
        if line.startswith("Hardware Port:"):
            port = line.split(": ")[1]
        elif line.startswith("Device:"):
            ports[port] = line.split(": ")[1]
            port = ""
    if "" in ports:
        del ports[""]
    return ports


GatheredInfo = (
    MactopMetrics
    # Decode-only: lets a newly-upgraded node still apply telemetry from macOS
    # workers on a pre-mactop build during a rolling upgrade (see MacmonMetrics).
    | MacmonMetrics
    | LinuxGpuMetrics
    | MemoryUsage
    | NodeNetworkInterfaces
    | MacThunderboltIdentifiers
    | MacThunderboltConnections
    | RdmaCtlStatus
    | ThunderboltBridgeInfo
    | NodeConfig
    | MiscData
    | StaticNodeInformation
    | NodeResources
    | NodeDiskUsage
    | NodeCapabilities
    | NodeCapabilityNodes
    | NodePairingGateway
    | NodeHeartbeat
)


@dataclass
class InfoGatherer:
    info_sender: Sender[GatheredInfo]
    api_available: bool = True
    data_transport: NodeDataTransport = "gossipsub"
    heartbeat_poll_interval: float | None = 2
    interface_watcher_interval: float | None = 10
    misc_poll_interval: float | None = 60
    system_profiler_interval: float | None = 5 if IS_DARWIN else None
    memory_poll_rate: float | None = None if IS_DARWIN else 1
    mactop_interval: float | None = 1 if IS_DARWIN else None
    thunderbolt_bridge_poll_interval: float | None = 10 if IS_DARWIN else None
    static_info_poll_interval: float | None = 60
    node_resources_poll_interval: float | None = 60
    node_resources_provider: Callable[[], Awaitable[NodeResources]] | None = None
    rdma_ctl_poll_interval: float | None = 10 if IS_DARWIN else None
    disk_poll_interval: float | None = 30
    gpu_linux_poll_interval: float | None = 2 if IS_LINUX else None
    gpu_windows_poll_interval: float | None = 2 if IS_WINDOWS else None
    # Extension-advertised capabilities (fabric-citizenship). Optional: without a
    # provider (the common case: no capability-advertising extension installed)
    # the monitor is inert and never publishes.
    capabilities_provider: Callable[[], frozenset[str]] | None = None
    capabilities_poll_interval: float | None = 30
    # Capability-node summaries (topology satellites). Polled faster than the
    # tag set because a node's status moves while it starts; published only on
    # change plus a periodic republish for late joiners.
    capability_nodes_provider: (
        Callable[[], tuple[CapabilityNodeSummary, ...]] | None
    ) = None
    capability_nodes_poll_interval: float | None = 5
    capability_nodes_republish_interval: float = 30
    # Phone-pairing gateway role, supplied by the API. Without a provider (a
    # node with no API) the monitor is inert.
    pairing_gateway_provider: Callable[[], bool] | None = None
    pairing_gateway_poll_interval: float | None = 15
    # Data-plane Zenoh connectivity, sampled from the router that owns the
    # session at each NodeResources advertisement. Optional so callers without
    # a router (tests, tools) stay unchanged; absent means "unknown", never 0.
    zenoh_peer_sampler: ZenohPeerSampler | None = None
    _tg: TaskGroup = field(init=False, default_factory=TaskGroup)

    async def run(self):
        try:
            async with self._tg as tg:
                if IS_DARWIN:
                    if (mactop_path := find_mactop_path()) is not None:
                        tg.start_soon(self._monitor_mactop, mactop_path)
                    else:
                        # mactop not installed — fall back to psutil for memory.
                        # (mactop replaced macmon, whose IOGPUFamily GPU polling
                        # crashed/hung MLX inference — see mactop.py / exo#2088.)
                        logger.warning(
                            "mactop not found, falling back to psutil for "
                            "memory monitoring"
                        )
                        self.memory_poll_rate = 1
                    tg.start_soon(self._monitor_system_profiler_thunderbolt_data)
                    tg.start_soon(self._monitor_thunderbolt_bridge_status)
                    tg.start_soon(self._monitor_rdma_ctl_status)
                if IS_LINUX:
                    tg.start_soon(self._monitor_gpu_linux)
                if IS_WINDOWS:
                    tg.start_soon(self._monitor_gpu_windows)
                tg.start_soon(self._watch_system_info)
                tg.start_soon(self._monitor_memory_usage)
                tg.start_soon(self._monitor_misc)
                tg.start_soon(self._monitor_static_info)
                tg.start_soon(self._monitor_node_resources)
                tg.start_soon(self._monitor_disk_usage)
                tg.start_soon(self._monitor_capabilities)
                tg.start_soon(self._monitor_capability_nodes)
                tg.start_soon(self._monitor_pairing_gateway)
                tg.start_soon(self._monitor_heartbeat)
                # NodeConfig is deliberately NOT sent: it is neither a
                # telemetry-plane reading nor a durable control event, so the
                # master rejects it before ordering and nothing consumes it
                # (apply() no-ops it). Sending it only produced a guaranteed
                # rejected-event warning at every startup (#633). The type
                # stays in the GatheredInfo union for wire decode.
        except BaseExceptionGroup as exception_group:
            # A closed/broken info channel means our consumer is gone — the
            # worker is shutting down or being replaced on a master
            # transition (main.py tears down the old Worker and builds a
            # fresh one with a fresh gatherer). That is a stop signal, not a
            # fault: crashing here took down whole healthy nodes when a PEER
            # restarted (#266 — the consumer's forwarder exits first when
            # the event stream closes, and the next telemetry send raced
            # into the closed channel). anyio folds body and child-task
            # exceptions into one group, so this covers every send site.
            # Any non-channel exception still propagates.
            consumer_gone, other = exception_group.split(
                (ClosedResourceError, BrokenResourceError)
            )
            if consumer_gone is None:
                # Nothing channel-related in the group — re-raise it exactly
                # as it arrived (a `from` link here would point the group's
                # __cause__ at itself).
                raise
            if other is not None:
                raise other from exception_group
            logger.info(
                "InfoGatherer stopped: telemetry consumer closed its channel "
                "(worker shutdown/replacement); the replacement worker's "
                "gatherer owns telemetry from here"
            )

    def shutdown(self):
        self._tg.cancel_tasks()

    async def _monitor_heartbeat(self) -> None:
        """Publish the node's explicit liveness reading at a fixed cadence."""
        if self.heartbeat_poll_interval is None:
            return
        while True:
            try:
                with fail_after(5):
                    await self.info_sender.send(NodeHeartbeat())
            except (ClosedResourceError, BrokenResourceError):
                # The worker owns the consumer. Its disappearance is the same
                # clean shutdown signal handled by every other monitor.
                raise
            except Exception as error:
                logger.warning(f"Error publishing node heartbeat: {error}")
            await anyio.sleep(self.heartbeat_poll_interval)

    async def _monitor_static_info(self):
        if self.static_info_poll_interval is None:
            return
        cached: StaticNodeInformation | None = None
        while True:
            try:
                with fail_after(30):
                    # Hardware model/chip and OS build do not change during a
                    # node's lifetime; gather once per InfoGatherer instance and
                    # republish the cached reading to avoid spawning
                    # system_profiler/sysctl/sw_vers every 60 seconds.
                    if cached is None:
                        cached = await StaticNodeInformation.gather()
                    await self.info_sender.send(cached)
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering static node info: {e}")
            await anyio.sleep(self.static_info_poll_interval)

    async def _monitor_node_resources(self):
        if self.node_resources_poll_interval is None:
            return
        while True:
            try:
                with fail_after(30):
                    zenoh_connected_peers = (
                        await self.zenoh_peer_sampler.advertised_count()
                        if self.zenoh_peer_sampler is not None
                        else None
                    )
                    await self.info_sender.send(
                        await self.node_resources_provider()
                        if self.node_resources_provider is not None
                        else await NodeResources.gather(
                            api_available=self.api_available,
                            data_transport=self.data_transport,
                            zenoh_connected_peers=zenoh_connected_peers,
                        )
                    )
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone: stop signal, not a fault. Escape the
                # per-iteration catch-all so the loop cannot spin on a dead
                # channel (#266); run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering node resources: {e}")
            await anyio.sleep(self.node_resources_poll_interval)

    async def _monitor_capabilities(self):
        """Publish extension-advertised capability tags onto the telemetry plane.

        The set is polled (not emitted once) so a node that joins after a
        capability was advertised still learns it on the next tick (the
        last-write-wins plane has no replay). Nothing is published while the set
        stays empty: the overwhelming majority of nodes advertise nothing, and an
        empty reading every poll would be pure gossip volume on a plane that
        exists to stay quiet (#279). One exception: when the set transitions
        non-empty -> empty (the provider withdrew its last capability), a single
        empty reading is published so peers clear their last-write-wins entry
        instead of keeping the stale value until the node leaves the cluster
        (provider liveness, fabric-citizenship Phase 2a).
        """
        if (
            self.capabilities_poll_interval is None
            or self.capabilities_provider is None
        ):
            return
        published_nonempty = False
        while True:
            try:
                capabilities = self.capabilities_provider()
                if capabilities or published_nonempty:
                    with fail_after(30):
                        await self.info_sender.send(
                            NodeCapabilities(capabilities=capabilities)
                        )
                    published_nonempty = bool(capabilities)
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a fault — escape the per-iteration catch-all so the loop
                # cannot spin on a dead channel (#266); run() converts it into a
                # clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering node capabilities: {e}")
            await anyio.sleep(self.capabilities_poll_interval)

    async def _monitor_pairing_gateway(self):
        """Publish whether this node holds the phone-pairing relay route.

        See :class:`PairingGatewayAdvertisement` for when a reading is sent.
        """
        if (
            self.pairing_gateway_poll_interval is None
            or self.pairing_gateway_provider is None
        ):
            return
        advertisement = PairingGatewayAdvertisement()
        while True:
            try:
                reading = advertisement.reading(
                    self.pairing_gateway_provider(), anyio.current_time()
                )
                if reading is not None:
                    with fail_after(30):
                        await self.info_sender.send(reading)
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone: a stop signal, not a fault (see
                # _monitor_capabilities).
                raise
            except Exception as e:
                logger.warning(f"Error gathering pairing gateway role: {e}")
            await anyio.sleep(self.pairing_gateway_poll_interval)

    async def _monitor_capability_nodes(self):
        """Publish capability-node summaries onto the telemetry plane.

        Same publication discipline as :meth:`_monitor_capabilities`: nothing
        while the host runs no capability node, one empty reading when the
        last node goes so peers clear their entry, and otherwise a reading
        whenever the snapshot changes. A non-empty snapshot is also republished
        every ``capability_nodes_republish_interval`` seconds so a node that
        joins later still learns it on a plane that has no replay.
        """
        if (
            self.capability_nodes_poll_interval is None
            or self.capability_nodes_provider is None
        ):
            return
        last_published: tuple[CapabilityNodeSummary, ...] | None = None
        last_published_at = anyio.current_time()
        while True:
            try:
                nodes = self.capability_nodes_provider()
                changed = nodes != last_published
                stale = (
                    anyio.current_time() - last_published_at
                    >= self.capability_nodes_republish_interval
                )
                should_publish = (
                    changed if last_published is not None else bool(nodes)
                ) or (bool(nodes) and stale)
                if should_publish:
                    with fail_after(30):
                        await self.info_sender.send(NodeCapabilityNodes(nodes=nodes))
                    last_published = nodes
                    last_published_at = anyio.current_time()
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone: a stop signal, not a fault (#266).
                raise
            except Exception as e:
                logger.warning(f"Error gathering capability nodes: {e}")
            await anyio.sleep(self.capability_nodes_poll_interval)

    async def _monitor_misc(self):
        if self.misc_poll_interval is None:
            return
        while True:
            try:
                with fail_after(10):
                    await self.info_sender.send(await MiscData.gather())
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering misc data: {e}")
            await anyio.sleep(self.misc_poll_interval)

    async def _monitor_system_profiler_thunderbolt_data(self):
        if self.system_profiler_interval is None:
            return

        while True:
            try:
                with fail_after(30):
                    iface_map = await _gather_iface_map()
                    if iface_map is None:
                        raise ValueError("Failed to gather interface map")

                    data = await ThunderboltConnectivity.gather()
                    assert data is not None

                    idents = [
                        it for i in data if (it := i.ident(iface_map)) is not None
                    ]

                    # Filter to only interfaces that actually exist at the OS level.
                    # On TB4 hardware, system_profiler reports rdma_* identifiers
                    # but the interfaces are never created — RDMA requires TB5.
                    if idents and not _rdma_interfaces_exist():
                        logger.debug(
                            "Thunderbolt: rdma_ctl reports RDMA but no rdma_* interfaces "
                            "exist (TB4 hardware?) — suppressing RDMA identifiers"
                        )
                        idents = []

                    await self.info_sender.send(
                        MacThunderboltIdentifiers(idents=idents)
                    )

                    # Only emit connections if we have valid identifiers
                    conns = (
                        [it for i in data if (it := i.conn()) is not None]
                        if idents
                        else []
                    )
                    await self.info_sender.send(MacThunderboltConnections(conns=conns))
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering Thunderbolt data: {e}")
            await anyio.sleep(self.system_profiler_interval)

    async def _send_basic_memory_sample(self) -> None:
        """Send one memory reading that needs no monitoring tool.

        Honors ``OVERRIDE_MEMORY_MB``. A closed consumer channel propagates as
        the stop signal it is; callers handle any other failure.
        """
        override_memory_env = os.getenv("OVERRIDE_MEMORY_MB")
        await self.info_sender.send(
            await _psutil_memory_sample(
                override_memory=(
                    Memory.from_mb(int(override_memory_env)).in_bytes
                    if override_memory_env
                    else None
                )
            )
        )

    async def _monitor_memory_usage(self):
        if self.memory_poll_rate is None:
            return
        while True:
            try:
                await self._send_basic_memory_sample()
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering memory usage: {e}")
            await anyio.sleep(self.memory_poll_rate)

    async def _watch_system_info(self):
        if self.interface_watcher_interval is None:
            return
        while True:
            try:
                with fail_after(10):
                    nics = await get_network_interfaces()
                    await self.info_sender.send(NodeNetworkInterfaces(ifaces=nics))
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering network interfaces: {e}")
            await anyio.sleep(self.interface_watcher_interval)

    async def _monitor_thunderbolt_bridge_status(self):
        if self.thunderbolt_bridge_poll_interval is None:
            return
        while True:
            try:
                with fail_after(30):
                    curr = await ThunderboltBridgeInfo.gather()
                    if curr is not None:
                        await self.info_sender.send(curr)
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering Thunderbolt Bridge status: {e}")
            await anyio.sleep(self.thunderbolt_bridge_poll_interval)

    async def _monitor_rdma_ctl_status(self):
        if self.rdma_ctl_poll_interval is None:
            return
        while True:
            try:
                curr = await RdmaCtlStatus.gather()
                if curr is not None:
                    await self.info_sender.send(curr)
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering RDMA ctl status: {e}")
            await anyio.sleep(self.rdma_ctl_poll_interval)

    async def _monitor_disk_usage(self):
        if self.disk_poll_interval is None:
            return
        while True:
            try:
                with fail_after(5):
                    await self.info_sender.send(await NodeDiskUsage.gather())
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                logger.warning(f"Error gathering disk usage: {e}")
            await anyio.sleep(self.disk_poll_interval)

    async def _monitor_gpu_linux(self):
        """Publish normalized Linux GPU telemetry (AMD sysfs or NVIDIA NVML).

        Resolves the accelerator once, by the rule in ``linux_accelerator``:
        the amdgpu sysfs device or NVML device 0, and on a node with both
        (AMD integrated graphics beside an NVIDIA card) the NVIDIA card. If
        neither exists the node simply reports no accelerator, which the
        dashboard renders as "not reported". All reads are passive (sysfs
        files or NVML queries), never a GPU-colliding poll (see
        ``linux_gpu.py`` and the macmon crash mechanism it avoids).
        """
        if self.gpu_linux_poll_interval is None:
            return
        device = reported_amd_gpu_device()
        nvml = None
        if device is None:
            # No AMD sysfs device: try NVML for an NVIDIA accelerator (rented
            # CUDA nodes). Same passive-reads-only rule, same profile shape.
            nvml = load_nvml()
            if nvml is None or not has_nvidia_gpu(nvml):
                logger.info(
                    "no AMD GPU sysfs device and no NVML device found; skipping "
                    "GPU telemetry on this node"
                )
                return
            logger.info("reporting GPU telemetry from NVML device 0")
        else:
            logger.info(f"reporting GPU telemetry from {device}")
        while True:
            try:
                with fail_after(5):
                    if device is not None:
                        profile = read_system_profile(device)
                    else:
                        assert nvml is not None  # guaranteed by the setup above
                        profile = read_nvidia_system_profile(nvml)
                    await self.info_sender.send(LinuxGpuMetrics(system_profile=profile))
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault; must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                raise
            except Exception as e:
                logger.warning(f"Error gathering Linux GPU telemetry: {e}")
            await anyio.sleep(self.gpu_linux_poll_interval)

    async def _monitor_gpu_windows(self) -> None:
        """Publish normalized Windows GPU telemetry via NVML or passive DXGI.

        Prefers NVML when the primary hardware adapter is NVIDIA (or when the
        operator sets ``SKULK_GPU_TELEMETRY_VENDOR=nvidia``) because NVML adds
        temperature, power, utilization, and SM compute capability. Otherwise
        samples WDDM/DXGI passively for AMD, Intel, or NVML-less adapters and
        emits the established ``LinuxGpuMetrics`` wire reading so peers decode
        ``SystemPerformanceProfile`` without wire-schema drift.
        """
        if self.gpu_windows_poll_interval is None:
            return
        vendor_preference = preferred_gpu_telemetry_vendor()
        sampler = WindowsGpuTelemetrySampler()
        try:
            initial_adapters = await to_thread.run_sync(sampler.prime)
            primary_dxgi = select_primary_dxgi_adapter(
                initial_adapters, preferred_vendor=vendor_preference
            )
            nvml = None
            if (
                prefer_nvidia_telemetry()
                or primary_dxgi is None
                or (
                    dxgi_vendor(primary_dxgi.vendor_id) == "nvidia"
                    and not is_unified_dxgi_adapter(primary_dxgi)
                )
            ):
                candidate_nvml = load_nvml()
                if candidate_nvml is not None and has_nvidia_gpu(candidate_nvml):
                    nvml = candidate_nvml

            if nvml is None and primary_dxgi is None:
                logger.info(
                    "no hardware DXGI adapter and no NVML device found; skipping "
                    "GPU telemetry on this Windows node"
                )
                return
            if nvml is not None:
                sampler.close()
                logger.info("reporting Windows GPU telemetry from NVML device 0")
            else:
                assert primary_dxgi is not None
                logger.info(
                    f"reporting Windows GPU telemetry from DXGI adapter "
                    f"{primary_dxgi.description!r}"
                )
                # Let PDH rate counters and Sysman energy counters accumulate a
                # short initial interval so the very first published sample
                # carries live power and GPU utilization.
                await anyio.sleep(0.2)

            while True:
                try:
                    with fail_after(5):
                        if nvml is not None:
                            profile = read_nvidia_system_profile(nvml)
                        else:
                            snapshot = await to_thread.run_sync(sampler.sample)
                            profile = read_dxgi_system_profile(
                                snapshot.adapters,
                                preferred_vendor=vendor_preference,
                                system_power_watts=snapshot.system_power_watts,
                            )
                        if profile is not None:
                            await self.info_sender.send(
                                LinuxGpuMetrics(system_profile=profile)
                            )
                except (ClosedResourceError, BrokenResourceError):
                    raise
                except Exception as error:
                    logger.warning(f"Error gathering Windows GPU telemetry: {error}")
                await anyio.sleep(self.gpu_windows_poll_interval)
        finally:
            sampler.close()

    async def _monitor_mactop(self, mactop_path: str):
        if self.mactop_interval is None:
            return
        # `mactop --headless --format json --interval <ms> --count 0` streams one
        # JSON object per line, forever. mactop reads Apple's IOReport/SMC
        # counters (NOT the IOGPUFamily command-buffer interface that macmon
        # used), so it is safe to sample concurrently with active MLX inference
        # — see mactop.py for the macmon crash mechanism it avoids.
        # Timeout: if mactop produces no output for this long, restart it
        # (10x the interval is generous; mactop writes every interval seconds).
        read_timeout = max(self.mactop_interval * 10, _MACTOP_SILENCE_SECONDS)
        consecutive_failures = 0
        while True:
            try:
                # Placement ignores a node with no memory reading, and mactop is
                # its only source here. Send a basic one before every start, so
                # a mactop that is slow, crashes or cannot run on this macOS
                # costs the GPU, temperature and power readings, not the node.
                await self._send_basic_memory_sample()
                async with await open_process(
                    [
                        mactop_path,
                        "--headless",
                        "--format",
                        "json",
                        "--interval",
                        str(int(self.mactop_interval * 1000)),
                        "--count",
                        "0",
                    ]
                ) as p:
                    if not p.stdout:
                        logger.critical("mactop closed stdout")
                        return
                    stream = BufferedByteReceiveStream(p.stdout)
                    try:
                        while True:
                            # Only the read is timeout-guarded; parsing/sending are
                            # not I/O against mactop.
                            with fail_after(read_timeout):
                                # 1 MiB/line: receive_until raises if the newline is
                                # not found within max_bytes, which the outer handler
                                # turns into a respawn — so the cap must clear the
                                # largest plausible sample. mactop's optional arrays
                                # (top-N processes, per-volume disk, Thunderbolt, net)
                                # can push one JSON line well past tens of KiB; 1 MiB
                                # is far above any real sample while still bounding a
                                # pathological/never-terminating stream.
                                data = await stream.receive_until(
                                    delimiter=b"\n", max_bytes=1024 * 1024
                                )
                            text = data.decode("utf-8", errors="replace").strip()
                            # A blank or partial line (e.g. mactop startup/shutdown)
                            # must not tear down the whole subprocess — skip it and
                            # keep reading so telemetry doesn't flap.
                            if not text:
                                continue
                            # A vm_stat snapshot taken alongside the mactop sample
                            # corrects ram_available to the GPU-wireable figure —
                            # mactop's own "available" counts reclaimable file
                            # cache as used (see mactop.py). None on failure keeps
                            # the raw mactop figure rather than dropping the sample.
                            mach_categories = await _read_mach_memory_categories()
                            try:
                                metrics = MactopMetrics.from_raw_json(text, mach_categories)
                            except ValidationError as e:
                                logger.warning(f"Skipping unparseable mactop line: {e}")
                                await self._send_basic_memory_sample()
                                continue
                            await self.info_sender.send(metrics)
                            consecutive_failures = 0
                    finally:
                        # Leaving the block waits for the process to exit, which
                        # a stuck mactop never does; without this it would hang
                        # here instead of being restarted.
                        with contextlib.suppress(ProcessLookupError):
                            p.kill()
            except TimeoutError:
                logger.warning(
                    f"mactop produced no output for {read_timeout}s, restarting"
                )
            except (ClosedResourceError, BrokenResourceError):
                # Consumer gone (worker shutdown/replacement): a stop signal,
                # not a gathering fault — must escape this per-iteration
                # catch-all or the loop spins on a dead channel (#266).
                # run() converts it into a clean stop.
                raise
            except Exception as e:
                # anyio's open_process()/async-with does not raise
                # CalledProcessError (no check=True semantics); mactop dying just
                # closes stdout, surfacing here as EndOfStream. Respawn either way.
                logger.warning(f"Error in mactop monitor: {e}")
            # Back off, because a mactop that can never run would otherwise be
            # respawned (and logged) every second. Capped low so the basic
            # memory reading above stays current.
            await anyio.sleep(
                min(
                    self.mactop_interval * (1 << min(consecutive_failures, 10)),
                    max(self.mactop_interval, _MACTOP_RESTART_CAP_SECONDS),
                )
            )
            consecutive_failures += 1
