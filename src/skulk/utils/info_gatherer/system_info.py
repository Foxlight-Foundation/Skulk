import os
import platform
import socket
import subprocess
import sys
import sysconfig
from subprocess import CalledProcessError

import psutil
from anyio import run_process, to_thread

from skulk.shared.types.profiling import InterfaceType, NetworkInterfaceInfo
from skulk.utils.info_gatherer.nvidia_gpu import (
    load_nvml,
    read_nvidia_device_name,
)
from skulk.utils.info_gatherer.windows_gpu import (
    WindowsSystemRegistry,
    format_windows_os_build,
    format_windows_os_version,
    read_windows_system_registry,
)

# DMI fields are frequently populated with OEM placeholder junk; treat these
# (case-insensitively) as "not set" so a node reports a real name or nothing.
_DMI_JUNK = {
    "",
    "to be filled by o.e.m.",
    "default string",
    "system product name",
    "system manufacturer",
    "none",
    "not applicable",
    "not specified",
    "oem",
    "o.e.m.",
}


def _read_text(path: str) -> str:
    """Read and strip a small system file, or return '' if unavailable."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def _clean_dmi(value: str) -> str:
    """Return a DMI value, or '' if it is empty or a known OEM placeholder."""
    return "" if value.strip().lower() in _DMI_JUNK else value.strip()


def _linux_os_pretty_name() -> str:
    """Return /etc/os-release PRETTY_NAME (e.g. 'Ubuntu 26.04 LTS') or ''."""
    for line in _read_text("/etc/os-release").splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return ""


def host_architecture(
    *,
    current_platform: str | None = None,
    built_platform: str | None = None,
    machine: str | None = None,
) -> str:
    """Return the normalized CPU architecture for this host.

    On Windows ``platform.machine()`` reads ``PROCESSOR_ARCHITECTURE`` from the
    process environment, which is empty in stripped service environments and
    answers ``AMD64`` rather than ``x86_64``. Read what the interpreter was
    built for (``sysconfig.get_platform()``) first so Windows nodes always
    report ``x86_64`` or ``aarch64`` consistently.
    """
    active_platform = sys.platform if current_platform is None else current_platform
    if active_platform == "win32":
        tag = (
            sysconfig.get_platform() if built_platform is None else built_platform
        ).lower()
        if tag == "win-amd64":
            return "x86_64"
        if tag == "win-arm64":
            return "aarch64"
    raw_machine = (platform.machine() if machine is None else machine).strip().lower()
    if raw_machine == "amd64":
        return "x86_64"
    if raw_machine == "arm64" and active_platform != "darwin":
        return "aarch64"
    return raw_machine


def get_os_version() -> str:
    """Return the OS version string for this node.

    On macOS this is the macOS version (e.g. ``"15.3"``). On Linux it is the
    distro pretty name from ``/etc/os-release`` (e.g. ``"Ubuntu 26.04 LTS"``),
    falling back to the bare platform name. On Windows it is the edition and
    release from the registry (e.g. ``"Windows 11 Pro 25H2"``).
    """
    if sys.platform == "darwin":
        version = platform.mac_ver()[0]
        return version if version else "Unknown"
    if sys.platform.startswith("linux"):
        return _linux_os_pretty_name() or platform.system() or "Unknown"
    if sys.platform == "win32":
        return format_windows_os_version(read_windows_system_registry())
    return platform.system() or "Unknown"


async def get_os_build_version() -> str:
    """Return the OS build version string.

    macOS: the build version (e.g. ``"24D5055b"``). Linux: the kernel release
    (e.g. ``"6.14.0-12-generic"``), the closest build analog. Windows:
    ``"<build>.<ubr>"`` (e.g. ``"26200.9974"``). Other platforms: ``"Unknown"``.
    """
    if sys.platform.startswith("linux"):
        return platform.release() or "Unknown"
    if sys.platform == "win32":
        return format_windows_os_build(read_windows_system_registry())
    if sys.platform != "darwin":
        return "Unknown"

    try:
        process = await run_process(["sw_vers", "-buildVersion"])
    except CalledProcessError:
        return "Unknown"

    return process.stdout.decode("utf-8", errors="replace").strip() or "Unknown"


async def get_friendly_name() -> str:
    """Return this node's display name for identity gossip and the dashboard.

    Resolution order: the ``SKULK_NODE_NAME`` environment variable when set
    (node-local launch config: containers and rented pods carry runtime-random
    hostnames like ``a21147cd1ae7`` and an unprivileged container cannot call
    sethostname, so an override is the only way such a node can identify
    itself, #555); then macOS's Computer Name (e.g. "John's MacBook Pro");
    then the plain hostname.
    """
    override = os.environ.get("SKULK_NODE_NAME", "").strip()
    if override:
        return override

    hostname = socket.gethostname()

    if sys.platform != "darwin":
        return hostname

    try:
        process = await run_process(["scutil", "--get", "ComputerName"])
    except CalledProcessError:
        return hostname

    return process.stdout.decode("utf-8", errors="replace").strip() or hostname


def parse_hardware_port_types(listing: str) -> dict[str, InterfaceType]:
    """Classify devices from ``networksetup -listallhardwareports`` output.

    Pure parser (the subprocess lives at the caller). The port-name header
    gives the specific class; the device line applies one downgrade: an enX
    device beyond en0/en1 with a GENERIC "Ethernet" port name may be a USB
    dongle rather than built-in ethernet, so only that ambiguous case becomes
    ``maybe_ethernet``. A port the header classified specifically
    ("Thunderbolt N" → thunderbolt, "Wi-Fi" → wifi) keeps its label — Mac
    Thunderbolt ports are always en2+, so the previous unconditional
    downgrade meant "thunderbolt" could never survive on macOS and the ring's
    TB-first transport priority was dead code (#222). Unclassified enX ports
    (e.g. "iPhone USB") stay "unknown" (lowest priority) instead of being
    promoted to maybe_ethernet.
    """
    types: dict[str, InterfaceType] = {}
    current_type: InterfaceType = "unknown"

    for line in listing.splitlines():
        if line.startswith("Hardware Port:"):
            port_name = line.split(":", 1)[1].strip()
            if "Wi-Fi" in port_name:
                current_type = "wifi"
            elif "Ethernet" in port_name or "LAN" in port_name:
                current_type = "ethernet"
            elif port_name.startswith("Thunderbolt"):
                current_type = "thunderbolt"
            else:
                current_type = "unknown"
        elif line.startswith("Device:"):
            device = line.split(":", 1)[1].strip()
            device_type = current_type
            if (
                device.startswith("en")
                and device not in ("en0", "en1")
                and current_type == "ethernet"
            ):
                device_type = "maybe_ethernet"
            types[device] = device_type

    return types


async def _get_interface_types_from_networksetup() -> dict[str, InterfaceType]:
    """Parse networksetup -listallhardwareports to get interface types."""
    if sys.platform != "darwin":
        return {}

    from skulk.utils.info_gatherer.info_gatherer import (
        _get_cached_hardware_ports_output,  # pyright: ignore[reportPrivateUsage]
    )

    try:
        output = await _get_cached_hardware_ports_output()
    except (CalledProcessError, OSError):
        return {}
    if output is None:
        return {}
    return parse_hardware_port_types(output)


def classify_linux_interface(
    interface_name: str, sysfs_net_root: str = "/sys/class/net"
) -> InterfaceType:
    """Classify a Linux network interface's transport type via sysfs.

    macOS interface types come from ``networksetup``, which does not exist on
    Linux, so before this classifier every Linux interface was labeled
    ``unknown`` -- which meant the ring/RPC address prioritiser (thunderbolt
    first, #265) could never distinguish a USB4/Thunderbolt point-to-point link
    from the ordinary LAN between two Linux nodes and the preference was dead
    code off-macOS.

    Detection order (most reliable signal first):

    1. ``<sysfs>/<iface>/wireless`` directory present -> ``wifi`` (kernel
       creates it for any wireless interface regardless of name).
    2. Device driver symlink resolving to a thunderbolt driver
       (``thunderbolt-net``) -> ``thunderbolt``.
    3. Interface name prefix ``thunderbolt``/``tb`` -> ``thunderbolt``
       (fallback when the driver symlink is unreadable).
    4. A physical device backing (``<sysfs>/<iface>/device`` exists) with a
       conventional wired name (``en*``/``eth*``) -> ``ethernet``. Virtual
       interfaces (veth, bridges, tunnels such as Tailscale's) have no device
       backing and stay ``unknown``; VPN deprioritisation is address-based
       elsewhere and unaffected.

    Args:
        interface_name: Kernel interface name (e.g. ``enp92s0``).
        sysfs_net_root: Root of the sysfs net class; injectable for tests.

    Returns:
        The classified :data:`InterfaceType`, ``unknown`` when no signal
        matches.
    """
    interface_root = os.path.join(sysfs_net_root, interface_name)
    if os.path.isdir(os.path.join(interface_root, "wireless")):
        return "wifi"
    driver_link = os.path.join(interface_root, "device", "driver")
    try:
        driver_name = os.path.basename(os.path.realpath(driver_link))
    except OSError:
        driver_name = ""
    if "thunderbolt" in driver_name:
        return "thunderbolt"
    if interface_name.startswith(("thunderbolt", "tb")):
        return "thunderbolt"
    if interface_name.startswith(("en", "eth")) and os.path.exists(
        os.path.join(interface_root, "device")
    ):
        return "ethernet"
    return "unknown"


async def get_network_interfaces() -> list[NetworkInterfaceInfo]:
    """
    Retrieves detailed network interface information.
    On macOS, parses 'networksetup -listallhardwareports' output to determine
    interface types (ethernet, wifi, thunderbolt); on Linux, classifies via
    sysfs (wireless dir, thunderbolt driver, physical device backing).
    Returns a list of NetworkInterfaceInfo objects.
    """
    interfaces_info: list[NetworkInterfaceInfo] = []
    interface_types = await _get_interface_types_from_networksetup()

    for iface, services in psutil.net_if_addrs().items():
        interface_type = interface_types.get(iface)
        if interface_type is None:
            interface_type = (
                classify_linux_interface(iface)
                if sys.platform == "linux"
                else "unknown"
            )
        for service in services:
            match service.family:
                case socket.AF_INET | socket.AF_INET6:
                    interfaces_info.append(
                        NetworkInterfaceInfo(
                            name=iface,
                            ip_address=service.address,
                            interface_type=interface_type,
                        )
                    )
                case _:
                    pass

    # Deterministic order. `psutil.net_if_addrs()` iterates in an unspecified
    # order that can differ poll-to-poll (most visibly on Linux/AMD nodes, which
    # carry the most interfaces: IPv4+IPv6 plus any virtual/veth links). Change
    # detection on the connectivity event compares the serialized list, so an
    # unsorted list reports a spurious "change" every poll even when the actual
    # interfaces are identical. Sorting makes an unchanged topology byte-stable so
    # the event only fires on a real interface change (storm root cause).
    interfaces_info.sort(key=lambda i: (i.name, i.ip_address, i.interface_type))
    return interfaces_info


def _linux_model_and_chip() -> tuple[str, str]:
    """Derive (model, chip) for a Linux node without launching subprocesses.

    Model comes from DMI (``/sys/class/dmi/id``): the product name, falling back
    to the board name, prefixed with the vendor when it adds information (e.g.
    ``"Nimo Direct Inc. MME3L"``). Chip is the CPU brand string from
    ``/proc/cpuinfo`` (``"AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"``), which on an
    APU usefully also names the integrated GPU. ARM systems commonly omit that
    x86-style field, so an available NVIDIA device name from the existing NVML
    collector provides the chip identity instead. Either falls back to the
    Mac-style ``"Unknown Model"`` / ``"Unknown Chip"`` so callers stay uniform.
    """
    dmi = "/sys/class/dmi/id"
    product = _clean_dmi(_read_text(f"{dmi}/product_name")) or _clean_dmi(
        _read_text(f"{dmi}/board_name")
    )
    vendor = _clean_dmi(_read_text(f"{dmi}/sys_vendor"))
    if product and vendor and vendor.lower() not in product.lower():
        model = f"{vendor} {product}"
    else:
        model = product or "Unknown Model"

    chip = "Unknown Chip"
    for line in _read_text("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            chip = line.split(":", 1)[1].strip() or "Unknown Chip"
            break
    if chip == "Unknown Chip":
        nvml = load_nvml()
        if nvml is not None:
            chip = read_nvidia_device_name(nvml) or chip
    return (model, chip)


def observe_apple_chip() -> str | None:
    """Read a bounded Apple Silicon chip identity, or return None if unavailable.

    This passive macOS sysctl observation supplies precise hardware matching
    without exposing system_profiler's serial or other machine identifiers.
    """
    if sys.platform != "darwin":
        return None
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    name = result.stdout.strip()
    return (
        name
        if result.returncode == 0 and name.startswith("Apple M") and len(name) <= 80
        else None
    )


def _windows_model_and_chip(registry: WindowsSystemRegistry) -> tuple[str, str]:
    """Derive ``(model, chip)`` on Windows from HKLM BIOS and CPU strings."""
    product = _clean_dmi(registry.system_product_name) or _clean_dmi(
        registry.base_board_product
    )
    vendor = _clean_dmi(registry.system_manufacturer)
    if product and vendor and vendor.lower() not in product.lower():
        model = f"{vendor} {product}"
    else:
        model = product or "Unknown Model"
    chip = registry.processor_name.strip() or "Unknown Chip"
    if chip == "Unknown Chip":
        nvml = load_nvml()
        if nvml is not None:
            chip = read_nvidia_device_name(nvml) or chip
    return (model, chip)


async def get_model_and_chip() -> tuple[str, str]:
    """Get this node's hardware model and chip names.

    macOS uses ``system_profiler``; Linux reads DMI + ``/proc/cpuinfo``; Windows
    reads ``HKLM`` BIOS and CPU keys; other platforms report ``Unknown``.
    """
    model = "Unknown Model"
    chip = "Unknown Chip"

    if sys.platform.startswith("linux"):
        return _linux_model_and_chip()
    if sys.platform == "win32":
        return _windows_model_and_chip(read_windows_system_registry())
    if sys.platform != "darwin":
        return (model, chip)

    try:
        process = await run_process(
            [
                "system_profiler",
                "SPHardwareDataType",
            ]
        )
    except CalledProcessError:
        return (model, chip)

    # less interested in errors here because this value should be hard coded
    output = process.stdout.decode().strip()

    model_line = next(
        (line for line in output.split("\n") if "Model Name" in line), None
    )
    model = model_line.split(": ")[1] if model_line else "Unknown Model"

    chip_line = next((line for line in output.split("\n") if "Chip" in line), None)
    # Run sysctl off the event loop so it never blocks asyncio heartbeats/SSE.
    observed_chip = await to_thread.run_sync(observe_apple_chip)
    chip = observed_chip or (chip_line.split(": ")[1] if chip_line else "Unknown Chip")

    return (model, chip)
