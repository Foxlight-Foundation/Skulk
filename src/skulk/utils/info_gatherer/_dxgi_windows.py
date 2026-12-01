# ruff: noqa: E402
"""Win32 COM (``dxgi.dll``) and ``winreg`` queries for Windows node telemetry."""

import sys

assert sys.platform == "win32"

import ctypes
import ctypes.wintypes as wt
import winreg
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from skulk.utils.info_gatherer.windows_gpu import (
        DxgiAdapterReading,
        WindowsSystemRegistry,
    )

_DXGI_ERROR_NOT_FOUND = -2005270526  # 0x887A0002 as signed 32-bit HRESULT
_DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0
_DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL = 1


class _Guid(ctypes.Structure):
    _fields_ = (
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    )


class _Luid(ctypes.Structure):
    _fields_ = (
        ("LowPart", wt.DWORD),
        ("HighPart", wt.LONG),
    )


class _DxgiAdapterDesc1(ctypes.Structure):
    _fields_ = (
        ("Description", wt.WCHAR * 128),
        ("VendorId", wt.UINT),
        ("DeviceId", wt.UINT),
        ("SubSysId", wt.UINT),
        ("Revision", wt.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _Luid),
        ("Flags", wt.UINT),
    )


class _DxgiQueryVideoMemoryInfo(ctypes.Structure):
    _fields_ = (
        ("Budget", ctypes.c_uint64),
        ("CurrentUsage", ctypes.c_uint64),
        ("AvailableForReservation", ctypes.c_uint64),
        ("CurrentReservation", ctypes.c_uint64),
    )


_IID_IDXGI_FACTORY1 = _Guid(
    0x770AAE78,
    0xF26F,
    0x4DBA,
    (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
)
_IID_IDXGI_ADAPTER3 = _Guid(
    0x645967A4,
    0x1392,
    0x4310,
    (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD),
)


def _release_com_pointer(pointer: ctypes.c_void_p) -> None:
    """Call ``IUnknown::Release`` (vtbl slot 2) on a non-null COM interface pointer."""
    if not pointer.value:
        return
    vtbl = ctypes.cast(
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0],
        ctypes.POINTER(ctypes.c_void_p),
    )
    release = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vtbl[2])
    release(pointer)


def query_dxgi_adapters() -> "tuple[DxgiAdapterReading, ...]":
    """Enumerate all DXGI adapters passively via ``CreateDXGIFactory1``."""
    from skulk.utils.info_gatherer.windows_gpu import DxgiAdapterReading

    try:
        dxgi = ctypes.WinDLL("dxgi")
        create_factory = dxgi.CreateDXGIFactory1
        create_factory.argtypes = (
            ctypes.POINTER(_Guid),
            ctypes.POINTER(ctypes.c_void_p),
        )
        create_factory.restype = ctypes.c_long
    except OSError as error:
        logger.debug(f"dxgi.dll unavailable ({error}); skipping DXGI GPU enumeration")
        return ()

    factory = ctypes.c_void_p()
    hr = create_factory(ctypes.byref(_IID_IDXGI_FACTORY1), ctypes.byref(factory))
    if hr != 0 or not factory.value:
        logger.debug(f"CreateDXGIFactory1 returned 0x{hr & 0xFFFFFFFF:08x}")
        return ()

    readings: list[DxgiAdapterReading] = []
    try:
        factory_vtbl = ctypes.cast(
            ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        # IDXGIFactory1::EnumAdapters1 is vtbl slot 12.
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            wt.UINT,
            ctypes.POINTER(ctypes.c_void_p),
        )(factory_vtbl[12])

        adapter_index = 0
        while adapter_index < 32:
            adapter = ctypes.c_void_p()
            enum_hr = enum_adapters1(factory, adapter_index, ctypes.byref(adapter))
            if enum_hr == _DXGI_ERROR_NOT_FOUND or enum_hr != 0 or not adapter.value:
                break
            adapter_index += 1
            try:
                adapter_vtbl = ctypes.cast(
                    ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                query_interface = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(_Guid),
                    ctypes.POINTER(ctypes.c_void_p),
                )(adapter_vtbl[0])
                # IDXGIAdapter1::GetDesc1 is vtbl slot 10.
                get_desc1 = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(_DxgiAdapterDesc1),
                )(adapter_vtbl[10])

                desc = _DxgiAdapterDesc1()
                if get_desc1(adapter, ctypes.byref(desc)) != 0:
                    continue

                local_budget: int | None = None
                local_usage: int | None = None
                non_local_budget: int | None = None

                adapter3 = ctypes.c_void_p()
                if (
                    query_interface(
                        adapter,
                        ctypes.byref(_IID_IDXGI_ADAPTER3),
                        ctypes.byref(adapter3),
                    )
                    == 0
                    and adapter3.value
                ):
                    try:
                        adapter3_vtbl = ctypes.cast(
                            ctypes.cast(adapter3, ctypes.POINTER(ctypes.c_void_p))[0],
                            ctypes.POINTER(ctypes.c_void_p),
                        )
                        # IDXGIAdapter3::QueryVideoMemoryInfo is vtbl slot 14.
                        query_memory = ctypes.WINFUNCTYPE(
                            ctypes.c_long,
                            ctypes.c_void_p,
                            wt.UINT,
                            ctypes.c_int,
                            ctypes.POINTER(_DxgiQueryVideoMemoryInfo),
                        )(adapter3_vtbl[14])

                        local_info = _DxgiQueryVideoMemoryInfo()
                        if (
                            query_memory(
                                adapter3,
                                0,
                                _DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                                ctypes.byref(local_info),
                            )
                            == 0
                        ):
                            local_budget = int(local_info.Budget)
                            local_usage = int(local_info.CurrentUsage)

                        non_local_info = _DxgiQueryVideoMemoryInfo()
                        if (
                            query_memory(
                                adapter3,
                                0,
                                _DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                                ctypes.byref(non_local_info),
                            )
                            == 0
                        ):
                            non_local_budget = int(non_local_info.Budget)
                    finally:
                        _release_com_pointer(adapter3)

                readings.append(
                    DxgiAdapterReading(
                        description=str(desc.Description),
                        vendor_id=int(desc.VendorId),
                        device_id=int(desc.DeviceId),
                        flags=int(desc.Flags),
                        dedicated_video_memory_bytes=int(desc.DedicatedVideoMemory),
                        shared_system_memory_bytes=int(desc.SharedSystemMemory),
                        local_budget_bytes=local_budget,
                        local_usage_bytes=local_usage,
                        non_local_budget_bytes=non_local_budget,
                    )
                )
            finally:
                _release_com_pointer(adapter)
    except Exception as error:  # noqa: BLE001 - passive collector never raises
        logger.debug(f"DXGI adapter query failed: {error}")
    finally:
        _release_com_pointer(factory)

    return tuple(readings)


def _reg_str(root: int, subkey: str, value_name: str) -> str:
    """Read a string registry value from ``root\\subkey``, or ``''`` on failure."""
    try:
        with winreg.OpenKey(root, subkey) as key:
            value, _ = winreg.QueryValueEx(key, value_name)
    except OSError:
        return ""
    return value.strip() if isinstance(value, str) else ""


def _reg_int(root: int, subkey: str, value_name: str) -> int | None:
    """Read an integer registry value from ``root\\subkey``, or ``None``."""
    try:
        with winreg.OpenKey(root, subkey) as key:
            value, _ = winreg.QueryValueEx(key, value_name)
    except OSError:
        return None
    return (
        int(value) if isinstance(value, int) and not isinstance(value, bool) else None
    )


def read_windows_registry_strings() -> "WindowsSystemRegistry":
    """Read Windows version, build, BIOS model, and CPU brand from HKLM."""
    from skulk.utils.info_gatherer.windows_gpu import WindowsSystemRegistry

    nt_key = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
    bios_key = r"HARDWARE\DESCRIPTION\System\BIOS"
    cpu_key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    return WindowsSystemRegistry(
        product_name=_reg_str(winreg.HKEY_LOCAL_MACHINE, nt_key, "ProductName"),
        display_version=_reg_str(winreg.HKEY_LOCAL_MACHINE, nt_key, "DisplayVersion"),
        current_build_number=_reg_str(
            winreg.HKEY_LOCAL_MACHINE, nt_key, "CurrentBuildNumber"
        ),
        update_build_revision=_reg_int(winreg.HKEY_LOCAL_MACHINE, nt_key, "UBR"),
        processor_name=_reg_str(
            winreg.HKEY_LOCAL_MACHINE, cpu_key, "ProcessorNameString"
        ),
        system_manufacturer=_reg_str(
            winreg.HKEY_LOCAL_MACHINE, bios_key, "SystemManufacturer"
        ),
        system_product_name=_reg_str(
            winreg.HKEY_LOCAL_MACHINE, bios_key, "SystemProductName"
        ),
        base_board_product=_reg_str(
            winreg.HKEY_LOCAL_MACHINE, bios_key, "BaseBoardProduct"
        ),
    )
