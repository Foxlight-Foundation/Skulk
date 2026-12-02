# ruff: noqa: E402
"""Win32 COM (``dxgi.dll``), PDH (``pdh.dll``), Sysman, and ``winreg`` telemetry."""

import sys

assert sys.platform == "win32"

import contextlib
import ctypes
import ctypes.wintypes as wt
import math
import os
import re
import winreg
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, final

from loguru import logger

if TYPE_CHECKING:
    from skulk.utils.info_gatherer.windows_gpu import (
        DxgiAdapterReading,
        WindowsGpuTelemetrySnapshot,
        WindowsSystemRegistry,
    )

_DXGI_ERROR_NOT_FOUND = -2005270526  # 0x887A0002 as signed 32-bit HRESULT
_DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0
_DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL = 1
_AMD_PCI_VENDOR_ID = 0x1002
_AMD_LEGACY_DECIMAL_VENDOR_ID = 1002
_INTEL_PCI_VENDOR_ID = 0x8086
_MICROSOFT_PCI_VENDOR_ID = 0x1414
_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2

_ADL_MAX_PATH = 256
_ADL_PMLOG_MAX_SENSORS = 256
_ADL_OK = 0
_ODN_GPU_TOTAL_TEMP = 1
_OD6_POWER_TYPE_ASIC_TOTAL = 0
_KMTQAITYPE_ADAPTERADDRESS = 6

_PDH_FMT_DOUBLE = 0x00000200
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_PDH_LUID_INSTANCE_PATTERN = re.compile(
    r"^luid_0x([0-9a-fA-F]+)_0x([0-9a-fA-F]+)_phys_\d+$"
)

_ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES = 0x3
_ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES = 0x1000D
_ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES = 0x1
_ZES_STRUCTURE_TYPE_POWER_PROPERTIES = 0x0D
_ZES_STRUCTURE_TYPE_TEMP_PROPERTIES = 0x14
_ZES_STRUCTURE_TYPE_POWER_EXT_PROPERTIES = 0x28
_ZES_POWER_DOMAIN_SENTINEL = 0xFFFFFFFF
_ZES_TEMP_SENSORS_SENTINEL = 0x7FFFFFFF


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


class _PdhFmtCounterValueUnion(ctypes.Union):
    _fields_ = (
        ("longValue", wt.LONG),
        ("doubleValue", ctypes.c_double),
        ("largeValue", ctypes.c_int64),
    )


class _PdhFmtCounterValue(ctypes.Structure):
    _fields_ = (
        ("CStatus", wt.DWORD),
        ("u", _PdhFmtCounterValueUnion),
    )


class _PdhFmtCounterValueItemW(ctypes.Structure):
    _fields_ = (
        ("szName", wt.LPCWSTR),
        ("FmtValue", _PdhFmtCounterValue),
    )


class _ZeDeviceLuidExtProperties(ctypes.Structure):
    _fields_ = (
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("luid", ctypes.c_uint8 * 8),
        ("nodeMask", ctypes.c_uint32),
    )


class _ZeDeviceProperties(ctypes.Structure):
    _fields_ = (
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("vendorId", ctypes.c_uint32),
        ("deviceId", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("subdeviceId", ctypes.c_uint32),
        ("coreClockRate", ctypes.c_uint32),
        ("maxMemAllocSize", ctypes.c_uint64),
        ("maxHardwareContexts", ctypes.c_uint32),
        ("maxCommandQueuePriority", ctypes.c_uint32),
        ("numThreadsPerEU", ctypes.c_uint32),
        ("physicalEUSimdWidth", ctypes.c_uint32),
        ("numEUsPerSubslice", ctypes.c_uint32),
        ("numSubslicesPerSlice", ctypes.c_uint32),
        ("numSlices", ctypes.c_uint32),
        ("timerResolution", ctypes.c_uint64),
        ("timestampValidBits", ctypes.c_uint32),
        ("kernelTimestampValidBits", ctypes.c_uint32),
        ("uuid", ctypes.c_uint8 * 16),
        ("name", ctypes.c_char * 256),
    )


class _ZesDeviceProperties(ctypes.Structure):
    _fields_ = (
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("core", _ZeDeviceProperties),
        ("numSubdevices", ctypes.c_uint32),
        ("serialNumber", ctypes.c_char * 256),
        ("boardNumber", ctypes.c_char * 256),
        ("brandName", ctypes.c_char * 256),
        ("modelName", ctypes.c_char * 256),
        ("vendorName", ctypes.c_char * 256),
        ("driverVersion", ctypes.c_char * 256),
    )


class _ZesPowerExtProperties(ctypes.Structure):
    _fields_ = (
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("domain", ctypes.c_uint32),
        ("defaultLimit", ctypes.c_void_p),
    )


class _ZesPowerProperties(ctypes.Structure):
    _fields_ = (
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("onSubdevice", ctypes.c_bool),
        ("subdeviceId", ctypes.c_uint32),
        ("canControl", ctypes.c_bool),
        ("isEnergyThresholdSupported", ctypes.c_bool),
        ("defaultLimit", ctypes.c_int32),
        ("minLimit", ctypes.c_int32),
        ("maxLimit", ctypes.c_int32),
    )


class _ZesTempProperties(ctypes.Structure):
    _fields_ = (
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("onSubdevice", ctypes.c_bool),
        ("subdeviceId", ctypes.c_uint32),
        ("maxTemperature", ctypes.c_double),
        ("isCriticalTempSupported", ctypes.c_bool),
        ("isThreshold1Supported", ctypes.c_bool),
        ("isThreshold2Supported", ctypes.c_bool),
    )


class _ZesPowerEnergyCounter(ctypes.Structure):
    _fields_ = (
        ("energy", ctypes.c_uint64),
        ("timestamp", ctypes.c_uint64),
    )


class _AdlAdapterInfo(ctypes.Structure):
    _fields_ = (
        ("iSize", ctypes.c_int),
        ("iAdapterIndex", ctypes.c_int),
        ("strUDID", ctypes.c_char * _ADL_MAX_PATH),
        ("iBusNumber", ctypes.c_int),
        ("iDeviceNumber", ctypes.c_int),
        ("iFunctionNumber", ctypes.c_int),
        ("iVendorID", ctypes.c_int),
        ("strAdapterName", ctypes.c_char * _ADL_MAX_PATH),
        ("strDisplayName", ctypes.c_char * _ADL_MAX_PATH),
        ("iPresent", ctypes.c_int),
        ("iExist", ctypes.c_int),
        ("strDriverPath", ctypes.c_char * _ADL_MAX_PATH),
        ("strDriverPathExt", ctypes.c_char * _ADL_MAX_PATH),
        ("strPNPString", ctypes.c_char * _ADL_MAX_PATH),
        ("iOSDisplayIndex", ctypes.c_int),
    )


class _AdlSingleSensorData(ctypes.Structure):
    _fields_ = (
        ("supported", ctypes.c_int),
        ("value", ctypes.c_int),
    )


class _AdlPmLogDataOutput(ctypes.Structure):
    _fields_ = (
        ("size", ctypes.c_int),
        ("sensors", _AdlSingleSensorData * _ADL_PMLOG_MAX_SENSORS),
    )


_AdlMallocCallback = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_int)


class _D3dkmtOpenAdapterFromLuid(ctypes.Structure):
    _fields_ = (
        ("AdapterLuid", _Luid),
        ("hAdapter", wt.UINT),
    )


class _D3dkmtCloseAdapter(ctypes.Structure):
    _fields_ = (("hAdapter", wt.UINT),)


class _D3dkmtAdapterAddress(ctypes.Structure):
    _fields_ = (
        ("BusNumber", wt.UINT),
        ("DeviceNumber", wt.UINT),
        ("FunctionNumber", wt.UINT),
    )


class _D3dkmtQueryAdapterInfo(ctypes.Structure):
    _fields_ = (
        ("hAdapter", wt.UINT),
        ("Type", ctypes.c_uint),
        ("pPrivateDriverData", ctypes.c_void_p),
        ("PrivateDriverDataSize", wt.UINT),
    )


def _query_d3dkmt_adapter_bdf(luid: _Luid) -> tuple[int, int, int] | None:
    """Resolve a DXGI ``AdapterLuid`` to its physical PCI ``(bus, device, function)``."""
    try:
        system_root = os.environ.get("SYSTEMROOT") or r"C:\Windows"
        gdi32 = ctypes.WinDLL(os.path.join(system_root, "System32", "gdi32.dll"))
        open_fn = gdi32.D3DKMTOpenAdapterFromLuid
        open_fn.argtypes = (ctypes.POINTER(_D3dkmtOpenAdapterFromLuid),)
        open_fn.restype = ctypes.c_long
        query_fn = gdi32.D3DKMTQueryAdapterInfo
        query_fn.argtypes = (ctypes.POINTER(_D3dkmtQueryAdapterInfo),)
        query_fn.restype = ctypes.c_long
        close_fn = gdi32.D3DKMTCloseAdapter
        close_fn.argtypes = (ctypes.POINTER(_D3dkmtCloseAdapter),)
        close_fn.restype = ctypes.c_long

        opened = _D3dkmtOpenAdapterFromLuid(AdapterLuid=luid, hAdapter=0)
        if int(open_fn(ctypes.byref(opened))) != 0 or not opened.hAdapter:
            return None
        try:
            address = _D3dkmtAdapterAddress()
            query = _D3dkmtQueryAdapterInfo(
                hAdapter=opened.hAdapter,
                Type=_KMTQAITYPE_ADAPTERADDRESS,
                pPrivateDriverData=ctypes.cast(ctypes.byref(address), ctypes.c_void_p),
                PrivateDriverDataSize=ctypes.sizeof(address),
            )
            if int(query_fn(ctypes.byref(query))) != 0:
                return None
            return (
                int(address.BusNumber),
                int(address.DeviceNumber),
                int(address.FunctionNumber),
            )
        finally:
            close_req = _D3dkmtCloseAdapter(hAdapter=opened.hAdapter)
            with contextlib.suppress(Exception):
                close_fn(ctypes.byref(close_req))
    except Exception:  # noqa: BLE001 - optional physical-bus resolver
        return None


def _bind_pdh(pdh: Any) -> None:  # pyright: ignore[reportExplicitAny]
    """Bind 64-bit-safe ``argtypes`` and ``restype`` onto ``pdh.dll`` exports."""
    pdh.PdhOpenQueryW.argtypes = (
        wt.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(wt.HANDLE),
    )
    pdh.PdhOpenQueryW.restype = wt.DWORD
    pdh.PdhAddEnglishCounterW.argtypes = (
        wt.HANDLE,
        wt.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(wt.HANDLE),
    )
    pdh.PdhAddEnglishCounterW.restype = wt.DWORD
    pdh.PdhCollectQueryData.argtypes = (wt.HANDLE,)
    pdh.PdhCollectQueryData.restype = wt.DWORD
    pdh.PdhGetFormattedCounterArrayW.argtypes = (
        wt.HANDLE,
        wt.DWORD,
        ctypes.POINTER(wt.DWORD),
        ctypes.POINTER(wt.DWORD),
        ctypes.c_void_p,
    )
    pdh.PdhGetFormattedCounterArrayW.restype = wt.DWORD
    pdh.PdhCloseQuery.argtypes = (wt.HANDLE,)
    pdh.PdhCloseQuery.restype = wt.DWORD


def _read_pdh_large_items(
    pdh: Any,  # pyright: ignore[reportExplicitAny]
    counter: wt.HANDLE,
) -> list[tuple[str, int]]:
    """Read ``(instance_name, int64_value)`` pairs from a collected PDH counter."""
    from skulk.utils.info_gatherer.windows_gpu import is_valid_pdh_counter_status

    buffer_size = wt.DWORD(0)
    item_count = wt.DWORD(0)
    first_rc = (
        int(
            pdh.PdhGetFormattedCounterArrayW(
                counter,
                _PDH_FMT_LARGE,
                ctypes.byref(buffer_size),
                ctypes.byref(item_count),
                None,
            )
        )
        & 0xFFFFFFFF
    )
    if (
        first_rc not in (0, _PDH_MORE_DATA)
        or buffer_size.value == 0
        or item_count.value == 0
    ):
        return []
    raw_buffer = (ctypes.c_byte * buffer_size.value)()
    second_rc = (
        int(
            pdh.PdhGetFormattedCounterArrayW(
                counter,
                _PDH_FMT_LARGE,
                ctypes.byref(buffer_size),
                ctypes.byref(item_count),
                ctypes.cast(raw_buffer, ctypes.c_void_p),
            )
        )
        & 0xFFFFFFFF
    )
    if second_rc != 0:
        return []
    items = ctypes.cast(raw_buffer, ctypes.POINTER(_PdhFmtCounterValueItemW))
    results: list[tuple[str, int]] = []
    for index in range(item_count.value):
        item = items[index]
        if not is_valid_pdh_counter_status(int(item.FmtValue.CStatus)) or not item.szName:
            continue
        results.append((str(item.szName), int(item.FmtValue.u.largeValue)))
    return results


def _read_pdh_double_items(
    pdh: Any,  # pyright: ignore[reportExplicitAny]
    counter: wt.HANDLE,
) -> list[tuple[str, float]]:
    """Read ``(instance_name, float_value)`` pairs from a collected PDH counter."""
    from skulk.utils.info_gatherer.windows_gpu import is_valid_pdh_counter_status

    buffer_size = wt.DWORD(0)
    item_count = wt.DWORD(0)
    first_rc = (
        int(
            pdh.PdhGetFormattedCounterArrayW(
                counter,
                _PDH_FMT_DOUBLE,
                ctypes.byref(buffer_size),
                ctypes.byref(item_count),
                None,
            )
        )
        & 0xFFFFFFFF
    )
    if (
        first_rc not in (0, _PDH_MORE_DATA)
        or buffer_size.value == 0
        or item_count.value == 0
    ):
        return []
    raw_buffer = (ctypes.c_byte * buffer_size.value)()
    second_rc = (
        int(
            pdh.PdhGetFormattedCounterArrayW(
                counter,
                _PDH_FMT_DOUBLE,
                ctypes.byref(buffer_size),
                ctypes.byref(item_count),
                ctypes.cast(raw_buffer, ctypes.c_void_p),
            )
        )
        & 0xFFFFFFFF
    )
    if second_rc != 0:
        return []
    items = ctypes.cast(raw_buffer, ctypes.POINTER(_PdhFmtCounterValueItemW))
    results: list[tuple[str, float]] = []
    for index in range(item_count.value):
        item = items[index]
        if not is_valid_pdh_counter_status(int(item.FmtValue.CStatus)) or not item.szName:
            continue
        results.append((str(item.szName), float(item.FmtValue.u.doubleValue)))
    return results


def _parse_dedicated_usage_by_luid(
    items: list[tuple[str, int]],
) -> dict[tuple[int, int], int]:
    """Sum WDDM ``Dedicated Usage`` bytes per DXGI adapter LUID ``(HighPart, LowPart)``."""
    usage_by_luid: dict[tuple[int, int], int] = {}
    for instance_name, raw_value in items:
        match = _PDH_LUID_INSTANCE_PATTERN.match(instance_name)
        if match is None:
            continue
        high = int(match.group(1), 16) & 0xFFFFFFFF
        low = int(match.group(2), 16) & 0xFFFFFFFF
        value = max(0, raw_value)
        usage_by_luid[(high, low)] = usage_by_luid.get((high, low), 0) + value
    return usage_by_luid


def _query_pdh_dedicated_usage_by_luid() -> dict[tuple[int, int], int]:
    """One-shot adapter-wide WDDM dedicated VRAM usage query keyed by LUID."""
    try:
        pdh = ctypes.WinDLL("pdh")
        _bind_pdh(pdh)
    except OSError:
        return {}

    query = wt.HANDLE()
    if (
        pdh.PdhOpenQueryW(None, ctypes.c_void_p(0), ctypes.byref(query)) != 0
        or not query.value
    ):
        return {}

    try:
        counter = wt.HANDLE()
        add_status = pdh.PdhAddEnglishCounterW(
            query,
            r"\GPU Adapter Memory(*)\Dedicated Usage",
            ctypes.c_void_p(0),
            ctypes.byref(counter),
        )
        if add_status != 0 or pdh.PdhCollectQueryData(query) != 0:
            return {}
        return _parse_dedicated_usage_by_luid(_read_pdh_large_items(pdh, counter))
    except Exception as error:  # noqa: BLE001 - passive collector never raises
        logger.debug(f"PDH GPU Adapter Memory query failed: {error}")
        return {}
    finally:
        pdh.PdhCloseQuery(query)


@dataclass
class _IntelDeviceHandles:
    temp_sensors: tuple[int, ...] = ()
    card_power_domain: int | None = None
    package_power_domain: int | None = None
    last_energy: dict[int, tuple[int, int]] = field(default_factory=dict)

    def tracked_power_handles(self) -> tuple[int, ...]:
        handles: list[int] = []
        if self.card_power_domain is not None:
            handles.append(self.card_power_domain)
        if (
            self.package_power_domain is not None
            and self.package_power_domain not in handles
        ):
            handles.append(self.package_power_domain)
        return tuple(handles)


@final
class _IntelSysmanReader:
    """Lazy LUID-keyed Intel Level Zero Sysman reader for temperature and power."""

    def __init__(self) -> None:
        self._initialized = False
        self._ze: Any = None  # pyright: ignore[reportExplicitAny]
        self._devices_by_luid: dict[tuple[int, int], _IntelDeviceHandles] = {}

    def _query_uuid_to_luid(
        self,
        ze: Any,  # pyright: ignore[reportExplicitAny]
    ) -> dict[bytes, tuple[int, int]]:
        """Build ``device_uuid -> (luid_high, luid_low)`` from Level Zero Core."""
        uuid_to_luid: dict[bytes, tuple[int, int]] = {}
        if int(ze.zeInit(0)) != 0:
            return uuid_to_luid
        drv_count = ctypes.c_uint32(0)
        if int(ze.zeDriverGet(ctypes.byref(drv_count), None)) != 0 or drv_count.value == 0:
            return uuid_to_luid
        drivers = (ctypes.c_void_p * drv_count.value)()
        if int(ze.zeDriverGet(ctypes.byref(drv_count), drivers)) != 0:
            return uuid_to_luid

        for drv_idx in range(drv_count.value):
            drv = drivers[drv_idx]
            if not drv:
                continue
            dev_count = ctypes.c_uint32(0)
            if (
                int(ze.zeDeviceGet(ctypes.c_void_p(drv), ctypes.byref(dev_count), None))
                != 0
                or dev_count.value == 0
            ):
                continue
            devs = (ctypes.c_void_p * dev_count.value)()
            if int(ze.zeDeviceGet(ctypes.c_void_p(drv), ctypes.byref(dev_count), devs)) != 0:
                continue
            for dev_idx in range(dev_count.value):
                dev = devs[dev_idx]
                if not dev:
                    continue
                luid_ext = _ZeDeviceLuidExtProperties(
                    stype=_ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES,
                    pNext=None,
                )
                props = _ZeDeviceProperties(
                    stype=_ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES,
                    pNext=ctypes.cast(ctypes.byref(luid_ext), ctypes.c_void_p),
                )
                if (
                    int(
                        ze.zeDeviceGetProperties(
                            ctypes.c_void_p(dev), ctypes.byref(props)
                        )
                    )
                    != 0
                ):
                    continue
                low = int.from_bytes(bytes(luid_ext.luid[:4]), "little") & 0xFFFFFFFF
                high = int.from_bytes(bytes(luid_ext.luid[4:8]), "little") & 0xFFFFFFFF
                if luid_ext.nodeMask == 0 and (high, low) == (0, 0):
                    continue
                uuid_to_luid[bytes(props.uuid)] = (high, low)
        return uuid_to_luid

    def ensure_initialized(self) -> None:
        """Initialize ``ze_loader.dll`` Sysman once and index Intel GPUs by DXGI LUID."""
        if self._initialized:
            return
        self._initialized = True
        from skulk.utils.info_gatherer.windows_gpu import (
            select_sysman_gpu_temp_sensor_handles,
            select_sysman_power_domain_handles,
        )

        try:
            os.environ.setdefault("ZES_ENABLE_SYSMAN", "1")
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.SetEnvironmentVariableW.argtypes = (wt.LPCWSTR, wt.LPCWSTR)
            kernel32.SetEnvironmentVariableW.restype = wt.BOOL
            kernel32.SetEnvironmentVariableW("ZES_ENABLE_SYSMAN", "1")

            ze = ctypes.WinDLL("ze_loader.dll")
            ze.zesInit.argtypes = (ctypes.c_uint32,)
            ze.zesInit.restype = ctypes.c_uint32
            ze.zeInit.argtypes = (ctypes.c_uint32,)
            ze.zeInit.restype = ctypes.c_uint32
            ze.zeDriverGet.argtypes = (
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
            )
            ze.zeDriverGet.restype = ctypes.c_uint32
            ze.zeDeviceGet.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
            )
            ze.zeDeviceGet.restype = ctypes.c_uint32
            ze.zeDeviceGetProperties.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(_ZeDeviceProperties),
            )
            ze.zeDeviceGetProperties.restype = ctypes.c_uint32
            ze.zesDriverGet.argtypes = (
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
            )
            ze.zesDriverGet.restype = ctypes.c_uint32
            ze.zesDeviceGet.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
            )
            ze.zesDeviceGet.restype = ctypes.c_uint32
            ze.zesDeviceGetProperties.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(_ZesDeviceProperties),
            )
            ze.zesDeviceGetProperties.restype = ctypes.c_uint32
            ze.zesDeviceEnumTemperatureSensors.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
            )
            ze.zesDeviceEnumTemperatureSensors.restype = ctypes.c_uint32
            has_temp_props_fn = hasattr(ze, "zesTemperatureGetProperties")
            if has_temp_props_fn:
                ze.zesTemperatureGetProperties.argtypes = (
                    ctypes.c_void_p,
                    ctypes.POINTER(_ZesTempProperties),
                )
                ze.zesTemperatureGetProperties.restype = ctypes.c_uint32
            ze.zesTemperatureGetState.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_double),
            )
            ze.zesTemperatureGetState.restype = ctypes.c_uint32
            ze.zesDeviceEnumPowerDomains.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
            )
            ze.zesDeviceEnumPowerDomains.restype = ctypes.c_uint32
            ze.zesPowerGetProperties.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(_ZesPowerProperties),
            )
            ze.zesPowerGetProperties.restype = ctypes.c_uint32
            ze.zesPowerGetEnergyCounter.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(_ZesPowerEnergyCounter),
            )
            ze.zesPowerGetEnergyCounter.restype = ctypes.c_uint32
            has_card_domain_fn = hasattr(ze, "zesDeviceGetCardPowerDomain")
            if has_card_domain_fn:
                ze.zesDeviceGetCardPowerDomain.argtypes = (
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                ze.zesDeviceGetCardPowerDomain.restype = ctypes.c_uint32

            # zesInit must run before zeInit so standalone Sysman drivers stay active.
            if int(ze.zesInit(0)) != 0:
                return
            uuid_to_luid = self._query_uuid_to_luid(ze)
            if not uuid_to_luid:
                return

            drv_count = ctypes.c_uint32(0)
            if int(ze.zesDriverGet(ctypes.byref(drv_count), None)) != 0 or drv_count.value == 0:
                return
            drivers = (ctypes.c_void_p * drv_count.value)()
            if int(ze.zesDriverGet(ctypes.byref(drv_count), drivers)) != 0:
                return

            devices_by_luid: dict[tuple[int, int], _IntelDeviceHandles] = {}
            for drv_idx in range(drv_count.value):
                drv = drivers[drv_idx]
                if not drv:
                    continue
                dev_count = ctypes.c_uint32(0)
                if (
                    int(ze.zesDeviceGet(ctypes.c_void_p(drv), ctypes.byref(dev_count), None))
                    != 0
                    or dev_count.value == 0
                ):
                    continue
                devs = (ctypes.c_void_p * dev_count.value)()
                if int(ze.zesDeviceGet(ctypes.c_void_p(drv), ctypes.byref(dev_count), devs)) != 0:
                    continue
                for dev_idx in range(dev_count.value):
                    dev = devs[dev_idx]
                    if not dev:
                        continue
                    zes_props = _ZesDeviceProperties(
                        stype=_ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES,
                        pNext=None,
                    )
                    zes_props.core.stype = _ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
                    if (
                        int(
                            ze.zesDeviceGetProperties(
                                ctypes.c_void_p(dev), ctypes.byref(zes_props)
                            )
                        )
                        != 0
                    ):
                        continue
                    luid = uuid_to_luid.get(bytes(zes_props.core.uuid))
                    if luid is None:
                        continue

                    t_count = ctypes.c_uint32(0)
                    sensor_entries: list[tuple[int, int]] = []
                    if (
                        has_temp_props_fn
                        and int(
                            ze.zesDeviceEnumTemperatureSensors(
                                ctypes.c_void_p(dev), ctypes.byref(t_count), None
                            )
                        )
                        == 0
                        and t_count.value > 0
                    ):
                        t_arr = (ctypes.c_void_p * t_count.value)()
                        if (
                            int(
                                ze.zesDeviceEnumTemperatureSensors(
                                    ctypes.c_void_p(dev), ctypes.byref(t_count), t_arr
                                )
                            )
                            == 0
                        ):
                            for raw_temp in t_arr:
                                if not raw_temp:
                                    continue
                                t_props = _ZesTempProperties(
                                    stype=_ZES_STRUCTURE_TYPE_TEMP_PROPERTIES,
                                    pNext=None,
                                    type=_ZES_TEMP_SENSORS_SENTINEL,
                                )
                                if (
                                    int(
                                        ze.zesTemperatureGetProperties(
                                            ctypes.c_void_p(raw_temp),
                                            ctypes.byref(t_props),
                                        )
                                    )
                                    == 0
                                ):
                                    sensor_entries.append(
                                        (int(raw_temp), int(t_props.type))
                                    )
                    temp_handles = select_sysman_gpu_temp_sensor_handles(sensor_entries)

                    explicit_card_handle: int | None = None
                    if has_card_domain_fn:
                        card_ptr = ctypes.c_void_p()
                        if (
                            int(
                                ze.zesDeviceGetCardPowerDomain(
                                    ctypes.c_void_p(dev), ctypes.byref(card_ptr)
                                )
                            )
                            == 0
                            and card_ptr.value
                        ):
                            explicit_card_handle = int(card_ptr.value)

                    p_count = ctypes.c_uint32(0)
                    domain_entries: list[tuple[int, bool, int]] = []
                    if (
                        int(
                            ze.zesDeviceEnumPowerDomains(
                                ctypes.c_void_p(dev), ctypes.byref(p_count), None
                            )
                        )
                        == 0
                        and p_count.value > 0
                    ):
                        p_arr = (ctypes.c_void_p * p_count.value)()
                        if (
                            int(
                                ze.zesDeviceEnumPowerDomains(
                                    ctypes.c_void_p(dev), ctypes.byref(p_count), p_arr
                                )
                            )
                            == 0
                        ):
                            for raw_handle in p_arr:
                                if not raw_handle:
                                    continue
                                p_ext = _ZesPowerExtProperties(
                                    stype=_ZES_STRUCTURE_TYPE_POWER_EXT_PROPERTIES,
                                    pNext=None,
                                    domain=_ZES_POWER_DOMAIN_SENTINEL,
                                    defaultLimit=None,
                                )
                                p_props = _ZesPowerProperties(
                                    stype=_ZES_STRUCTURE_TYPE_POWER_PROPERTIES,
                                    pNext=ctypes.cast(
                                        ctypes.byref(p_ext), ctypes.c_void_p
                                    ),
                                )
                                if (
                                    int(
                                        ze.zesPowerGetProperties(
                                            ctypes.c_void_p(raw_handle),
                                            ctypes.byref(p_props),
                                        )
                                    )
                                    == 0
                                ):
                                    domain_entries.append(
                                        (
                                            int(raw_handle),
                                            bool(p_props.onSubdevice),
                                            int(p_ext.domain),
                                        )
                                    )

                    card_handle, package_handle = select_sysman_power_domain_handles(
                        explicit_card_handle=explicit_card_handle,
                        domain_entries=domain_entries,
                    )
                    devices_by_luid[luid] = _IntelDeviceHandles(
                        temp_sensors=tuple(temp_handles),
                        card_power_domain=card_handle,
                        package_power_domain=package_handle,
                    )

            self._ze = ze
            self._devices_by_luid = devices_by_luid
        except Exception as error:  # noqa: BLE001 - optional vendor DLL probe
            logger.debug(f"Intel Level Zero Sysman unavailable: {error}")
            self._ze = None
            self._devices_by_luid = {}

    def prime(self) -> None:
        """Record baseline energy counters for each LUID-matched Intel device."""
        self.ensure_initialized()
        if self._ze is None:
            return
        for dev in self._devices_by_luid.values():
            for handle in dev.tracked_power_handles():
                counter = _ZesPowerEnergyCounter()
                with contextlib.suppress(Exception):
                    if (
                        int(
                            self._ze.zesPowerGetEnergyCounter(
                                ctypes.c_void_p(handle), ctypes.byref(counter)
                            )
                        )
                        == 0
                    ):
                        dev.last_energy[handle] = (
                            int(counter.energy),
                            int(counter.timestamp),
                        )

    def read_by_luid(
        self, luid: tuple[int, int], *, is_unified: bool
    ) -> tuple[float | None, float | None]:
        """Return ``(temperature_celsius, power_watts)`` for adapter ``luid``.

        Discrete Intel GPUs read only a verified ``ZES_POWER_DOMAIN_CARD`` domain
        (never reporting partial package power as whole-card board power). Unified
        Intel iGPUs read only a verified ``ZES_POWER_DOMAIN_PACKAGE`` domain for
        the SoC package fallback when PDH ``Energy Meter`` is unavailable.
        """
        self.ensure_initialized()
        if self._ze is None:
            return None, None
        dev = self._devices_by_luid.get(luid)
        if dev is None:
            return None, None

        max_temp: float | None = None
        for handle in dev.temp_sensors:
            temp_val = ctypes.c_double(0.0)
            try:
                if (
                    int(
                        self._ze.zesTemperatureGetState(
                            ctypes.c_void_p(handle), ctypes.byref(temp_val)
                        )
                    )
                    == 0
                ):
                    celsius = float(temp_val.value)
                    if (
                        math.isfinite(celsius)
                        and 0.0 < celsius < 150.0
                        and (max_temp is None or celsius > max_temp)
                    ):
                        max_temp = celsius
            except Exception:  # noqa: BLE001
                continue

        target_power = dev.package_power_domain if is_unified else dev.card_power_domain
        watts: float | None = None
        if target_power is not None:
            counter = _ZesPowerEnergyCounter()
            with contextlib.suppress(Exception):
                if (
                    int(
                        self._ze.zesPowerGetEnergyCounter(
                            ctypes.c_void_p(target_power),
                            ctypes.byref(counter),
                        )
                    )
                    == 0
                ):
                    cur_energy = int(counter.energy)
                    cur_ts = int(counter.timestamp)
                    previous = dev.last_energy.get(target_power)
                    dev.last_energy[target_power] = (cur_energy, cur_ts)
                    if (
                        previous is not None
                        and cur_energy >= previous[0]
                        and cur_ts > previous[1]
                    ):
                        candidate = (cur_energy - previous[0]) / (cur_ts - previous[1])
                        if math.isfinite(candidate) and 0.0 < candidate <= 2000.0:
                            watts = candidate

        return max_temp, watts


@final
class _AmdAdlReader:
    """Lazy passive AMD Display Library (``atiadlxx.dll``) sensor reader.

    Queries Overdrive8 ``ADL2_New_QueryPMLogData_Get`` for GPU edge/GFX die
    temperature and board/ASIC power on discrete Radeon cards (or GFX/ASIC power
    on Ryzen APUs), falling back to OverdriveN / Overdrive6 temperature and
    8-fractional-bit ASIC power on older GCN / Vega drivers.
    """

    def __init__(self) -> None:
        self._initialized = False
        self._adl: Any = None  # pyright: ignore[reportExplicitAny]
        self._context = ctypes.c_void_p()
        self._malloc_cb: Any = None  # pyright: ignore[reportExplicitAny]
        self._physical_adapters: tuple[
            tuple[int, tuple[int, int, int], int | None], ...
        ] = ()
        self._query_pmlog: Any = None  # pyright: ignore[reportExplicitAny]
        self._odn_temp: Any = None  # pyright: ignore[reportExplicitAny]
        self._od6_temp: Any = None  # pyright: ignore[reportExplicitAny]
        self._od6_power: Any = None  # pyright: ignore[reportExplicitAny]
        self._destroy_ctx: Any = None  # pyright: ignore[reportExplicitAny]

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        from skulk.utils.info_gatherer.windows_gpu import (
            deduplicate_amd_adl_adapters,
            parse_amd_adl_pci_device_id,
        )

        try:
            system_root = os.environ.get("SYSTEMROOT") or r"C:\Windows"
            dll_path = os.path.join(system_root, "System32", "atiadlxx.dll")
            adl = ctypes.WinDLL(dll_path)

            crt_malloc = ctypes.cdll.ucrtbase.malloc
            crt_malloc.argtypes = (ctypes.c_size_t,)
            crt_malloc.restype = ctypes.c_void_p

            def _alloc(size: int) -> int:
                ptr = crt_malloc(max(int(size), 1))
                return int(ptr) if ptr else 0

            malloc_cb = _AdlMallocCallback(_alloc)

            create_ctx = adl.ADL2_Main_Control_Create
            create_ctx.argtypes = (
                _AdlMallocCallback,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
            )
            create_ctx.restype = ctypes.c_int

            destroy_ctx = adl.ADL2_Main_Control_Destroy
            destroy_ctx.argtypes = (ctypes.c_void_p,)
            destroy_ctx.restype = ctypes.c_int

            num_adapters_fn = adl.ADL2_Adapter_NumberOfAdapters_Get
            num_adapters_fn.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )
            num_adapters_fn.restype = ctypes.c_int

            adapter_info_fn = adl.ADL2_Adapter_AdapterInfo_Get
            adapter_info_fn.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(_AdlAdapterInfo),
                ctypes.c_int,
            )
            adapter_info_fn.restype = ctypes.c_int

            ctx = ctypes.c_void_p()
            if int(create_ctx(malloc_cb, 1, ctypes.byref(ctx))) != _ADL_OK or not ctx.value:
                return

            try:
                count = ctypes.c_int(0)
                if (
                    int(num_adapters_fn(ctx, ctypes.byref(count))) != _ADL_OK
                    or count.value <= 0
                ):
                    destroy_ctx(ctx)
                    return

                capped_count = min(int(count.value), 64)
                info_array = (_AdlAdapterInfo * capped_count)()
                for idx in range(capped_count):
                    info_array[idx].iSize = ctypes.sizeof(_AdlAdapterInfo)
                if (
                    int(
                        adapter_info_fn(
                            ctx,
                            ctypes.cast(info_array, ctypes.POINTER(_AdlAdapterInfo)),
                            ctypes.sizeof(info_array),
                        )
                    )
                    != _ADL_OK
                ):
                    destroy_ctx(ctx)
                    return

                raw_entries: list[tuple[int, int, int, int, bool, bool, int | None]] = []
                for idx in range(capped_count):
                    item = info_array[idx]
                    pnp = bytes(item.strPNPString).split(b"\x00", 1)[0].decode(
                        "ascii", errors="ignore"
                    )
                    udid = bytes(item.strUDID).split(b"\x00", 1)[0].decode(
                        "ascii", errors="ignore"
                    )
                    pci_dev = parse_amd_adl_pci_device_id(pnp, udid)
                    vendor = int(item.iVendorID)
                    if (
                        vendor not in (_AMD_PCI_VENDOR_ID, _AMD_LEGACY_DECIMAL_VENDOR_ID)
                        and pci_dev is None
                    ):
                        continue
                    raw_entries.append(
                        (
                            int(item.iAdapterIndex),
                            int(item.iBusNumber),
                            int(item.iDeviceNumber),
                            int(item.iFunctionNumber),
                            bool(item.iExist),
                            bool(item.iPresent),
                            pci_dev,
                        )
                    )

                physical = deduplicate_amd_adl_adapters(raw_entries)
                if not physical:
                    destroy_ctx(ctx)
                    return

                with contextlib.suppress(AttributeError):
                    fn = adl.ADL2_New_QueryPMLogData_Get
                    fn.argtypes = (
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.POINTER(_AdlPmLogDataOutput),
                    )
                    fn.restype = ctypes.c_int
                    self._query_pmlog = fn

                with contextlib.suppress(AttributeError):
                    fn = adl.ADL2_OverdriveN_Temperature_Get
                    fn.argtypes = (
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_int),
                    )
                    fn.restype = ctypes.c_int
                    self._odn_temp = fn

                with contextlib.suppress(AttributeError):
                    fn = adl.ADL2_Overdrive6_Temperature_Get
                    fn.argtypes = (
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_int),
                    )
                    fn.restype = ctypes.c_int
                    self._od6_temp = fn

                with contextlib.suppress(AttributeError):
                    fn = adl.ADL2_Overdrive6_CurrentPower_Get
                    fn.argtypes = (
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_int),
                    )
                    fn.restype = ctypes.c_int
                    self._od6_power = fn

                self._adl = adl
                self._context = ctx
                self._malloc_cb = malloc_cb
                self._destroy_ctx = destroy_ctx
                self._physical_adapters = physical
            except Exception:
                with contextlib.suppress(Exception):
                    destroy_ctx(ctx)
                raise
        except Exception as error:  # noqa: BLE001 - optional vendor DLL probe
            logger.debug(f"AMD Display Library (atiadlxx.dll) unavailable: {error}")
            self._adl = None
            self._context = ctypes.c_void_p()
            self._physical_adapters = ()

    def _read_adapter_index(
        self, adapter_index: int, *, is_unified: bool
    ) -> tuple[float | None, float | None]:
        from skulk.utils.info_gatherer.windows_gpu import (
            extract_amd_pmlog_metrics,
            normalize_amd_overdrive6_q8_watts,
            normalize_amd_overdrive_millidegrees,
        )

        if self._adl is None or not self._context.value:
            return None, None

        temp_c: float | None = None
        power_w: float | None = None

        if self._query_pmlog is not None:
            pmlog = _AdlPmLogDataOutput(size=ctypes.sizeof(_AdlPmLogDataOutput))
            with contextlib.suppress(Exception):
                if (
                    int(
                        self._query_pmlog(
                            self._context, adapter_index, ctypes.byref(pmlog)
                        )
                    )
                    == _ADL_OK
                ):
                    sensor_map = {
                        idx: (
                            bool(pmlog.sensors[idx].supported),
                            int(pmlog.sensors[idx].value),
                        )
                        for idx in range(_ADL_PMLOG_MAX_SENSORS)
                        if pmlog.sensors[idx].supported
                    }
                    temp_c, power_w = extract_amd_pmlog_metrics(
                        sensor_map, is_unified=is_unified
                    )

        if temp_c is None and self._odn_temp is not None:
            raw_temp = ctypes.c_int(0)
            with contextlib.suppress(Exception):
                if (
                    int(
                        self._odn_temp(
                            self._context,
                            adapter_index,
                            _ODN_GPU_TOTAL_TEMP,
                            ctypes.byref(raw_temp),
                        )
                    )
                    == _ADL_OK
                ):
                    temp_c = normalize_amd_overdrive_millidegrees(int(raw_temp.value))

        if temp_c is None and self._od6_temp is not None:
            raw_temp = ctypes.c_int(0)
            with contextlib.suppress(Exception):
                if (
                    int(
                        self._od6_temp(
                            self._context, adapter_index, ctypes.byref(raw_temp)
                        )
                    )
                    == _ADL_OK
                ):
                    temp_c = normalize_amd_overdrive_millidegrees(int(raw_temp.value))

        if power_w is None and not is_unified and self._od6_power is not None:
            raw_power = ctypes.c_int(0)
            with contextlib.suppress(Exception):
                if (
                    int(
                        self._od6_power(
                            self._context,
                            adapter_index,
                            _OD6_POWER_TYPE_ASIC_TOTAL,
                            ctypes.byref(raw_power),
                        )
                    )
                    == _ADL_OK
                ):
                    power_w = normalize_amd_overdrive6_q8_watts(int(raw_power.value))

        return temp_c, power_w

    def read_for_dxgi_devices(
        self, specs: list[tuple[int, tuple[int, int, int] | None, bool]]
    ) -> tuple[tuple[float | None, float | None], ...]:
        """Return ``(temperature_celsius, power_watts)`` per ``(device_id, pci_bdf, is_unified)``."""
        from skulk.utils.info_gatherer.windows_gpu import match_amd_adl_adapter_indices

        self.ensure_initialized()
        if not specs or self._adl is None or not self._physical_adapters:
            return tuple((None, None) for _ in specs)
        matched_indices = match_amd_adl_adapter_indices(
            [(dev_id, bdf) for dev_id, bdf, _is_unified in specs],
            self._physical_adapters,
        )
        return tuple(
            self._read_adapter_index(adl_idx, is_unified=is_unified)
            if adl_idx is not None
            else (None, None)
            for adl_idx, (_dev_id, _bdf, is_unified) in zip(
                matched_indices, specs, strict=True
            )
        )

    def close(self) -> None:
        """Destroy the ADL2 context handle idempotently."""
        if self._destroy_ctx is not None and self._context.value:
            with contextlib.suppress(Exception):
                self._destroy_ctx(self._context)
        self._context = ctypes.c_void_p()
        self._adl = None
        self._physical_adapters = ()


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


def _enumerate_dxgi_adapters_with_metrics(
    *,
    dedicated_usage_by_luid: dict[tuple[int, int], int],
    utilization_by_luid: dict[tuple[int, int], float] | None = None,
    igpu_power_watts: float | None = None,
    intel_sysman: _IntelSysmanReader | None = None,
    amd_adl: _AmdAdlReader | None = None,
) -> tuple["tuple[DxgiAdapterReading, ...]", float | None]:
    """Enumerate DXGI adapters and attach optional PDH, Sysman, and ADL readings."""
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
        return (), None

    factory = ctypes.c_void_p()
    hr = create_factory(ctypes.byref(_IID_IDXGI_FACTORY1), ctypes.byref(factory))
    if hr != 0 or not factory.value:
        logger.debug(f"CreateDXGIFactory1 returned 0x{hr & 0xFFFFFFFF:08x}")
        return (), None

    readings: list[DxgiAdapterReading] = []
    amd_bdf_by_reading_index: dict[int, tuple[int, int, int] | None] = {}
    intel_unified_pkg_watts: float | None = None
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

                vendor_id = int(desc.VendorId)
                flags = int(desc.Flags)
                dedicated_mem = int(desc.DedicatedVideoMemory)
                is_software = bool(flags & _DXGI_ADAPTER_FLAG_SOFTWARE) or (
                    vendor_id == _MICROSOFT_PCI_VENDOR_ID
                )
                is_unified = (
                    (non_local_budget == 0 or dedicated_mem <= 0)
                    if non_local_budget is not None
                    else dedicated_mem <= 0
                )

                luid_key = (
                    int(desc.AdapterLuid.HighPart) & 0xFFFFFFFF,
                    int(desc.AdapterLuid.LowPart) & 0xFFFFFFFF,
                )
                util_pct = (
                    utilization_by_luid.get(luid_key)
                    if utilization_by_luid is not None and not is_software
                    else None
                )
                temp_c: float | None = None
                power_w: float | None = None
                if not is_software and vendor_id == _INTEL_PCI_VENDOR_ID:
                    if intel_sysman is not None:
                        temp_c, sysman_w = intel_sysman.read_by_luid(
                            luid_key, is_unified=is_unified
                        )
                        if is_unified:
                            if intel_unified_pkg_watts is None and sysman_w is not None:
                                intel_unified_pkg_watts = sysman_w
                            power_w = igpu_power_watts
                        else:
                            power_w = sysman_w
                    elif is_unified:
                        power_w = igpu_power_watts
                elif not is_software and is_unified:
                    power_w = igpu_power_watts

                if (
                    amd_adl is not None
                    and not is_software
                    and vendor_id == _AMD_PCI_VENDOR_ID
                ):
                    amd_bdf_by_reading_index[len(readings)] = _query_d3dkmt_adapter_bdf(
                        desc.AdapterLuid
                    )

                readings.append(
                    DxgiAdapterReading(
                        description=str(desc.Description),
                        vendor_id=vendor_id,
                        device_id=int(desc.DeviceId),
                        flags=flags,
                        dedicated_video_memory_bytes=dedicated_mem,
                        shared_system_memory_bytes=int(desc.SharedSystemMemory),
                        local_budget_bytes=local_budget,
                        local_usage_bytes=local_usage,
                        non_local_budget_bytes=non_local_budget,
                        dedicated_usage_bytes=dedicated_usage_by_luid.get(luid_key),
                        utilization_percent=util_pct,
                        power_watts=power_w,
                        temperature_celsius=temp_c,
                    )
                )
            finally:
                _release_com_pointer(adapter)
    except Exception as error:  # noqa: BLE001 - passive collector never raises
        logger.debug(f"DXGI adapter query failed: {error}")
    finally:
        _release_com_pointer(factory)

    if amd_adl is not None and readings:
        from skulk.utils.info_gatherer.windows_gpu import (
            is_software_dxgi_adapter,
            is_unified_dxgi_adapter,
        )

        amd_indices = [
            idx
            for idx, reading in enumerate(readings)
            if reading.vendor_id == _AMD_PCI_VENDOR_ID
            and not is_software_dxgi_adapter(reading)
        ]
        if amd_indices:
            specs = [
                (
                    readings[idx].device_id,
                    amd_bdf_by_reading_index.get(idx),
                    is_unified_dxgi_adapter(readings[idx]),
                )
                for idx in amd_indices
            ]
            for idx, (adl_temp_c, adl_power_w) in zip(
                amd_indices, amd_adl.read_for_dxgi_devices(specs), strict=True
            ):
                current = readings[idx]
                merged_power = (
                    current.power_watts
                    if current.power_watts is not None
                    else adl_power_w
                )
                readings[idx] = replace(
                    current,
                    temperature_celsius=adl_temp_c
                    if adl_temp_c is not None
                    else current.temperature_celsius,
                    power_watts=merged_power,
                )

    return tuple(readings), intel_unified_pkg_watts


def query_dxgi_adapters() -> "tuple[DxgiAdapterReading, ...]":
    """Enumerate all DXGI adapters passively via ``CreateDXGIFactory1``."""
    dedicated_usage_by_luid = _query_pdh_dedicated_usage_by_luid()
    adapters, _ = _enumerate_dxgi_adapters_with_metrics(
        dedicated_usage_by_luid=dedicated_usage_by_luid,
    )
    return adapters


@final
class WindowsPdhAndDxgiSampler:
    """Persistent Win32 PDH + DXGI + Intel Sysman + AMD ADL telemetry sampler."""

    def __init__(self) -> None:
        self._pdh: Any = None  # pyright: ignore[reportExplicitAny]
        self._query: wt.HANDLE | None = None
        self._vram_counter: wt.HANDLE | None = None
        self._engine_counter: wt.HANDLE | None = None
        self._energy_counter: wt.HANDLE | None = None
        self._intel_sysman: _IntelSysmanReader | None = None
        self._amd_adl: _AmdAdlReader | None = None
        self._open_pdh()

    def _open_pdh(self) -> None:
        try:
            pdh = ctypes.WinDLL("pdh")
            _bind_pdh(pdh)
        except OSError as error:
            logger.debug(f"pdh.dll unavailable ({error}); skipping Windows PDH counters")
            return

        query = wt.HANDLE()
        if (
            pdh.PdhOpenQueryW(None, ctypes.c_void_p(0), ctypes.byref(query)) != 0
            or not query.value
        ):
            return

        self._pdh = pdh
        self._query = query

        vram = wt.HANDLE()
        if (
            pdh.PdhAddEnglishCounterW(
                query,
                r"\GPU Adapter Memory(*)\Dedicated Usage",
                ctypes.c_void_p(0),
                ctypes.byref(vram),
            )
            == 0
            and vram.value
        ):
            self._vram_counter = vram

        engine = wt.HANDLE()
        if (
            pdh.PdhAddEnglishCounterW(
                query,
                r"\GPU Engine(*)\Utilization Percentage",
                ctypes.c_void_p(0),
                ctypes.byref(engine),
            )
            == 0
            and engine.value
        ):
            self._engine_counter = engine

        energy = wt.HANDLE()
        if (
            pdh.PdhAddEnglishCounterW(
                query,
                r"\Energy Meter(*)\Power",
                ctypes.c_void_p(0),
                ctypes.byref(energy),
            )
            == 0
            and energy.value
        ):
            self._energy_counter = energy

    def prime(self) -> "tuple[DxgiAdapterReading, ...]":
        """Record initial PDH rate-counter and Intel Sysman energy baselines."""
        dedicated_usage: dict[tuple[int, int], int] = {}
        if self._pdh is not None and self._query is not None:
            try:
                if (
                    self._pdh.PdhCollectQueryData(self._query) == 0
                    and self._vram_counter is not None
                ):
                    dedicated_usage = _parse_dedicated_usage_by_luid(
                        _read_pdh_large_items(self._pdh, self._vram_counter)
                    )
            except Exception as error:  # noqa: BLE001
                logger.debug(f"PDH baseline prime failed: {error}")

        adapters, _ = _enumerate_dxgi_adapters_with_metrics(
            dedicated_usage_by_luid=dedicated_usage,
        )
        if any(
            adapter.vendor_id == _INTEL_PCI_VENDOR_ID
            and not (adapter.flags & _DXGI_ADAPTER_FLAG_SOFTWARE)
            for adapter in adapters
        ):
            self._intel_sysman = _IntelSysmanReader()
            self._intel_sysman.prime()
        if any(
            adapter.vendor_id == _AMD_PCI_VENDOR_ID
            and not (adapter.flags & _DXGI_ADAPTER_FLAG_SOFTWARE)
            for adapter in adapters
        ):
            self._amd_adl = _AmdAdlReader()
            self._amd_adl.ensure_initialized()
        return adapters

    def sample(self) -> "WindowsGpuTelemetrySnapshot":
        """Collect one PDH + DXGI + Intel Sysman telemetry snapshot."""
        from skulk.utils.info_gatherer.windows_gpu import (
            WindowsGpuTelemetrySnapshot,
            aggregate_pdh_energy_meter_watts,
            aggregate_pdh_gpu_engine_utilization,
        )

        dedicated_usage: dict[tuple[int, int], int] = {}
        utilization_by_luid: dict[tuple[int, int], float] | None = None
        system_power_watts: float | None = None
        igpu_power_watts: float | None = None

        if self._pdh is not None and self._query is not None:
            try:
                if self._pdh.PdhCollectQueryData(self._query) == 0:
                    if self._vram_counter is not None:
                        dedicated_usage = _parse_dedicated_usage_by_luid(
                            _read_pdh_large_items(self._pdh, self._vram_counter)
                        )
                    if self._engine_counter is not None:
                        engine_items = _read_pdh_double_items(
                            self._pdh, self._engine_counter
                        )
                        if engine_items:
                            utilization_by_luid = aggregate_pdh_gpu_engine_utilization(
                                engine_items
                            )
                    if self._energy_counter is not None:
                        energy_items = _read_pdh_double_items(
                            self._pdh, self._energy_counter
                        )
                        if energy_items:
                            system_power_watts, igpu_power_watts = (
                                aggregate_pdh_energy_meter_watts(energy_items)
                            )
            except Exception as error:  # noqa: BLE001
                logger.debug(f"PDH telemetry sample failed: {error}")

        adapters, intel_unified_pkg_watts = _enumerate_dxgi_adapters_with_metrics(
            dedicated_usage_by_luid=dedicated_usage,
            utilization_by_luid=utilization_by_luid,
            igpu_power_watts=igpu_power_watts,
            intel_sysman=self._intel_sysman,
            amd_adl=self._amd_adl,
        )
        if system_power_watts is None and intel_unified_pkg_watts is not None:
            system_power_watts = intel_unified_pkg_watts

        return WindowsGpuTelemetrySnapshot(
            adapters=adapters,
            system_power_watts=system_power_watts,
        )

    def close(self) -> None:
        """Close underlying PDH and AMD ADL handles idempotently."""
        if self._pdh is not None and self._query is not None:
            with contextlib.suppress(Exception):
                self._pdh.PdhCloseQuery(self._query)
        self._query = None
        self._vram_counter = None
        self._engine_counter = None
        self._energy_counter = None
        if self._amd_adl is not None:
            self._amd_adl.close()
            self._amd_adl = None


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
