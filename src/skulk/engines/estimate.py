"""Ask an installed engine package what one exact load needs, across memory pools.

An engine knows its own memory need better than a figure declared once for
every model. The worker asks for it just before it dispatches a load, when the
model's files are on the node, and its local memory check then uses the larger
of the engine's figure and the one the launch was admitted on.

The engine reports need only. It never reports what is free: availability is
the master's and the worker's to decide, or two engines on one node would
overbook it.

Protocol 1 reports one pool (``host`` or ``gpu``). Protocol 2 may report
multiple pools (both host RAM and one or more GPU pools) and flag unified
shared-memory aliases (``shared_with_host=True``). ``normalize_engine_estimate``
reduces both v1 and v2 responses into a single multi-pool accounting object:
unified/shared-memory aliases (including Apple Metal) are counted once against
the unified host pool instead of twice, and unknown (``None``) pool figures
fall back to explicit conservative overhead rather than zero.
"""

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, final

from loguru import logger

from skulk.engines.adapter import AdapterFailedError, AdapterRefusedError
from skulk.engines.descriptor import (
    EngineOptionsError,
    EnginePackageDescriptor,
    resolve_engine_options,
    validate_resolved_engine_options,
    verify_stamped_engine_options,
)
from skulk.engines.launch import (
    ENGINE_STATE_DIR,
    adapter_session,
    engine_state_directory,
    plan_adapter_launch,
)
from skulk.engines.protocol import (
    EstimateResponse,
    LoadSettings,
    ModelIdentity,
    ResourcePoolEstimate,
)
from skulk.provisioning.engine_install import InstalledEngine
from skulk.provisioning.engine_packages import EngineLane, EnginePackageRefusedError

if TYPE_CHECKING:
    from skulk.shared.models.package_residency import FileProfile

ESTIMATE_DEADLINE_SECONDS: Final = 10.0
"""Time allowed to start the adapter and receive its estimate, together. The
worker waits for the answer before it dispatches the load, so the bound is
short; an adapter that misses it is treated as not knowing."""

_MINIMUM_CALL_SECONDS: Final = 1.0

MemoryPool = Literal["gpu", "host"]


def primary_pool_for_lane(
    lane: EngineLane, *, unified_memory: bool = False
) -> MemoryPool:
    """Return the primary admission pool for ``lane`` on discrete or unified hardware."""
    if unified_memory or lane in ("metal", "cpu"):
        return "host"
    return "gpu"


def bind_descriptor_load_settings(
    settings: LoadSettings,
    descriptor: EnginePackageDescriptor | None,
) -> LoadSettings:
    """Bind and validate Schema 2 options onto ``settings`` for estimate and load.

    Schema 1 packages (``descriptor is None``) carry no options; non-empty
    stamped options on a Schema 1 package raise ``EngineOptionsError``. Schema 2
    packages validate stamped options (and their canonical digest) against
    ``descriptor.options_schema``, or resolve ``descriptor`` defaults when no
    options were stamped on the placement shard.
    """
    stamped_digest = verify_stamped_engine_options(
        settings.options, settings.options_digest
    )
    if descriptor is None:
        if stamped_digest is not None:
            raise EngineOptionsError(
                "manifest schema 1 packages do not accept engine options"
            )
        return settings
    if stamped_digest is not None:
        resolved = validate_resolved_engine_options(descriptor, settings.options)
    else:
        resolved = resolve_engine_options(descriptor)
    return settings.model_copy(
        update={
            "options": resolved.options,
            "options_digest": resolved.options_digest,
        }
    )


@final
@dataclass(frozen=True)
class EngineNeed:
    """The memory an engine says one exact load needs in one pool.

    Attributes:
        pool: Where the bytes are taken from: ``gpu`` for the device memory of
            a GPU lane, ``host`` for system RAM.
        bytes: The larger of the load-time and steady-state figures the engine
            knew.
    """

    pool: MemoryPool
    bytes: int


@final
@dataclass(frozen=True)
class NormalizedPoolEstimate:
    """Normalized memory estimate for one host or GPU pool."""

    pool: MemoryPool
    device_index: int | None
    load_bytes: int | None
    steady_bytes: int | None
    effective_bytes: int
    used_fallback: bool
    shared_with_host: bool


@final
@dataclass(frozen=True)
class NormalizedEngineEstimate:
    """Multi-pool resource estimate normalized from a Protocol 1 or Protocol 2 answer.

    Attributes:
        pools: Per-pool normalized entries.
        host_bytes: System RAM bytes required (includes unified memory once when
            any GPU pool is aliased with host memory).
        gpu_bytes: Dedicated discrete GPU VRAM bytes required across non-aliased
            GPU pools (zero when GPU pools alias unified host memory).
        gpu_bytes_by_device: Dedicated discrete GPU VRAM bytes keyed by
            ``device_index`` (``None`` for unindexed single-GPU entries).
        unified_memory_aliased: True when GPU memory aliases host RAM and was
            counted once in ``host_bytes``.
        total_bytes: Distinct physical memory required (``host_bytes + gpu_bytes``).
    """

    pools: tuple[NormalizedPoolEstimate, ...]
    host_bytes: int
    gpu_bytes: int
    gpu_bytes_by_device: dict[int | None, int]
    unified_memory_aliased: bool
    total_bytes: int

    def fits_file_profile(self, profile: "FileProfile") -> bool:
        """Require exactly one explicit host pool within both signed limits."""
        if len(self.pools) != 1:
            return False
        pool = self.pools[0]
        return not pool.used_fallback and profile.covers(
            pool.pool, pool.load_bytes, pool.steady_bytes
        )

    def any_stated(self) -> bool:
        """True when the adapter explicitly stated at least one pool byte figure."""
        return any(
            _known_peak(entry.load_bytes, entry.steady_bytes) is not None
            for entry in self.pools
        )

    def stated_bytes_for_pool(self, pool: MemoryPool) -> int | None:
        """Adapter-stated peak bytes for ``pool``, or ``None`` when none was stated.

        Used when publishing ``EnginePackageNeedStated`` for a shard's admitted
        primary pool so fallback figures for unknown (``None``) entries stay
        local to the worker fit guard instead of entering replicated cluster
        state. Unified/shared-memory aliases resolve to the deduplicated figure
        once.
        """
        if self.unified_memory_aliased:
            known = [
                peak
                for entry in self.pools
                if (peak := _known_peak(entry.load_bytes, entry.steady_bytes))
                is not None
            ]
            return max(known) if known else None
        if pool == "gpu":
            known = [
                peak
                for entry in self.pools
                if entry.pool == "gpu"
                and not entry.shared_with_host
                and (peak := _known_peak(entry.load_bytes, entry.steady_bytes))
                is not None
            ]
            return sum(known) if known else None
        known = [
            peak
            for entry in self.pools
            if entry.pool == "host"
            and (peak := _known_peak(entry.load_bytes, entry.steady_bytes)) is not None
        ]
        return max(known) if known else None


def _known_peak(load_bytes: int | None, steady_bytes: int | None) -> int | None:
    known = [count for count in (load_bytes, steady_bytes) if count is not None]
    return max(known) if known else None


def normalize_engine_estimate(
    response: EstimateResponse | None,
    *,
    lane: EngineLane,
    weight_bytes: int = 0,
    conservative_overhead_bytes: int = 0,
    unified_memory: bool = False,
) -> NormalizedEngineEstimate:
    """Normalize a v1, v2, or missing ``EstimateResponse`` across host and GPU pools.

    * Unified/shared-memory GPU pools (``shared_with_host=True``, ``unified_memory=True``,
      or ``lane == 'metal'``) alias host RAM and are counted once via ``max``
      into ``host_bytes`` rather than summed twice.
    * Unknown figures (``None``) never count as zero: the primary pool falls
      back to ``weight_bytes + conservative_overhead_bytes`` and any declared
      secondary pool with ``None`` falls back to ``conservative_overhead_bytes``.
    """
    is_unified_lane = unified_memory or lane == "metal"
    primary_pool = primary_pool_for_lane(lane, unified_memory=is_unified_lane)
    primary_fallback = max(0, weight_bytes) + max(0, conservative_overhead_bytes)
    secondary_fallback = max(0, conservative_overhead_bytes)

    raw_pools: tuple[ResourcePoolEstimate, ...]
    if response is None or (
        response.pool is not None
        and response.load_bytes is None
        and response.steady_bytes is None
    ):
        raw_pools = (
            ResourcePoolEstimate(
                pool=primary_pool,
                load_bytes=None,
                steady_bytes=None,
                shared_with_host=False,
            ),
        )
    elif response.pool is not None:
        raw_pools = (
            ResourcePoolEstimate(
                pool=response.pool,
                load_bytes=response.load_bytes,
                steady_bytes=response.steady_bytes,
                shared_with_host=(response.pool == "gpu" and is_unified_lane),
            ),
        )
    else:
        raw_pools = response.pools

    normalized: list[NormalizedPoolEstimate] = []
    for entry in raw_pools:
        shared = entry.pool == "gpu" and (entry.shared_with_host or is_unified_lane)
        is_primary = entry.pool == primary_pool or (primary_pool == "host" and shared)
        fallback = primary_fallback if is_primary else secondary_fallback
        if entry.load_bytes is not None and entry.steady_bytes is not None:
            effective = max(entry.load_bytes, entry.steady_bytes)
            used_fallback = False
        elif entry.load_bytes is None and entry.steady_bytes is None:
            effective = fallback
            used_fallback = True
        else:
            known_one = (
                entry.load_bytes if entry.load_bytes is not None else entry.steady_bytes
            )
            assert known_one is not None
            effective = max(known_one, fallback)
            used_fallback = fallback > known_one
        normalized.append(
            NormalizedPoolEstimate(
                pool=entry.pool,
                device_index=entry.device_index,
                load_bytes=entry.load_bytes,
                steady_bytes=entry.steady_bytes,
                effective_bytes=effective,
                used_fallback=used_fallback,
                shared_with_host=shared,
            )
        )

    host_candidates = [
        item.effective_bytes
        for item in normalized
        if item.pool == "host" or item.shared_with_host
    ]
    host_bytes = max(host_candidates, default=0)
    discrete_gpu = [
        item for item in normalized if item.pool == "gpu" and not item.shared_with_host
    ]
    gpu_bytes = sum(item.effective_bytes for item in discrete_gpu)
    gpu_by_device = {item.device_index: item.effective_bytes for item in discrete_gpu}
    aliased = any(item.shared_with_host for item in normalized)
    return NormalizedEngineEstimate(
        pools=tuple(normalized),
        host_bytes=host_bytes,
        gpu_bytes=gpu_bytes,
        gpu_bytes_by_device=gpu_by_device,
        unified_memory_aliased=aliased,
        total_bytes=host_bytes + gpu_bytes,
    )


def stated_need(
    response: EstimateResponse,
    *,
    preferred_pool: MemoryPool | None = None,
    unified_memory: bool = False,
) -> EngineNeed | None:
    """Reduce an adapter's estimate to one pool figure, or ``None`` when it knew none.

    A load must hold both its load-time peak and its steady state, so the
    larger known figure is the need. An absent figure means unknown, never
    zero. Supports both Protocol 1 single-pool and Protocol 2 multi-pool
    responses, collapsing ``shared_with_host`` aliases into ``host`` once.
    """
    if response.pool is not None:
        peak = _known_peak(response.load_bytes, response.steady_bytes)
        if peak is None:
            return None
        if unified_memory and response.pool == "gpu":
            return EngineNeed(pool="host", bytes=peak)
        return EngineNeed(pool=response.pool, bytes=peak)

    host_known: list[int] = []
    gpu_known: list[int] = []
    for entry in response.pools:
        peak = _known_peak(entry.load_bytes, entry.steady_bytes)
        if peak is None:
            continue
        if entry.pool == "host" or entry.shared_with_host or unified_memory:
            host_known.append(peak)
        else:
            gpu_known.append(peak)

    if preferred_pool == "gpu":
        if gpu_known:
            return EngineNeed(pool="gpu", bytes=sum(gpu_known))
        if host_known:
            return EngineNeed(pool="host", bytes=max(host_known))
        return None
    if preferred_pool == "host":
        if host_known:
            return EngineNeed(pool="host", bytes=max(host_known))
        if gpu_known:
            return EngineNeed(pool="gpu", bytes=sum(gpu_known))
        return None
    if gpu_known:
        return EngineNeed(pool="gpu", bytes=sum(gpu_known))
    if host_known:
        return EngineNeed(pool="host", bytes=max(host_known))
    return None


def _query_adapter_estimate(
    installed: InstalledEngine,
    *,
    instance_id: str,
    model: ModelIdentity,
    settings: LoadSettings,
    state_root: Path = ENGINE_STATE_DIR,
    deadline_seconds: float = ESTIMATE_DEADLINE_SECONDS,
) -> EstimateResponse | None:
    """Start the package's adapter in an isolated directory, send ``estimate``, and stop it."""
    from skulk.engines.compatibility_profiles import has_profile_requirement

    if installed.descriptor is not None and has_profile_requirement(
        installed.descriptor
    ):
        # This isolated preflight has no authorized selection. Keep the
        # conservative reservation rather than launching an unbound adapter.
        return None
    state_directory = (
        engine_state_directory(installed.digest, root=state_root)
        / "estimates"
        / instance_id
    )
    started = time.monotonic()
    engine = installed.claims.engine_id
    response: EstimateResponse | None = None
    stopped = True
    try:
        effective_settings = bind_descriptor_load_settings(
            settings, installed.descriptor
        )
        launch = plan_adapter_launch(installed, state_directory=state_directory)
        with adapter_session(
            launch, start_deadline_seconds=deadline_seconds
        ) as session:
            remaining = deadline_seconds - (time.monotonic() - started)
            response = session.estimate(
                instance_id=instance_id,
                model=model,
                settings=effective_settings,
                deadline_seconds=max(remaining, _MINIMUM_CALL_SECONDS),
            )
    except AdapterRefusedError as refused:
        # The engine's own words may name local paths; they stay in this log.
        logger.warning(
            f"Engine package {engine} gave no memory estimate for {model.model_id} "
            f"({refused.code}: {refused.reason}); using the admitted figure"
        )
    except (
        AdapterFailedError,
        EngineOptionsError,
        EnginePackageRefusedError,
        OSError,
    ) as error:
        logger.warning(
            f"Engine package {engine} could not be asked for a memory estimate "
            f"for {model.model_id} ({type(error).__name__}: {error}); using the "
            "admitted figure"
        )
    except subprocess.TimeoutExpired:
        # An unconfirmed process-group drain keeps its leader unreaped. An
        # answer already received still counts; the state stays for whoever
        # looks into the process that would not stop.
        stopped = False
        logger.error(
            f"Engine package {engine}'s adapter did not stop cleanly after a "
            f"memory estimate; its state is kept at {state_directory}"
        )
    finally:
        if stopped:
            shutil.rmtree(state_directory, ignore_errors=True)
    return response


def ask_engine_need(
    installed: InstalledEngine,
    *,
    instance_id: str,
    model: ModelIdentity,
    settings: LoadSettings,
    unified_memory: bool = False,
    state_root: Path = ENGINE_STATE_DIR,
    deadline_seconds: float = ESTIMATE_DEADLINE_SECONDS,
) -> EngineNeed | None:
    """Start the package's adapter, ask what this load needs, and return one primary-pool figure.

    Single-pool convenience wrapper around the adapter ``estimate`` exchange.
    Callers enforcing fit across multiple physical memory pools (such as discrete
    GPU VRAM alongside host system RAM) should call ``ask_engine_estimate`` so
    every reported pool is checked.
    """
    response = _query_adapter_estimate(
        installed,
        instance_id=instance_id,
        model=model,
        settings=settings,
        state_root=state_root,
        deadline_seconds=deadline_seconds,
    )
    if response is None:
        return None
    is_unified = unified_memory or installed.claims.lane == "metal"
    preferred = (
        primary_pool_for_lane(installed.claims.lane, unified_memory=is_unified)
        if response.pools
        else None
    )
    return stated_need(
        response,
        preferred_pool=preferred,
        unified_memory=is_unified and bool(response.pools),
    )


_DEFAULT_ASK_ENGINE_NEED: Final = ask_engine_need


def ask_engine_estimate(
    installed: InstalledEngine,
    *,
    instance_id: str,
    model: ModelIdentity,
    settings: LoadSettings,
    weight_bytes: int = 0,
    unified_memory: bool = False,
    state_root: Path = ENGINE_STATE_DIR,
    deadline_seconds: float = ESTIMATE_DEADLINE_SECONDS,
) -> NormalizedEngineEstimate:
    """Ask the adapter for a memory estimate and normalize across host and GPU pools."""
    response = _query_adapter_estimate(
        installed,
        instance_id=instance_id,
        model=model,
        settings=settings,
        state_root=state_root,
        deadline_seconds=deadline_seconds,
    )
    return normalize_engine_estimate(
        response,
        lane=installed.claims.lane,
        weight_bytes=weight_bytes,
        conservative_overhead_bytes=installed.claims.conservative_overhead_bytes,
        unified_memory=unified_memory,
    )
