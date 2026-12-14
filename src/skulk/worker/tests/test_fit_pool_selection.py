"""The pre-load guard checks a shard against the pool its stamped backend uses."""

from pathlib import Path

import pytest

import skulk.shared.backends as backends
import skulk.worker.main as worker_main
from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.common import NodeId
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import AcceleratorMetrics, MemoryUsage
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.utils.info_gatherer import (
    linux_accelerator,
    linux_gpu,
    nvidia_gpu,
    windows_gpu,
)
from skulk.utils.info_gatherer.windows_gpu import DxgiAdapterReading
from skulk.worker.main import Worker


@pytest.mark.parametrize(
    ("advertised", "uses_vram"),
    [
        (frozenset({"audio_cpp-cuda"}), True),
        (frozenset({"audio_cpp-vulkan"}), True),
        (frozenset({"comfy-cuda"}), True),
        (frozenset({"audio_cpp-cpu"}), False),
    ],
)
def test_nvidia_vram_probe_uses_the_placement_offload_classes(
    monkeypatch: pytest.MonkeyPatch,
    advertised: frozenset[str],
    uses_vram: bool,
) -> None:
    """The worker accepts NVIDIA VRAM for each standalone offload lane."""

    monkeypatch.setattr(worker_main.sys, "platform", "linux")
    monkeypatch.setattr(linux_gpu, "find_amd_gpu_device", lambda: None)
    monkeypatch.delenv(nvidia_gpu.GPU_TELEMETRY_VENDOR_ENV, raising=False)
    monkeypatch.setattr(backends, "probe_node_backends", lambda: advertised)
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: object())

    def has_nvidia_gpu(_nvml: object) -> bool:
        return True

    def accelerator_metrics(_nvml: object) -> AcceleratorMetrics:
        return AcceleratorMetrics(
            vendor="nvidia",
            name="NVIDIA test GPU",
            vram_total_bytes=Memory.from_gb(16).in_bytes,
            vram_used_bytes=Memory.from_gb(4).in_bytes,
        )

    monkeypatch.setattr(nvidia_gpu, "has_nvidia_gpu", has_nvidia_gpu)
    monkeypatch.setattr(
        nvidia_gpu, "read_accelerator_metrics", accelerator_metrics,
    )

    usable = worker_main._local_usable_vram()  # pyright: ignore[reportPrivateUsage]

    assert (usable is not None) is uses_vram


def test_integrated_amd_beside_an_nvidia_card_fits_against_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Ryzen PC with a GeForce card sizes GPU loads by the card, with no setting."""
    monkeypatch.setattr(worker_main.sys, "platform", "linux")
    monkeypatch.delenv(nvidia_gpu.GPU_TELEMETRY_VENDOR_ENV, raising=False)
    monkeypatch.setattr(linux_accelerator, "_decided", {})
    monkeypatch.setattr(backends, "probe_node_backends", lambda: frozenset({"llama_server-cuda"}))
    monkeypatch.setattr(linux_gpu, "find_amd_gpu_device", lambda: Path("/fake/card3/device"))
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: object())

    def integrated(_device: Path, **_kwargs: object) -> AcceleratorMetrics:
        # What the integrated chip of the machine that showed this reported.
        return AcceleratorMetrics(
            vendor="amd",
            name="AMD GPU",
            vram_total_bytes=536_870_912,
            vram_used_bytes=16_445_440,
            gtt_total_bytes=67_061_903_360,
        )

    def has_nvidia_gpu(_nvml: object) -> bool:
        return True

    def card(_nvml: object) -> AcceleratorMetrics:
        return AcceleratorMetrics(
            vendor="nvidia",
            name="NVIDIA GeForce RTX 4090",
            vram_total_bytes=25_757_220_864,
            vram_used_bytes=0,
        )

    monkeypatch.setattr(linux_gpu, "read_accelerator_metrics", integrated)
    monkeypatch.setattr(nvidia_gpu, "has_nvidia_gpu", has_nvidia_gpu)
    monkeypatch.setattr(nvidia_gpu, "read_accelerator_metrics", card)

    usable = worker_main._local_usable_vram()  # pyright: ignore[reportPrivateUsage]

    assert usable is not None
    assert usable.in_bytes > Memory.from_gb(16).in_bytes
    assert not worker_main._local_carve_first_gpu()  # pyright: ignore[reportPrivateUsage]
    assert not worker_main._local_unified_memory_gpu()  # pyright: ignore[reportPrivateUsage]


def test_gb10_local_fit_uses_shared_cuda_and_host_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker applies the same GB10 admission bound as the master."""
    total = Memory.from_gb(128).in_bytes
    monkeypatch.setattr(worker_main.sys, "platform", "linux")
    monkeypatch.setattr(linux_gpu, "find_amd_gpu_device", lambda: None)
    monkeypatch.delenv(nvidia_gpu.GPU_TELEMETRY_VENDOR_ENV, raising=False)
    monkeypatch.setattr(backends, "probe_node_backends", lambda: frozenset({"audio_cpp-cuda"}))
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: object())
    def has_nvidia_gpu(_nvml: object) -> bool:
        return True

    def gb10_metrics(_nvml: object) -> AcceleratorMetrics:
        return AcceleratorMetrics(
            vendor="nvidia",
            name="NVIDIA GB10",
            compute_capability="12.1",
            vram_total_bytes=total,
            vram_used_bytes=Memory.from_gb(48).in_bytes,
        )

    monkeypatch.setattr(nvidia_gpu, "has_nvidia_gpu", has_nvidia_gpu)
    monkeypatch.setattr(
        nvidia_gpu,
        "read_accelerator_metrics",
        gb10_metrics,
    )

    def local_memory(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=total,
            ram_available=Memory.from_gb(80).in_bytes,
            swap_total=0,
            swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(local_memory))
    usable = worker_main._local_usable_vram()  # pyright: ignore[reportPrivateUsage]
    assert usable is not None
    assert usable.in_bytes == Memory.from_gb(64).in_bytes
    assert worker_main._local_unified_memory_gpu()  # pyright: ignore[reportPrivateUsage]


def _shard(backend: str | None) -> PipelineShardMetadata:
    card = ModelCard(
        model_id=ModelId("org/served"),
        storage_size=Memory.from_gb(16),
        n_layers=32,
        hidden_size=4096,
        supports_tensor=True,
        num_key_value_heads=8,
        tasks=[ModelTask.TextGeneration],
        gguf_file="model-Q4_K_M.gguf",
        context_length=1048576,
    )
    return PipelineShardMetadata(
        model_card=card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=32,
        n_layers=32,
        resolved_backend=backend,
    )


def test_lazy_guard_honors_a_smaller_stamped_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 512-token MLX placement passes the footprint its master admitted."""
    original = _shard("mlx")
    card = original.model_card.model_copy(
        update={"storage_size": Memory.from_gb(3.5), "gguf_file": None}
    )
    shard = original.model_copy(update={"model_card": card})

    def wireable(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=Memory.from_gb(8).in_bytes,
            ram_available=Memory.from_gb(5).in_bytes,
            swap_total=0, swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(wireable))
    worker = object.__new__(Worker)
    worker.node_id = NodeId("small-context-worker")
    assert worker._local_shard_fit_error(shard, context_token_limit=512) is None  # pyright: ignore[reportPrivateUsage]
    assert worker._local_shard_fit_error(shard, context_token_limit=8192) is not None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("backend", "refused"),
    [
        # A CPU-resolved shard lives in system RAM beside the small GPU.
        ("llama_server-cpu", False),
        # A GPU-offload shard is checked against the discrete card.
        ("llama_server-cuda", True),
        # An unresolved shard on a GPU host keeps the VRAM pool placement used.
        (None, True),
    ],
)
def test_guard_pool_follows_the_stamped_backend(
    monkeypatch: pytest.MonkeyPatch, backend: str | None, refused: bool
) -> None:
    # 8 GB of VRAM beside 128 GB of RAM; the stamped window fits RAM only.
    monkeypatch.setattr(worker_main, "_local_usable_vram", lambda: Memory.from_gb(8))
    def wireable(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=Memory.from_gb(128).in_bytes,
            ram_available=Memory.from_gb(100).in_bytes,
            swap_total=0,
            swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(wireable))
    worker = object.__new__(Worker)
    worker.node_id = NodeId("worker-under-test")

    error = worker._local_shard_fit_error(_shard(backend), context_token_limit=65536)  # pyright: ignore[reportPrivateUsage]

    assert (error is not None) is refused


@pytest.mark.parametrize(("gb10", "refused"), [(True, False), (False, True)])
def test_gb10_fixed_window_guard_uses_the_placement_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    gb10: bool,
    refused: bool,
) -> None:
    """A GB10 checks a fixed window against total less 16 GB, as placement does.

    The 110 GB load fits 128 GB less 16 GB (with the fit tolerance) but not the
    Apple 75% working set, which other unified-memory nodes keep.
    """
    monkeypatch.setattr(worker_main, "_local_usable_vram", lambda: Memory.from_gb(200))
    monkeypatch.setattr(worker_main, "_local_unified_memory_gpu", lambda: True)
    monkeypatch.setattr(worker_main, "_local_carve_first_gpu", lambda: False)
    monkeypatch.setattr(worker_main, "_local_gb10_shared_pool", lambda: gb10)

    def footprint(*_args: object, **_kwargs: object) -> Memory:
        return Memory.from_gb(110)

    monkeypatch.setattr(worker_main, "estimate_shard_footprint", footprint)

    def wireable(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=Memory.from_gb(128).in_bytes,
            ram_available=Memory.from_gb(120).in_bytes,
            swap_total=0,
            swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(wireable))
    worker = object.__new__(Worker)
    worker.node_id = NodeId("worker-under-test")

    error = worker._local_shard_fit_error(  # pyright: ignore[reportPrivateUsage]
        _shard("llama_server-cuda"), context_token_limit=8192
    )

    assert (error is not None) is refused


@pytest.mark.parametrize(
    ("unified", "host_available_gb", "refused"),
    [
        # A discrete card: the combined pool alone decides.
        (False, 20, False),
        # A unified-memory APU with host RAM that still holds the window.
        (True, 100, False),
        # The same APU after host RAM fell: the carve-out keeps the combined
        # pool high, but the fixed window no longer fits host memory.
        (True, 20, True),
    ],
)
def test_guard_checks_a_fixed_window_against_host_ram_on_unified_memory(
    monkeypatch: pytest.MonkeyPatch,
    unified: bool,
    host_available_gb: int,
    refused: bool,
) -> None:
    monkeypatch.setattr(worker_main, "_local_usable_vram", lambda: Memory.from_gb(100))
    monkeypatch.setattr(worker_main, "_local_unified_memory_gpu", lambda: unified)

    def wireable(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=Memory.from_gb(128).in_bytes,
            ram_available=Memory.from_gb(host_available_gb).in_bytes,
            swap_total=0,
            swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(wireable))
    worker = object.__new__(Worker)
    worker.node_id = NodeId("worker-under-test")

    error = worker._local_shard_fit_error(  # pyright: ignore[reportPrivateUsage]
        _shard("llama_server-rocm"), context_token_limit=131072
    )

    assert (error is not None) is refused


@pytest.mark.parametrize(
    ("backend", "carve_first", "refused"),
    [
        # A Vulkan window on an AMD APU fills the carve the pool nets out.
        ("llama_server-vulkan", True, False),
        # Without carve-first proof (GB10, or no carve reading) host RAM decides.
        ("llama_server-vulkan", False, True),
        # A HIP engine on the same APU allocates from GTT, which is host RAM.
        ("llama_server-rocm", True, True),
    ],
)
def test_guard_lets_a_vulkan_window_fill_the_carve_on_an_amd_apu(
    monkeypatch: pytest.MonkeyPatch, backend: str, carve_first: bool, refused: bool
) -> None:
    """Regression: a steward refused beside a video engine holding host RAM
    while the carve sat empty (host RAM 20 of 128 GB free, pool 100 GB)."""
    monkeypatch.setattr(worker_main, "_local_usable_vram", lambda: Memory.from_gb(100))
    monkeypatch.setattr(worker_main, "_local_unified_memory_gpu", lambda: True)
    monkeypatch.setattr(worker_main, "_local_carve_first_gpu", lambda: carve_first)

    def wireable(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=Memory.from_gb(128).in_bytes,
            ram_available=Memory.from_gb(20).in_bytes,
            swap_total=0,
            swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(wireable))
    worker = object.__new__(Worker)
    worker.node_id = NodeId("worker-under-test")

    error = worker._local_shard_fit_error(  # pyright: ignore[reportPrivateUsage]
        _shard(backend), context_token_limit=131072
    )

    assert (error is not None) is refused


@pytest.mark.parametrize(
    ("vram_used", "gtt_gb", "expected"),
    [
        (Memory.from_gb(22).in_bytes, 124, True),
        # No carve reading: the pool would read the carve as empty.
        (None, 124, False),
        # GTT not spanning host RAM: a discrete card, not an APU.
        (Memory.from_gb(4).in_bytes, 16, False),
    ],
)
def test_local_carve_first_gpu_needs_an_amd_apu_with_a_carve_reading(
    monkeypatch: pytest.MonkeyPatch, vram_used: int | None, gtt_gb: int, expected: bool
) -> None:
    monkeypatch.setattr(worker_main.sys, "platform", "linux")
    monkeypatch.delenv(nvidia_gpu.GPU_TELEMETRY_VENDOR_ENV, raising=False)
    monkeypatch.setattr(linux_accelerator, "_decided", {})
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: None)
    monkeypatch.setattr(linux_gpu, "find_amd_gpu_device", lambda: object())

    def amd_metrics(_device: object) -> AcceleratorMetrics:
        return AcceleratorMetrics(
            vendor="amd",
            vram_total_bytes=Memory.from_gb(64).in_bytes,
            vram_used_bytes=vram_used,
            gtt_total_bytes=Memory.from_gb(gtt_gb).in_bytes,
        )

    monkeypatch.setattr(linux_gpu, "read_accelerator_metrics", amd_metrics)

    def local_memory(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=Memory.from_gb(61).in_bytes,
            ram_available=Memory.from_gb(20).in_bytes,
            swap_total=0,
            swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(local_memory))

    assert worker_main._local_carve_first_gpu() is expected  # pyright: ignore[reportPrivateUsage]


def test_recommended_carve_apu_local_fit_matches_the_master(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """kite5's exact facts: the local guard uses the same kernel verdict as
    placement, so it cannot refuse a shard the master admitted."""

    ram_total = 65_430_781_952
    ram_available = 62_244_913_152
    ttm = 64_424_509_440
    monkeypatch.setattr(worker_main.sys, "platform", "linux")
    monkeypatch.delenv(nvidia_gpu.GPU_TELEMETRY_VENDOR_ENV, raising=False)
    monkeypatch.setattr(linux_accelerator, "_decided", {})
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: None)
    monkeypatch.setattr(linux_gpu, "find_amd_gpu_device", lambda: Path("/fake/card1/device"))

    def kite5_metrics(_device: Path, **_kwargs: object) -> AcceleratorMetrics:
        return AcceleratorMetrics(
            vendor="amd",
            vram_total_bytes=536_870_912,
            vram_used_bytes=236_175_360,
            gtt_total_bytes=ttm,
            unified_memory=True,
            addressable_memory_bytes=ttm,
        )

    monkeypatch.setattr(linux_gpu, "read_accelerator_metrics", kite5_metrics)

    def local_memory(_cls: type[MemoryUsage]) -> MemoryUsage:
        return MemoryUsage.from_bytes(
            ram_total=ram_total,
            ram_available=ram_available,
            swap_total=0,
            swap_available=0,
        )

    monkeypatch.setattr(MemoryUsage, "from_local_gpu_wireable", classmethod(local_memory))
    usable = worker_main._local_usable_vram()  # pyright: ignore[reportPrivateUsage]
    carve_usable = min(536_870_912 - 236_175_360, int(536_870_912 * 0.90))
    host_share = min(ram_available - Memory.from_gb(16).in_bytes, ttm)
    assert usable is not None
    assert usable.in_bytes == carve_usable + host_share
    assert worker_main._local_unified_memory_gpu()  # pyright: ignore[reportPrivateUsage]
    assert worker_main._local_carve_first_gpu()  # pyright: ignore[reportPrivateUsage]


def test_windows_local_usable_vram_matches_discrete_vs_uma_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows discrete GPUs size pre-load fit against VRAM, while UMA iGPUs use host RAM."""
    monkeypatch.setattr(worker_main.sys, "platform", "win32")
    monkeypatch.setattr(nvidia_gpu, "prefer_nvidia_telemetry", lambda: False)
    monkeypatch.setattr(windows_gpu, "preferred_gpu_telemetry_vendor", lambda: None)

    discrete_amd = DxgiAdapterReading(
        description="AMD Radeon RX 7900 XTX",
        vendor_id=0x1002,
        device_id=0x744C,
        flags=0,
        dedicated_video_memory_bytes=Memory.from_gb(24).in_bytes,
        shared_system_memory_bytes=Memory.from_gb(16).in_bytes,
        local_budget_bytes=Memory.from_gb(23).in_bytes,
        local_usage_bytes=0,
        non_local_budget_bytes=Memory.from_gb(15).in_bytes,
        dedicated_usage_bytes=Memory.from_gb(4).in_bytes,
    )
    uma_intel = DxgiAdapterReading(
        description="Intel(R) Graphics",
        vendor_id=0x8086,
        device_id=0x46D4,
        flags=0,
        dedicated_video_memory_bytes=128 * 1024 * 1024,
        shared_system_memory_bytes=Memory.from_gb(8).in_bytes,
        local_budget_bytes=Memory.from_gb(8).in_bytes,
        local_usage_bytes=Memory.from_gb(1).in_bytes,
        non_local_budget_bytes=0,
    )

    monkeypatch.setattr(
        backends, "probe_node_backends", lambda: frozenset({"llama_server", "llama_server-vulkan"})
    )
    monkeypatch.setattr(windows_gpu, "read_dxgi_adapters", lambda: [discrete_amd])
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: None)
    usable = worker_main._local_usable_vram()  # pyright: ignore[reportPrivateUsage]
    assert usable is not None
    assert usable.in_bytes == Memory.from_gb(20).in_bytes

    # CPU-only lane on a discrete-GPU Windows node stays on system RAM.
    monkeypatch.setattr(
        backends, "probe_node_backends", lambda: frozenset({"llama_server", "llama_server-cpu"})
    )
    assert worker_main._local_usable_vram() is None  # pyright: ignore[reportPrivateUsage]

    # UMA Intel iGPU returns None so the worker checks live system RAM.
    monkeypatch.setattr(
        backends, "probe_node_backends", lambda: frozenset({"llama_server", "llama_server-vulkan"})
    )
    monkeypatch.setattr(windows_gpu, "read_dxgi_adapters", lambda: [uma_intel])
    assert worker_main._local_usable_vram() is None  # pyright: ignore[reportPrivateUsage]

    # Discrete NVIDIA GPU prefers NVML readings on Windows.
    discrete_nvidia = DxgiAdapterReading(
        description="NVIDIA GeForce RTX 4090",
        vendor_id=0x10DE,
        device_id=0x2684,
        flags=0,
        dedicated_video_memory_bytes=Memory.from_gb(24).in_bytes,
        shared_system_memory_bytes=Memory.from_gb(16).in_bytes,
        local_budget_bytes=Memory.from_gb(23).in_bytes,
        local_usage_bytes=Memory.from_gb(2).in_bytes,
        non_local_budget_bytes=Memory.from_gb(15).in_bytes,
    )
    monkeypatch.setattr(
        backends, "probe_node_backends", lambda: frozenset({"llama_server", "llama_server-cuda"})
    )
    monkeypatch.setattr(windows_gpu, "read_dxgi_adapters", lambda: [discrete_nvidia])
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: object())

    def has_nvml_gpu(_nvml: object) -> bool:
        return True

    def nvml_metrics(_nvml: object) -> AcceleratorMetrics:
        return AcceleratorMetrics(
            vendor="nvidia",
            name="NVIDIA GeForce RTX 4090",
            vram_total_bytes=Memory.from_gb(24).in_bytes,
            vram_used_bytes=Memory.from_gb(6).in_bytes,
        )

    monkeypatch.setattr(nvidia_gpu, "has_nvidia_gpu", has_nvml_gpu)
    monkeypatch.setattr(nvidia_gpu, "read_accelerator_metrics", nvml_metrics)
    nvidia_usable = worker_main._local_usable_vram()  # pyright: ignore[reportPrivateUsage]
    assert nvidia_usable is not None
    assert nvidia_usable.in_bytes == Memory.from_gb(18).in_bytes
