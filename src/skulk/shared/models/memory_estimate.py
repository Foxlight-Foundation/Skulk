"""Shared memory-footprint estimation for placement and the worker OOM guard.

Single source of truth so the master's placement fit-check
(``master/placement_utils.py``) and the worker's local pre-spawn guard
(``worker/main.py``) agree on what a shard will cost to load and serve.
Disagreement would let placement admit a shard the worker then refuses, or let
the worker abort on a load placement believed safe — both produce the
GLM-4.7-Flash failure class (oversized load -> uncaught Metal OOM -> SIGABRT ->
wired GPU memory leaked until reboot, 2026-06-08).

The estimate is intentionally a planning approximation, not a measurement:
weights are known exactly, but KV cache is reserved for an assumed
``KV_CONTEXT_BUDGET_TOKENS`` (models advertise a max context far larger than
typical serving use) and runtime overhead is a multiplicative factor measured
on real loads.
"""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Final

from skulk.shared.backends import package_engine_of
from skulk.shared.models.engine_memory_settings import (
    EngineMemorySettings,
    vllm_kv_scale,
)
from skulk.shared.models.llama_server_settings import (
    LLAMA_SERVER_DEFAULT_DRAFT_DEPTH,
    LlamaServerSettings,
    llama_server_kv_scale,
)
from skulk.shared.models.model_cards import (
    ModelCard,
    MusicModelFamily,
    card_serves_speech,
)
from skulk.shared.models.separation_runtime import estimate_demucs_peak
from skulk.shared.models.video_memory import staged_video_weights
from skulk.shared.types.common import NodeId
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import AcceleratorMetrics, MemoryUsage
from skulk.shared.types.worker.runners import ShardAssignments
from skulk.shared.types.worker.shards import (
    CfgShardMetadata,
    PipelineShardMetadata,
    RpcDonorShardMetadata,
    ShardMetadata,
    TensorShardMetadata,
)

MEMORY_OVERHEAD_FACTOR: float = 1.30
"""Multiplier on a shard's *weight* bytes covering runtime overhead that scales
with weight size but is not the KV cache (estimated separately): activation
workspace, the MLX buffer cache, and the Python/MLX runtime. Measured on
Qwen3.5-9B-MLX-4bit at ~6.4 GB resident for 5.2 GB of weights (1.23x) during
warmup with negligible KV; 1.30 adds margin. Raised from a historical 1.05
after the 16 GB GLM-4.7-Flash incident (2026-06-08)."""

MEMORY_OVERHEAD_FLOOR: Memory = Memory.from_mb(256)
"""Flat per-shard overhead (Python interpreter, MLX runtime, IPC buffers) that
the multiplicative factor under-counts for small shards."""

VLLM_RUNTIME_ALLOWANCE: Final = Memory.from_bytes(3 * 1024**3)
"""Minimum vLLM runtime/workspace reserve beyond weights and cache.

Cold compilation on a shared-memory CUDA device consumed about 3 GiB during
vLLM 0.32's startup profiling; a warm cache used substantially less. Admission
must cover first use, rather than relying on an already compiled model.
"""

_VLLM_MTP_REFERENCE_WORKSPACE: Final = Memory.from_bytes(8 * 1024**3)
"""Additional native-MTP graph/recurrent reserve at 64 layers, width 5120,
32 sequences and two draft tokens. A 27B hybrid model's 4.94 GiB graph capture
plus recurrent cache exceeded ordinary proportional overhead on vLLM 0.32.
This is a conservative geometry/workload estimate, independent of weight bits.
"""

GPU_WORKING_SET_FRACTION: float = 0.75
"""Fraction of a node's *total* RAM usable as the Metal GPU working set on
Apple Silicon. ``mx.device_info()["max_recommended_working_set_size"]`` measured
11.84 GB on a 16 GB M-series box (0.74); 0.75 tracks it. Both the master
placement check and the worker's local guard derive the ceiling from
``ram_total`` via ``gpu_working_set_ceiling`` (placement cannot gossip the exact
``max_recommended_working_set_size`` under ``extra=forbid``, and keeping the
worker on the same heuristic makes the two checks agree); the worker's advantage
is using *current local* ``ram_available`` rather than the gossiped value."""

GPU_VRAM_WORKING_SET_FRACTION: float = 0.90
"""Fraction of a node's *discrete GPU VRAM* usable for weights + KV on a
GPU-offload node (AMD/NVIDIA running llama.cpp/vLLM/CUDA), as opposed to
``GPU_WORKING_SET_FRACTION`` for Apple unified memory. Discrete VRAM is a
dedicated pool the engine allocates from, not shared with the OS and app
working set, so only driver/runtime/fragmentation overhead is unavailable
(hence a higher fraction than Apple's 0.75). 0.90 matches the de-facto GPU
default (e.g. vLLM ``gpu_memory_utilization``). Used only when a node reports
discrete VRAM telemetry; Apple unified-memory nodes keep the 0.75 path."""

UMA_GPU_OS_HEADROOM: Memory = Memory.from_gb(16)
"""System RAM to leave for the OS on a unified-memory GPU node (AMD APU, e.g.
Strix Halo) when counting host memory the GPU can map via GTT toward the usable
pool. On such a node the GPU addresses the BIOS VRAM carve-out *plus* system RAM
through GTT, so a model larger than the carve-out runs there; this reserve keeps
the OS + worker + download staging from being squeezed out of the shared pool.
16 GB is generous for a headless inference node; the worker's local pre-spawn
guard backstops it with current free memory."""


def is_gb10_accelerator(accelerator: AcceleratorMetrics) -> bool:
    """Identify the GB10 CUDA device whose NVML memory query is unsupported."""
    return (
        accelerator.vendor == "nvidia"
        and accelerator.name.startswith("NVIDIA GB10")
        and accelerator.compute_capability == "12.1"
    )


def gb10_unified_memory_pool(
    accelerator: AcceleratorMetrics, memory: MemoryUsage | None
) -> Memory | None:
    """Return GB10 usable shared GPU memory when both live pools are measured."""
    total = accelerator.vram_total_bytes
    used = accelerator.vram_used_bytes
    if (
        not is_gb10_accelerator(accelerator)
        or total is None
        or used is None
        or memory is None
        or not 9 * memory.ram_total.in_bytes
        <= 10 * total
        <= 11 * memory.ram_total.in_bytes
    ):
        return None
    return Memory.from_bytes(
        min(
            max(0, total - used),
            max(0, memory.ram_available.in_bytes - UMA_GPU_OS_HEADROOM.in_bytes),
            gb10_working_set_ceiling(memory.ram_total).in_bytes,
        )
    )


def gb10_working_set_ceiling(ram_total: Memory) -> Memory:
    """Return the most a GB10's committed placements may take of its shared pool.

    GB10 has one pool of memory for the CPU and the GPU and no Metal-style
    recommended working set, so the Apple ``GPU_WORKING_SET_FRACTION`` does not
    describe it. On a 128 GB GB10 that fraction held back about 30 GiB, while
    the OS, Skulk and its services measured about 8 GiB with a Comfy LTX render
    at its peak beside a resident steward. The ceiling therefore keeps the same
    ``UMA_GPU_OS_HEADROOM`` the live-memory check already keeps.

    Args:
        ram_total: The node's total host memory.

    Returns:
        The committed-capacity ceiling for the node's GPU placements.
    """
    return Memory.from_bytes(max(0, ram_total.in_bytes - UMA_GPU_OS_HEADROOM.in_bytes))


def amd_unified_memory_limit(
    accelerator: AcceleratorMetrics, memory: MemoryUsage | None
) -> int | None:
    """Return the host memory an AMD unified-memory GPU can address, else ``None``.

    The single classifier every placement, worker-fit and engine-sizing path
    uses, so they cannot disagree about a node. The collector's kernel-derived
    verdict (``AcceleratorMetrics.unified_memory``) decides, and the limit is
    the TTM page limit it reports (``amd-ttm``'s figure), capped by the GTT
    aperture amdgpu allocates from. When the collector could not tell
    (``None``: no KFD report),
    the older size heuristic applies: GTT larger than the VRAM carve AND
    covering all of system RAM. That heuristic cannot be the primary rule
    because it depends on optional tuning: AMD's recommended 512 MB carve with
    a GTT just under RAM (a 64 GB Strix Halo at ``ttm.pages_limit`` 60 GiB)
    fails it, and sizing such a node by its carve refused a 2.6 GB GGUF there.

    Args:
        accelerator: The node's accelerator telemetry.
        memory: The node's system memory, needed only by the fallback
            heuristic.

    Returns:
        Addressable host-memory bytes for a unified-memory AMD GPU, or
        ``None`` for a discrete GPU, a non-AMD device, or an unknown.
    """
    total = accelerator.vram_total_bytes
    if accelerator.vendor != "amd" or not total or total <= 0:
        return None
    if accelerator.unified_memory is False:
        return None
    if accelerator.unified_memory is True:
        # amdgpu allocates this memory from its GTT aperture, so a GTT sized
        # below the TTM limit (an explicit smaller ``amdgpu.gttsize``) is the
        # real ceiling; take the smaller of the two that are known.
        limits = [
            value
            for value in (
                accelerator.addressable_memory_bytes,
                accelerator.gtt_total_bytes,
            )
            if value is not None and value > 0
        ]
        return min(limits) if limits else None
    gtt_total = accelerator.gtt_total_bytes
    if (
        gtt_total is None
        or gtt_total <= total
        or memory is None
        or gtt_total < memory.ram_total.in_bytes
    ):
        return None
    return gtt_total


LLAMA_CPP_MEMORY_OVERHEAD_FACTOR: float = 1.10
"""``MEMORY_OVERHEAD_FACTOR`` for the llama.cpp (GGUF) engine. The 1.30 default
covers MLX's buffer cache + Python/MLX runtime, which the C++ llama.cpp runtime
does not carry; its resident footprint is ~weights + KV + a modest compute
buffer, so 1.10 is the right margin. Over-applying 1.30 to a GGUF wrongly refuses
models that fit (e.g. a 58.5 GB gpt-oss-120B looked like 76 GB)."""

KV_CONTEXT_BUDGET_TOKENS: int = 8192
"""Per-sequence context length reserved for KV cache during the fit check.
Reserving a model's advertised max (e.g. GLM-4.7-Flash: 131072) would over-
refuse by tens of GB. Planning assumption only; exposing it as an operator/UI
knob is tracked follow-up work."""

LOAD_FIT_TOLERANCE: Final = 0.10
"""Fraction by which a shard's estimated footprint may exceed live usable memory
before the worker's pre-load guard refuses (#383): the footprint is padded and
the master admits on a gossiped figure that can sit a little above the
worker's live reading. The live-RAM served window leaves the same fraction of
headroom, so a window sized to the moment's free memory cannot use the
tolerance to start with a KV allocation larger than what is actually free."""

SERVED_CONTEXT_DEFAULT_TOKENS: Final = 32768
"""Context window an engine that reserves its KV cache at load gets when the
caller names none (llama-server, in-process llama.cpp, vLLM). Those engines
commit the whole window's memory up front whether or not a request uses it,
so sizing them to the card's maximum (commonly 262144) reserves memory most
workloads never touch. Operators change it fleet-wide in Settings
(``inference.served_context_tokens``) or per placement; MLX grows its cache
per request and keeps the full memory fit."""

MIN_REQUESTED_CONTEXT_TOKENS: Final = 256
"""Smallest context window a caller or the fleet setting may request."""

MAX_REQUESTED_CONTEXT_TOKENS: Final = 1_048_576
"""Largest context window a caller or the fleet setting may request; the
placement's memory fit and the card's maximum still bound what is stamped."""

KV_HEAD_DIM_FALLBACK: int = 128
"""Attention head dimension assumed when a model card omits published geometry.
128 dominates current MLX families (Llama/Qwen/GLM)."""

KV_DTYPE_BYTES: int = 2
"""Bytes per KV-cache element. MLX keeps the KV cache in fp16 even for 4-bit
weights unless quantized-KV is explicitly enabled, which Skulk does not."""

LLAMA_CPP_FULL_SWA_CACHE: Final = False
"""Whether the in-process llama.cpp runner expands sliding-window attention.

This is part of the memory-admission contract, not a performance preference.
The generic GGUF estimate conservatively charges every layer for the full
context using the card's scalar KV geometry. That safely overestimates a
bounded sliding-window cache, but it can underestimate ``swa_full=True`` for
architectures whose sliding layers use wider K/V tensors than their global
layers. Keep the runner tied to this constant so a dependency default cannot
silently invalidate the context window Skulk admitted.
"""


_ACE_STEP_CPU_WORKSPACE: Final = Memory.from_bytes(10 * 1024**3)
"""Transient CPU workspace reserved in addition to ACE's weight estimate.

The qualified BF16 artifact contains 10.1 GB of weights, but its eight-thread
10–60-second generation soak reached 18.7 GB RSS. A text-GGUF multiplier alone
cannot cover these buffers. Ten GiB leaves headroom above the measured peak.
"""
_ACE_STEP_GPU_WORKSPACE: Final = Memory.from_bytes(10 * 1024**3)
"""Reserve above weights covering CUDA/Vulkan peaks of 17.93/15.33 GiB."""
_MINIMAX_GPU_WORKSPACE: Final = Memory.from_bytes(2 * 1024**3)
"""Reserve above weights covering CUDA/Vulkan peaks of 9.15/8.35 GiB."""
_MINIMAX_METAL_WORKSPACE: Final = Memory.from_bytes(5 * 1024**3)
"""Reserve above weights covering the qualified 11.83 GiB Metal process peak."""
_AUDIO_CPP_SPEECH_WORKSPACE: Final = Memory.from_bytes(2 * 1024**3)
"""Reserve above weights for one resident audio.cpp speech session.

Measured GPU peaks on short English requests, Q8 weights, Vulkan then CUDA:
Qwen3-TTS 0.6B (2.0 GB file) 3.9 and 3.0 GB; Parakeet TDT 0.6B (0.9 GB) 1.9
and 1.8 GB; Voxtral Mini 4B Realtime (5.1 GB) 6.3 and 5.5 GB. The largest
excess over the file is 1.9 GB. Long inputs were not measured."""


def memory_overhead_factor(
    model_card: ModelCard, *, resolved_backend: str | None = None
) -> float:
    """Engine-appropriate weight-overhead multiplier for a model.

    Returns ``LLAMA_CPP_MEMORY_OVERHEAD_FACTOR`` for a GGUF model (the card
    carries a ``gguf_file``, so it runs on the llama.cpp/C++ engine) and the
    MLX-tuned ``MEMORY_OVERHEAD_FACTOR`` otherwise. GGUF is lighter because the
    C++ runtime carries no MLX buffer cache and no Python/MLX interpreter
    overhead; its resident footprint is essentially weights + KV + a modest
    compute buffer. Applying the 1.30 MLX factor to a GGUF over-refuses models
    that fit (a 58.5 GB gpt-oss-120B looked like ~76 GB).
    """
    if (
        resolved_backend is not None
        and resolved_backend.startswith(
            ("llama_cpp", "llama_server", "audio_cpp", "stable_diffusion_cpp")
        )
    ) or (resolved_backend is None and model_card.gguf_file):
        return LLAMA_CPP_MEMORY_OVERHEAD_FACTOR
    return MEMORY_OVERHEAD_FACTOR


def cache_allocation_tokens(
    context_tokens: int,
    *,
    resolved_backend: str | None,
    memory_settings: EngineMemorySettings | None,
) -> int:
    """Reserve compressed cache allocation blocks and one growth block.

    Actual retained prefixes consume measured live memory. Do not discount them
    based on reuse; reserve the new active cache independently of existing pages.
    """
    if (
        context_tokens > 0
        and memory_settings is not None
        and memory_settings.cache_backend != "default"
        and (resolved_backend or "").startswith("mlx")
    ):
        return ((context_tokens + 255) // 256) * 256 + 256
    return max(0, context_tokens)


def estimate_kv_cache_bytes(
    model_card: ModelCard,
    n_layers: int,
    context_tokens: int,
    *,
    resolved_backend: str | None = None,
    memory_settings: EngineMemorySettings | None = None,
    llama_server_settings: LlamaServerSettings | None = None,
    cache_layer_count: int | None = None,
) -> Memory:
    """Estimate KV-cache bytes for ``n_layers`` layers at ``context_tokens``.

    A GGUF cache geometry uses its actual attention layers and widths, scaled
    by the requested layer fraction. It does not fold recurrent state into KV.
    Without that geometry the legacy approximation below remains in use.

    The cache holds a key and a value vector per token, per layer, each sized
    ``num_key_value_heads * head_dim``::

        bytes = 2 (K+V) * n_layers * context_tokens
                * num_key_value_heads * head_dim * KV_DTYPE_BYTES

    Returns zero when the card lacks ``num_key_value_heads`` or an argument is
    non-positive — the weight-overhead factor must absorb the slack then.
    Head width uses ``attention_head_dim`` or ``KV_HEAD_DIM_FALLBACK`` when absent.
    """
    if context_tokens <= 0 or n_layers <= 0:
        return Memory()
    kv_bytes = (
        per_token_kv_bytes(
            model_card,
            resolved_backend=resolved_backend,
            memory_settings=memory_settings,
            llama_server_settings=llama_server_settings,
            cache_layer_count=cache_layer_count,
        )
        * n_layers
        * cache_allocation_tokens(
            context_tokens,
            resolved_backend=resolved_backend,
            memory_settings=memory_settings,
        )
        // model_card.n_layers
    )
    return Memory.from_bytes(kv_bytes)


def estimate_speech_workspace(
    model_card: ModelCard, *, resolved_backend: str | None
) -> Memory:
    """Return working memory charged for a speech model on the audio.cpp engine.

    The audio.cpp speech server holds graph arenas and codec buffers beside
    the weights. Every other speech lane, and every model that is not a
    speech model, gets no extra reserve here. Placement, API admission and
    the worker's load guard share this one estimate.
    """
    if (
        resolved_backend is None
        or not resolved_backend.startswith("audio_cpp_speech-")
        or not card_serves_speech(model_card)
    ):
        return Memory()
    return _AUDIO_CPP_SPEECH_WORKSPACE


def estimate_music_workspace(
    model_card: ModelCard,
    *,
    resolved_backend: str | None,
) -> Memory:
    """Return transient workspace charged for the selected music engine lane.

    Qualified CPU, CUDA, Vulkan and Metal lanes reserve measured working buffers
    separately from weight bytes for the initial ACE-Step and MiniMax artifacts.
    Other lanes and unresolved advisory estimates receive no additional reserve.
    This pure estimate is
    shared by placement, API admission and the worker's local load guard.
    """
    if model_card.music is None:
        return Memory()
    family = model_card.music.family
    if family == MusicModelFamily.AceStep15 and resolved_backend == "audio_cpp-cpu":
        return _ACE_STEP_CPU_WORKSPACE
    if resolved_backend in {"audio_cpp-cuda", "audio_cpp-vulkan"}:
        # Native GPU qualification measures transient buffers as well as weights.
        # Weight-only estimates admitted smaller GPUs that cannot serve them.
        if family == MusicModelFamily.AceStep15:
            return _ACE_STEP_GPU_WORKSPACE
        if family == MusicModelFamily.MiniMaxMusic3:
            return _MINIMAX_GPU_WORKSPACE
    if (
        family == MusicModelFamily.MiniMaxMusic3
        and resolved_backend == "audio_cpp-metal"
    ):
        return _MINIMAX_METAL_WORKSPACE
    return Memory()


def estimate_vllm_mtp_workspace(
    model_card: ModelCard,
    memory_settings: EngineMemorySettings | None = None,
) -> Memory:
    """Estimate native MTP workspace from geometry, concurrency and draft depth.

    Graph and recurrent buffers do not shrink with weight quantization. Unknown
    geometry retains the reference reserve; no hardware qualification is consulted.
    This estimate supplements ordinary runtime overhead, not attention KV bytes.
    """
    runtime = model_card.runtime
    if runtime is None or runtime.vllm_spec_method != "mtp":
        return Memory()
    policy = memory_settings or EngineMemorySettings()
    width = model_card.hidden_size if model_card.hidden_size > 0 else 5120
    layers = model_card.n_layers if model_card.n_layers > 0 else 64
    depth = runtime.vllm_spec_num_tokens or 2
    scale = (
        width
        / 5120
        * (layers / 64)
        * (policy.vllm_max_concurrent_requests / 32)
        * ((depth + 1) / 3)
    )
    return _VLLM_MTP_REFERENCE_WORKSPACE * scale


def declared_package_overhead(
    memory_settings: EngineMemorySettings | None,
) -> Memory | None:
    """Runtime memory an engine package declares beyond weights, or ``None``.

    A package's signed manifest states what its engine needs on top of a
    model's weight bytes. That figure replaces core's weight multiplier, which
    was tuned for the built-in engines, and is never read as less than the
    ordinary overhead floor. ``None`` means the settings name no package, so
    the caller keeps the built-in engine formula.
    """
    if memory_settings is None or memory_settings.package_overhead_bytes is None:
        return None
    return max(
        Memory.from_bytes(memory_settings.package_overhead_bytes),
        MEMORY_OVERHEAD_FLOOR,
    )


def estimate_weight_runtime_bytes(
    model_card: ModelCard,
    shard_fraction: float,
    *,
    resolved_backend: str | None = None,
    memory_settings: EngineMemorySettings | None = None,
) -> Memory:
    """Return shard weights and engine workspace, excluding attention cache.

    The vLLM floor covers cold compilation even for small models. Both context
    sizing and the master/worker footprint use this same reservation. An
    engine package's declared overhead replaces the weight multiplier.
    """
    if shard_fraction <= 0.0:
        return Memory()
    if model_card.separation is not None:
        if shard_fraction != 1.0:
            raise ValueError(
                "native source separation requires one complete model shard"
            )
        return estimate_demucs_peak(model_card, backend=resolved_backend)
    # Native video streams stages rather than retaining the complete selected pack.
    # Every admission caller must charge the same staged resident weights.
    staged_weights = (
        staged_video_weights(model_card, resolved_backend=resolved_backend)
        if shard_fraction == 1.0
        else None
    )
    weights = (
        staged_weights
        if staged_weights is not None
        else engine_parameter_bytes(model_card, resolved_backend=resolved_backend)
    ) * shard_fraction
    package_overhead = declared_package_overhead(memory_settings)
    if package_overhead is not None:
        bounds = memory_settings.file_reservation if memory_settings else None
        if bounds and shard_fraction == 1.0 and bounds.backend == resolved_backend:
            # Context sizing reserves the resident part plus all host overhead.
            weights -= Memory.from_bytes(bounds.eligible)
        return weights + package_overhead
    footprint = (
        weights * memory_overhead_factor(model_card, resolved_backend=resolved_backend)
        + MEMORY_OVERHEAD_FLOOR
    )
    if resolved_backend is not None and resolved_backend.startswith("vllm"):
        return max(
            footprint, weights + VLLM_RUNTIME_ALLOWANCE
        ) + estimate_vllm_mtp_workspace(model_card, memory_settings)
    return footprint


def estimate_shard_footprint(
    model_card: ModelCard,
    shard_fraction: float,
    context_budget: int = KV_CONTEXT_BUDGET_TOKENS,
    *,
    resolved_backend: str | None = None,
    llama_server_settings: LlamaServerSettings | None = None,
    memory_settings: EngineMemorySettings | None = None,
    cache_layer_count: int | None = None,
) -> Memory:
    """Estimate resident memory for a shard holding ``shard_fraction`` of a model.

    ``weight_runtime_bytes + kv_share + recurrent_share + music_workspace``
    where weights and KV both scale by ``shard_fraction``. Music is single-host
    and reserves its complete transient workspace. That single fraction
    works for every sharding because both quantities are linear in it:

    * Pipeline: ``shard_fraction = layers_held / n_layers`` (a node holds a
      contiguous layer range; weights and KV scale with the layer count).
    * Tensor: ``shard_fraction = 1 / world_size`` (a node holds all layers but
      ``1/world_size`` of each weight matrix and of the KV heads).

    ``shard_fraction == 1.0`` gives the whole-model footprint (single node).
    ``resolved_backend`` and ``llama_server_settings`` select the actual engine's
    slot and speculation costs; omitted settings use the shipped server defaults
    for advisory planning. Persisted placements supply their stamped settings.
    """
    if shard_fraction <= 0.0:
        return Memory()
    if model_card.separation is not None:
        # A separator has no autoregressive context/KV cache. Every admission
        # caller uses the same actual native forward/input/result policy.
        return estimate_weight_runtime_bytes(
            model_card,
            shard_fraction,
            resolved_backend=resolved_backend,
            memory_settings=memory_settings,
        )
    full_kv = Memory.from_bytes(
        per_token_kv_bytes(
            model_card,
            resolved_backend=resolved_backend,
            llama_server_settings=llama_server_settings,
            memory_settings=memory_settings,
            cache_layer_count=cache_layer_count,
        )
        * cache_allocation_tokens(
            context_budget,
            resolved_backend=resolved_backend,
            memory_settings=memory_settings,
        )
    )
    kv_share = full_kv * shard_fraction
    footprint = (
        estimate_weight_runtime_bytes(
            model_card,
            shard_fraction,
            resolved_backend=resolved_backend,
            memory_settings=memory_settings,
        )
        + kv_share
        + estimate_recurrent_cache_bytes(
            model_card,
            resolved_backend=resolved_backend,
            llama_server_settings=llama_server_settings,
        )
        * shard_fraction
        + estimate_music_workspace(model_card, resolved_backend=resolved_backend)
        + estimate_speech_workspace(model_card, resolved_backend=resolved_backend)
    )
    # A video card may name its working set for the largest request it
    # accepts. Both video engines honor it: a Comfy LTX render at the card's
    # longest clip and 1080p measured about 60 GiB beside 48 GiB of weights
    # and overhead, so weights alone under-reserve a render.
    if (
        honors_video_memory_budget(resolved_backend)
        and model_card.runtime is not None
        and model_card.runtime.video_memory_budget_bytes is not None
    ):
        footprint = max(
            footprint, Memory.from_bytes(model_card.runtime.video_memory_budget_bytes)
        )
    # A single-node GGUF vision runner owns the complete projector in addition
    # to the base weights. RPC donors bypass this shard guard; the RPC driver
    # reservation is handled explicitly by placement because llama.cpp chooses
    # the pooled weight split itself.
    if (
        shard_fraction >= 1.0
        and model_card.gguf_file is not None
        and model_card.vision is not None
        and model_card.vision.projector_size is not None
    ):
        footprint += Memory.from_bytes(model_card.vision.projector_size)
    bounds = memory_settings.file_reservation if memory_settings else None
    if bounds and shard_fraction == 1.0 and bounds.backend == resolved_backend:
        if context_budget != bounds.profile.context:
            # Never apply a projected discount to another window.
            return footprint + Memory.from_bytes(bounds.eligible)
        return max(
            footprint,
            Memory.from_bytes(max(bounds.profile.load, bounds.profile.steady)),
        )
    return footprint


def honors_video_memory_budget(resolved_backend: str | None) -> bool:
    """Whether a backend reserves a card's ``runtime.video_memory_budget_bytes``.

    The one test the estimator and placement's memory filter share, so the
    master admits a video placement against the same reservation the worker
    checks. Both video engines render one request on one host.
    """
    return resolved_backend is not None and (
        resolved_backend == "mlx_video-metal"
        or resolved_backend == "comfy"
        or resolved_backend.startswith("comfy-")
    )


def gpu_working_set_ceiling(ram_total: Memory) -> Memory:
    """Metal GPU working-set ceiling derived from total RAM (placement path)."""
    return ram_total * GPU_WORKING_SET_FRACTION


# The served engines that size a fixed context WINDOW at load from
# ``serving_n_ctx``: in-process llama.cpp and llama-server allocate ``n_ctx`` of KV
# up front (OOM-kill on overflow); vLLM passes it as ``vllm serve --max-model-len``
# (the max sequence length the loaded server accepts). All three need the served-context
# clamps and the worker fit-guard sized to the real window. MLX is NOT here: it
# grows KV lazily per request, so it must not be force-clamped (that would regress
# MLX context).
_UPFRONT_WINDOW_ENGINE_PREFIXES: Final = ("llama_cpp", "llama_server", "vllm")

#: Ceiling on the context window stamped (and therefore served and
#: admitted-against) for vLLM-resolved placements, until vLLM-aware admission
#: models engine-start cost. vLLM pre-allocates and CUDA-graph-captures its
#: FULL ``--max-model-len`` at startup: a 262k-context card turned a
#: ~3-minute bring-up into ~90 minutes on an A100-80GB even though the window
#: fit in memory. Applied at the stamp so placement admission and the served
#: window can never disagree (PR #649 review, both reviewers); the runner
#: min()s against the same constant as defense in depth.
VLLM_MAX_MODEL_LEN: Final = 32768


def shard_preallocates_kv_upfront(shard: ShardMetadata) -> bool:
    """Whether the runner for THIS shard commits a fixed context window at load.

    True for the served engines that size their load-time context from
    ``serving_n_ctx`` (llama.cpp, llama-server, vLLM); false for MLX (lazy KV).
    Those engines must have the served-context clamps and the worker fit-guard
    sized to the real window, or a stamped 32k/64k context could exceed what loads.

    Keys off the placement-RESOLVED backend (``shard.resolved_backend``, the engine
    this shard actually runs on) when available, which is the precise per-placement
    signal: a hybrid card that also allows MLX but resolves to a served engine on a
    non-MLX node is correctly treated as committing a window, and the same card
    resolving to ``mlx`` is not -- no MLX regression in the common (resolved) case.

    When the backend is UNRESOLVED (an exact ``CreateInstance`` payload, or a
    placement made before ``NodeResources`` gossiped, where the worker later falls
    back to its own local backend probe) it is CONSERVATIVE: any gguf pin OR any
    served-engine compatible-backend tag makes it window-committing, even for a card
    that ALSO lists MLX. We cannot prove such a shard will run MLX, and on a
    non-Darwin node the local probe won't advertise MLX and may dispatch it to a
    served engine -- so a load-time OOM / spawn failure from an unclamped window is
    the worse outcome than a conservatively floored context in that transient, rare
    window. MLX-only cards (no served tag) still grow KV lazily and are not clamped.
    """
    resolved = shard.resolved_backend
    if resolved is not None:
        # An engine package is launched with its context window stated
        # outright and commits it at load, like the served engines.
        return (
            resolved.startswith(_UPFRONT_WINDOW_ENGINE_PREFIXES)
            or package_engine_of(resolved) is not None
        )
    card = shard.model_card
    if card.gguf_file:
        return True
    return any(
        tag.startswith(_UPFRONT_WINDOW_ENGINE_PREFIXES)
        for tag in card.placement.compatible_backends
    )


def shard_admission_context_tokens(
    shard: ShardMetadata, context_token_limit: int | None
) -> int:
    """Return the context charged by reservations and the worker load guard.

    Fixed-window engines charge their entire positive stamp. Lazy-cache engines
    retain the ordinary floor, capped by a smaller enforced serving window.
    A 512-token placement cannot allocate an 8192-token request cache, so charging
    the larger floor would reject the reduced window that placement admitted.
    Missing or non-positive stamps retain the conservative default.
    """
    if context_token_limit is None or context_token_limit <= 0:
        return KV_CONTEXT_BUDGET_TOKENS
    return (
        context_token_limit
        if shard_preallocates_kv_upfront(shard)
        else min(KV_CONTEXT_BUDGET_TOKENS, context_token_limit)
    )


def vulkan_fills_carve_first(resolved_backend: str | None) -> bool:
    """Whether a shard's engine allocates through Vulkan.

    On a unified-memory AMD APU the Vulkan driver places device-local memory,
    weights and a fixed KV window alike, in the BIOS VRAM carve and spills to
    GTT (host RAM) only past it; a HIP engine on the same APU allocates from
    GTT. Measured on Strix Halo: a llama-server-vulkan steward with its fixed
    window loaded entirely into the carve and left host RAM untouched.
    """
    return resolved_backend is not None and resolved_backend.endswith("-vulkan")


def backend_offloads_to_vram(resolved_backend: str | None) -> bool:
    """Whether a resolved backend allocates weights + KV from DISCRETE GPU VRAM.

    A GPU compute tag (``llama_cpp-cuda`` / ``-rocm``, ``llama_server-cuda`` /
    ``-rocm``, ``vllm-cuda`` / ``-rocm``, ``comfy-cuda`` / ``-rocm``, or
    ``audio_cpp-cuda`` / ``-rocm`` / ``-vulkan``) offloads to dedicated VRAM.
    Metal lanes (audio.cpp, llama-server) use Apple unified memory. A ``-cpu`` tag OR a bare engine tag (no compute suffix) does not offload
    to the GPU and allocates from system RAM, so it does NOT. ``None``
    (unresolved) is treated as not-VRAM: we cannot confirm VRAM offload, so the
    caller stays conservative.
    """
    if resolved_backend is None:
        return False
    if resolved_backend == "comfy":
        # The video engine has no CPU mode: a card that names only the bare
        # engine tag still lands its model on the GPU.
        return True
    if resolved_backend.endswith("-metal"):
        # Every Metal lane (audio.cpp, the llama-server embedding lane) uses
        # Apple unified memory, which placement admits against system RAM.
        return False
    if package_engine_of(resolved_backend) is not None:
        # An engine package's lane names its memory pool: a GPU lane loads
        # into VRAM, a CPU lane or a bare engine name into system RAM.
        return resolved_backend.endswith(("-cuda", "-rocm", "-vulkan"))
    return resolved_backend.startswith(
        (
            "llama_cpp-",
            "llama_server-",
            "vllm-",
            "comfy-",
            "audio_cpp-",
            "audio_cpp_speech-",
        )
    ) and not resolved_backend.endswith("-cpu")


def _served_speculative_mode(
    model_card: ModelCard,
    resolved_backend: str | None,
    settings: LlamaServerSettings,
) -> str | None:
    if (
        not settings.speculation_enabled
        or (
            resolved_backend is not None
            and not resolved_backend.startswith("llama_server")
        )
        or model_card.runtime is None
    ):
        return None
    return model_card.runtime.served_spec_type


def estimate_recurrent_cache_bytes(
    model_card: ModelCard,
    *,
    resolved_backend: str | None = None,
    llama_server_settings: LlamaServerSettings | None = None,
) -> Memory:
    """Return fixed FP32 recurrent state for the configured llama.cpp instance.

    Unknown geometry retains the legacy approximation; it must not be described
    as a proven zero-cost recurrent model. Non-llama engines use their own memory
    contract. Unresolved planning uses shipped llama-server settings.
    """
    geometry = model_card.gguf_cache_geometry
    if geometry is None or (
        resolved_backend is not None
        and not resolved_backend.startswith(("llama_cpp", "llama_server"))
    ):
        return Memory()
    settings = llama_server_settings or LlamaServerSettings()
    mode = _served_speculative_mode(model_card, resolved_backend, settings)
    depth = (
        (model_card.runtime.served_spec_n_max or LLAMA_SERVER_DEFAULT_DRAFT_DEPTH)
        if mode in ("draft_mtp", "draft_eagle3", "draft_dflash")
        and model_card.runtime is not None
        else 0
    )
    slots = (
        1
        if resolved_backend is not None and resolved_backend.startswith("llama_cpp")
        else settings.effective_slots(
            speculative_vision=model_card.vision is not None
            and mode not in (None, "none")
        )
    )
    return Memory.from_bytes(
        geometry.recurrent_bytes(parallel_slots=slots, rollback_depth=depth)
    )


def per_token_kv_bytes(
    model_card: ModelCard,
    *,
    resolved_backend: str | None = None,
    llama_server_settings: LlamaServerSettings | None = None,
    memory_settings: EngineMemorySettings | None = None,
    cache_layer_count: int | None = None,
) -> int:
    """Whole-model KV-cache bytes consumed by ONE token of context.

    Uses artifact attention geometry when present, including embedded MTP only
    for a speculative served instance. Otherwise covers all layers at fp16
    (``KV_DTYPE_BYTES``); a node holding
    ``shard_fraction`` of the model pays ``per_token_kv_bytes * shard_fraction``
    per token. Returns 0 when the card lacks ``num_key_value_heads`` —
    callers must treat 0 as "KV cost unknown, cannot enforce a memory ceiling".
    """
    geometry = model_card.gguf_cache_geometry
    if geometry is not None and (
        resolved_backend is None
        or resolved_backend.startswith(("llama_cpp", "llama_server"))
    ):
        server_settings = llama_server_settings or LlamaServerSettings()
        mode = _served_speculative_mode(model_card, resolved_backend, server_settings)
        fp16_bytes = geometry.attention_bytes_per_token(
            embedded_mtp=mode == "draft_mtp"
        )
        if (resolved_backend or "").startswith("llama_server"):
            return llama_server_kv_scale(fp16_bytes, server_settings.kv_cache_type)
        return fp16_bytes
    kv_heads = model_card.num_key_value_heads
    if kv_heads is None or model_card.n_layers <= 0:
        return 0
    head_dim = model_card.attention_head_dim or KV_HEAD_DIM_FALLBACK
    full_precision = 2 * model_card.n_layers * kv_heads * head_dim * KV_DTYPE_BYTES
    if (resolved_backend or "").startswith("llama_server"):
        server_settings = llama_server_settings or LlamaServerSettings()
        return llama_server_kv_scale(full_precision, server_settings.kv_cache_type)
    policy = memory_settings or EngineMemorySettings()
    if (resolved_backend or "").startswith("vllm"):
        return vllm_kv_scale(full_precision, policy.vllm_kv_cache_dtype)
    if (
        "TextGeneration" not in model_card.tasks
        or not (resolved_backend or "").startswith("mlx")
        or policy.cache_backend == "default"
    ):
        return full_precision
    # Model-native rotating/recurrent caches are not automatically converted.
    # Only known standard cache layouts can justify a pre-load storage discount.
    family = model_card.family.lower().replace("-", "_")
    if (
        family not in {"llama", "qwen2", "qwen3", "qwen2_moe", "qwen3_moe"}
        or policy.cache_backend == "optiq"
    ):
        return full_precision
    active_layers = cache_layer_count or model_card.n_layers
    full_layers = min(active_layers, 2 * policy.fp16_edge_layers)
    compressed_layers = active_layers - full_layers
    if policy.cache_backend == "mlx_quantized":
        if head_dim % policy.group_size or (head_dim // (32 // policy.key_bits)) != (
            (head_dim * policy.key_bits + 31) // 32
        ):
            return full_precision
        # MLX affine storage packs codes into uint32 and retains two FP16
        # scale/bias arrays per K/V group. Round up packed words for odd widths.
        key = ((head_dim * policy.key_bits + 31) // 32) * 4 + (
            head_dim // policy.group_size
        ) * 4
        value = ((head_dim * policy.value_bits + 31) // 32) * 4 + (
            head_dim // policy.group_size
        ) * 4
        workspace = 2 * head_dim * KV_DTYPE_BYTES * kv_heads if compressed_layers else 0
    else:
        # TurboQuant currently stores uint8 indices, irrespective of codebook
        # bit width, plus one FP32 norm per vector. Its attention path expands
        # the current layer to FP16; include that peak rather than ideal packing.
        key = head_dim + 4
        value = head_dim + 4
        workspace = 2 * head_dim * KV_DTYPE_BYTES * kv_heads if compressed_layers else 0
    rank_bytes = (
        full_layers * 2 * head_dim * KV_DTYPE_BYTES * kv_heads
        + compressed_layers * (key + value) * kv_heads
        + workspace
    )
    return (rank_bytes * model_card.n_layers + active_layers - 1) // active_layers


def lazy_weight_bytes(model_card: ModelCard, *, resolved_backend: str | None) -> Memory:
    """Weight bytes the serving engine reads from disk on demand, not into memory.

    A card may name a lookup table that ``llama-server`` fetches row by row
    (``runtime.served_lazy_weight_bytes``; Qwen 4's n-gram embedding table is a
    third of its file). The ``llama_server`` runner starts the server with
    ``--lazy-mode on`` for such a card, so those bytes are not part of its
    resident weights.

    The saving is counted only where the setting is really on: for a shard
    whose resolved backend is a ``llama_server`` lane. The card and the
    resolved backend both travel on the placed shard, so the planner and the
    worker reach the same figure. An unresolved backend, the in-process
    ``llama_cpp`` engine and every other engine count the whole file.
    """
    runtime = model_card.runtime
    if (
        runtime is None
        or runtime.served_lazy_weight_bytes is None
        or resolved_backend is None
        or not resolved_backend.startswith("llama_server")
    ):
        return Memory()
    return Memory.from_bytes(
        min(runtime.served_lazy_weight_bytes, model_card.storage_size.in_bytes)
    )


def engine_parameter_bytes(
    model_card: ModelCard, *, resolved_backend: str | None
) -> Memory:
    """Budget the weights an engine keeps resident, without changing download size.

    NVFP4 is prepared as BF16. Native FP8 kernels may preserve FP8 or expand
    weights on a backend without that operation, so reserve two bytes per logical
    parameter until the engine reports a narrower resident allocation. Weights
    the served llama.cpp engine reads on demand are left out (see
    ``lazy_weight_bytes``).
    """
    if model_card.image is None or (
        resolved_backend is not None
        and not resolved_backend.startswith("stable_diffusion_cpp")
    ):
        return model_card.storage_size - lazy_weight_bytes(
            model_card, resolved_backend=resolved_backend
        )
    expanded = sum(
        max(
            0,
            2 * component.parameter_count
            - sum(item.size_bytes for item in component.files),
        )
        for component in model_card.image.components
        if component.tensor_format in {"modelopt_fp8", "modelopt_nvfp4"}
    )
    return model_card.storage_size + Memory.from_bytes(expanded)


def memory_estimate_notes(
    model_card: ModelCard,
    *,
    resolved_backend: str | None,
    memory_settings: EngineMemorySettings | None,
) -> tuple[str, ...]:
    """Explain effective cache accounting and conservative unknown-layout fallback."""
    if memory_settings and (bounds := memory_settings.file_reservation):
        profile = bounds.profile
        reserved = estimate_shard_footprint(
            model_card,
            1.0,
            profile.context,
            resolved_backend=resolved_backend,
            memory_settings=memory_settings,
        )
        return (
            f"Unified memory for {profile.context} tokens: {model_card.storage_size.in_gb:.2f} GiB on disk, "
            f"{bounds.eligible / (1 << 30):.2f} GiB read on demand. Reserve {reserved.in_gb:.2f} GiB "
            f"(load {profile.load / (1 << 30):.2f}, serving {profile.steady / (1 << 30):.2f}). "
            f"Temporary storage required: {profile.scratch / (1 << 30):.2f} GiB.",
        )
    if model_card.separation is not None:
        return (
            "Native separation reserves the implemented FP32, two-thread, 7.8-second trained forward window and bounded 120-second source/four-result buffers; no text KV cache is allocated.",
            "The conservative 3 GiB CPU/MPS reference is a runtime/workload reservation, not universal model memory or hardware qualification. Live capacity and native allocation guards remain required.",
        )
    if model_card.image is not None:
        return (
            "Native image auto-fit may stream parameters from RAM; effective runtime weight precision and margin are budgeted in system memory while the native engine fits GPU buffers.",
            *(
                (
                    "Packed diffusion weights reserve 16-bit expansion; compressed download size is not resident-memory size.",
                )
                if any(
                    component.tensor_format in {"modelopt_fp8", "modelopt_nvfp4"}
                    for component in model_card.image.components
                )
                else ()
            ),
        )
    if (
        model_card.num_key_value_heads is None
        and model_card.gguf_cache_geometry is None
    ):
        return (
            "Cache geometry is unknown; cache cost is covered only by the estimated runtime margin.",
        )
    policy = memory_settings or EngineMemorySettings()
    if policy.cache_backend == "default" or not (resolved_backend or "").startswith(
        "mlx"
    ):
        return (
            "Attention-cache estimate uses two-byte elements for the selected engine.",
        )
    family = model_card.family.lower().replace("-", "_")
    if policy.cache_backend == "optiq" or family not in {
        "llama",
        "qwen2",
        "qwen3",
        "qwen2_moe",
        "qwen3_moe",
    }:
        return (
            f"Selected {policy.cache_backend} layout is not established before load; using a conservative FP16 cache budget.",
        )
    if policy.cache_backend == "mlx_quantized":
        dimension = model_card.attention_head_dim or KV_HEAD_DIM_FALLBACK
        if (
            dimension % policy.group_size
            or dimension // (32 // policy.key_bits)
            != (dimension * policy.key_bits + 31) // 32
        ):
            return (
                "Selected affine cache layout is not supported by the known geometry; using a conservative FP16 budget.",
            )
        return (
            f"Cache uses {policy.key_bits}-bit affine storage, group metadata, allocation padding and temporary attention workspace.",
        )
    return (
        "TurboQuant cache uses byte-sized codes, FP32 norms, full-precision edge layers where configured, and temporary FP16 workspace.",
    )


def shard_fraction_of_model(shard: ShardMetadata) -> float | None:
    """Fraction of the whole model's weights AND KV held by one shard.

    Mirrors the placement-side accounting in ``estimate_shard_footprint``:
    pipeline shards hold a contiguous layer range, tensor shards hold all
    layers but ``1/world_size`` of each matrix and of the KV heads. CFG shards
    (image models) have no text-generation KV admission story, so ``None``.
    """
    match shard:
        case TensorShardMetadata():
            return 1.0 / shard.world_size if shard.world_size > 0 else None
        case PipelineShardMetadata():
            if shard.n_layers <= 0:
                return None
            return (shard.end_layer - shard.start_layer) / shard.n_layers
        case CfgShardMetadata():
            return None
        case RpcDonorShardMetadata():
            # An RPC memory donor (#328) holds no Skulk-assigned share:
            # llama.cpp splits the pooled model across the devices itself, so
            # per-node fraction accounting does not apply. None makes the
            # context-ceiling stamp fall back to the card's advertised limit
            # for RPC instances.
            return None


def _system_ram_window_tokens(
    shard_assignments: ShardAssignments,
    model_card: ModelCard,
    node_ram_totals: Mapping[NodeId, Memory],
    node_ram_available: Mapping[NodeId, Memory],
    fixed_memory_by_node: Mapping[NodeId, Memory],
) -> int:
    """Served window for a fixed-window engine whose KV lands in system RAM.

    The window is committed at load against what the node has free then, so
    it is sized from the live ``ram_available`` the master admitted the
    placement against, capped at the node's GPU working-set ceiling (the same
    pool the worker's own pre-spawn guard checks on such a node), less the
    guard's ``LOAD_FIT_TOLERANCE`` as headroom, after the shard's weights and
    overhead. The smallest hosting node bounds the
    instance. It is never below ``KV_CONTEXT_BUDGET_TOKENS``: admission
    already guaranteed that much KV fits, so a live reading lower than the
    floor cannot shrink the window the placement was admitted for. A missing
    live figure or an unsizeable shard on any hosting node keeps the floor,
    the safe window when nothing better is known.
    """
    window: int | None = None
    for node_id, runner_id in shard_assignments.node_to_runner.items():
        ram_total = node_ram_totals.get(node_id)
        ram_available = node_ram_available.get(node_id)
        if ram_total is None or ram_available is None:
            return KV_CONTEXT_BUDGET_TOKENS
        node_tokens = _node_window_tokens(
            model_card,
            shard_assignments.runner_to_shard[runner_id],
            min(ram_available, gpu_working_set_ceiling(ram_total))
            * (1.0 - LOAD_FIT_TOLERANCE),
            fixed_memory_by_node.get(node_id, Memory()),
        )
        if node_tokens is None:
            return KV_CONTEXT_BUDGET_TOKENS
        window = node_tokens if window is None else min(window, node_tokens)
    if window is None:
        return KV_CONTEXT_BUDGET_TOKENS
    return max(KV_CONTEXT_BUDGET_TOKENS, window)


def _node_window_tokens(
    model_card: ModelCard,
    shard: ShardMetadata,
    working_set: Memory,
    fixed_memory: Memory,
) -> int | None:
    """Tokens of KV that fit ``working_set`` after the shard's weights and overhead.

    ``None`` when the shard's share of the model or its per-token KV cost is
    unknown, so the caller cannot size a window at all.
    """
    whole_model_token_bytes = per_token_kv_bytes(
        model_card,
        resolved_backend=shard.resolved_backend,
        llama_server_settings=shard.llama_server_settings,
        memory_settings=shard.memory_settings,
        cache_layer_count=shard.end_layer - shard.start_layer,
    )
    fraction = shard_fraction_of_model(shard)
    if fraction is None or fraction <= 0.0 or whole_model_token_bytes <= 0:
        return None
    kv_budget = (
        working_set
        - estimate_weight_runtime_bytes(
            model_card,
            fraction,
            resolved_backend=shard.resolved_backend,
            memory_settings=shard.memory_settings,
        )
        - estimate_recurrent_cache_bytes(
            model_card,
            resolved_backend=shard.resolved_backend,
            llama_server_settings=shard.llama_server_settings,
        )
        * fraction
        - fixed_memory
    )
    tokens = max(0, int(kv_budget.in_bytes / (whole_model_token_bytes * fraction)))
    if (
        shard.memory_settings is not None
        and shard.memory_settings.cache_backend != "default"
        and (shard.resolved_backend or "").startswith("mlx")
    ):
        tokens = max(0, (tokens // 256 - 1) * 256)
    return tokens


def instance_context_token_limit(
    shard_assignments: ShardAssignments,
    node_ram_totals: Mapping[NodeId, Memory],
    node_vram: Mapping[NodeId, Memory] | None = None,
    unified_memory_gpu_nodes: AbstractSet[NodeId] | None = None,
    fixed_memory_by_node: Mapping[NodeId, Memory] | None = None,
    node_ram_available: Mapping[NodeId, Memory] | None = None,
) -> int | None:
    """Context-token ceiling for one placed instance, computed once at placement.

    For each hosting node: tokens that fit in the GPU working set after the
    node's weight share and overhead, at the shard's per-token KV cost. The
    instance ceiling is the minimum across nodes (the smallest rank OOMs
    first and takes the whole ring down), then min'd with the card's
    advertised ``context_length`` (0 means unadvertised).

    The master computes this once when it places the instance and stamps the
    value on the replicated placement; every rank reads the stamp rather than
    recomputing it, which is what keeps multi-rank admission verdicts
    identical (divergent verdicts deadlock the collectives). The static
    inputs (``ram_total``, discrete VRAM totals) give the memory-fit window.
    ``node_ram_available`` is the live figure the master observed for each
    hosting node at placement time, the same figure it admitted the placement
    against; it is used for exactly one thing, sizing the served window of a
    fixed-window engine on a node whose window lands in system RAM (see
    below), and never by a worker after placement.

    ``node_vram`` (a node's usable GPU memory, see ``usable_vram_by_node``) is
    the working-set ceiling for a GPU-offload node, mirroring the memory-fit
    admission: without it a model whose weights exceed ``0.75 * ram_total`` but
    fit in GPU memory would get a negative KV budget and a 0-token ceiling
    (every request rejected), even though placement admitted it against that
    pool. ``unified_memory_gpu_nodes`` distinguishes APUs whose usable pool
    includes host RAM from true discrete VRAM. A fixed-window served engine
    lifts above the context floor freely on the latter. Everywhere else (Apple
    unified memory, an APU, a CPU-resolved shard) the window is committed in
    system RAM at load, so it is sized from the live ``ram_available`` the
    master admitted against, capped at the static fit, and never below the
    floor; without a live figure for every hosting node it stays at the floor.

    Returns ``None`` when no ceiling is enforceable (unknown KV cost or
    missing node memory, falling back to the card limit when that exists).
    """
    node_vram = node_vram or {}
    unified_memory_gpu_nodes = unified_memory_gpu_nodes or frozenset()
    fixed_memory_by_node = fixed_memory_by_node or {}
    node_ram_available = node_ram_available or {}
    model_card: ModelCard | None = None
    memory_limit: int | None = None
    for shard in shard_assignments.runner_to_shard.values():
        model_card = shard.model_card
        break
    if model_card is None:
        return None
    # Whether this placement is served by a window-committing engine (llama.cpp /
    # llama-server / vLLM, per shard_preallocates_kv_upfront), keyed off the resolved
    # backend per shard. Gates the load-time OOM/spawn-failure clamps below. All
    # shards of an instance share the engine, so any window-committing shard makes
    # the instance window-committing.
    served_preallocates = any(
        shard_preallocates_kv_upfront(shard)
        for shard in shard_assignments.runner_to_shard.values()
    )

    if per_token_kv_bytes(model_card) > 0:
        node_to_runner = shard_assignments.node_to_runner
        for node_id, runner_id in node_to_runner.items():
            shard = shard_assignments.runner_to_shard[runner_id]
            ram_total = node_ram_totals.get(node_id)
            # A shard explicitly resolved to a backend that does not offload
            # (``-cpu``, a bare tag) lives in system RAM even on a host with a
            # discrete GPU; its fit is the RAM working set, not the card's
            # VRAM, or a small GPU would cap a large CPU placement. An
            # unresolved shard on a GPU host keeps the VRAM fit placement
            # admitted it against.
            in_system_ram = (
                shard.resolved_backend is not None
                and not backend_offloads_to_vram(shard.resolved_backend)
            )
            working_set = (None if in_system_ram else node_vram.get(node_id)) or (
                gpu_working_set_ceiling(ram_total) if ram_total is not None else None
            )
            node_tokens = (
                _node_window_tokens(
                    model_card,
                    shard,
                    working_set,
                    fixed_memory_by_node.get(node_id, Memory()),
                )
                if working_set is not None
                else None
            )
            if node_tokens is None:
                memory_limit = None
                break
            memory_limit = (
                node_tokens if memory_limit is None else min(memory_limit, node_tokens)
            )

    # A window-committing served engine commits this context at load (serving_n_ctx),
    # so it must fit the memory actually available then. On a discrete-VRAM node the
    # fit above is derived from VRAM -- the same pool placement admits against -- so
    # the lift is safe (and validated on GPU hardware). On a node WITHOUT discrete
    # VRAM the fit above is derived from static ``ram_total``, but the load-time
    # window competes with live ``ram_available`` (which placement admits against
    # and which can be far lower under memory pressure), so a ram_total-sized window
    # could OOM the node on load. Such placements are sized from the live figure
    # the master admitted against instead (never above the static fit, never
    # below the floor), and fall back to the floor when a live figure is missing.
    if served_preallocates and memory_limit is not None:
        # The static fit stands only where the served window lands in DISCRETE
        # VRAM (the pool placement admitted against): every hosting shard must
        # both resolve to a GPU-offload backend (``-cuda`` / ``-rocm``; a ``-cpu``
        # / bare tag does not offload to the GPU and commits the window in SYSTEM
        # RAM, which competes with live ram_available) AND run on a node reporting
        # discrete VRAM. A unified-memory APU remains in ``node_vram`` for
        # placement because its GPU can use the combined carve-out + GTT pool, but
        # it is excluded here: llama.cpp's load-time amdgpu allocations consume
        # host pages too, so a steady-state combined-pool fit does not bound the
        # fixed KV window it commits. Anything else -- Apple unified memory, an
        # APU, CPU-resolved on a GPU node, a non-VRAM node, or an unresolved
        # backend -- takes the live-RAM window below.
        lift_in_vram = all(
            node_vram.get(node_id) is not None
            and node_id not in unified_memory_gpu_nodes
            and backend_offloads_to_vram(
                shard_assignments.runner_to_shard[runner_id].resolved_backend
            )
            for node_id, runner_id in shard_assignments.node_to_runner.items()
        )
        if not lift_in_vram:
            memory_limit = min(
                memory_limit,
                _system_ram_window_tokens(
                    shard_assignments,
                    model_card,
                    node_ram_totals,
                    node_ram_available,
                    fixed_memory_by_node,
                ),
            )

    card_limit = model_card.context_length if model_card.context_length > 0 else None
    if memory_limit is None:
        limit = card_limit
    elif card_limit is None:
        limit = memory_limit
    else:
        limit = min(memory_limit, card_limit)

    # vLLM startup-cost cap (see VLLM_MAX_MODEL_LEN): applies when the
    # placement resolves to the vllm engine (every shard's resolved_backend),
    # falling back to the card declaring ONLY vllm backends when resolution
    # has not happened yet. Deterministic: resolved backends and card
    # backends are both static placement inputs.
    resolved = [
        shard.resolved_backend for shard in shard_assignments.runner_to_shard.values()
    ]
    if any(r is not None for r in resolved):
        placement_is_vllm = all(
            r is not None and r.startswith("vllm") for r in resolved
        )
    else:
        declared = model_card.placement.compatible_backends
        placement_is_vllm = bool(declared) and all(
            tag.startswith("vllm") for tag in declared
        )
    if placement_is_vllm:
        limit = VLLM_MAX_MODEL_LEN if limit is None else min(limit, VLLM_MAX_MODEL_LEN)

    # This ceiling is now the value the runner actually serves: the window-committing
    # served engines (llama_cpp / llama_server / vllm, the runners that call
    # ``serving_n_ctx``) commit their load-time context window at
    # ``serving_n_ctx(context_token_limit)``, i.e. this memory-fit window, not a
    # fixed 8192. The ceiling and the runner
    # window moved off the shared constant together, as the previous fixed-clamp
    # comment anticipated: placement's per-node fit is derived from the same working
    # set as this ceiling, so a node admitted at the KV_CONTEXT_BUDGET_TOKENS floor
    # can hold the KV for this larger window (see filter_cycles_by_memory and
    # serving_n_ctx). The old fixed 8192 clamp made served models unusable for
    # real-context work (a codebase does not fit in 8192 tokens). On an admitted
    # node the memory fit is >= the floor, so the window is too -- EXCEPT when the
    # model's own advertised max context is smaller, in which case it serves that
    # smaller max (a 4k-context model serves 4k, not 8k).
    #
    # SAFETY (served engine, load-time OOM): a window-committing served engine
    # (llama.cpp / llama-server / vLLM, per shard_preallocates_kv_upfront) commits a
    # fixed context window at load, so it MUST be a real memory-fit value. When the
    # fit is uncomputable (the card has no ``num_key_value_heads`` so
    # ``per_token_kv_bytes`` is 0, node memory is missing, or an RPC-donor / CFG
    # shard has no ``shard_fraction``), ``memory_limit`` is None and the branch above
    # would fall back to the card's advertised max -- which for a 128k model would
    # commit a fictitious window and OOM / fail to load. In that uncomputable case
    # only, clamp the ceiling back to the budget floor (the old safety the fixed
    # clamp used to provide). This does not affect MLX, which grows its KV cache
    # lazily per request (no up-front window) and keeps the full memory/card fit.
    #
    # KV dtype (#584): the fit assumes fp16 KV (KV_DTYPE_BYTES); enabling KV-cache
    # quantization must feed the estimate the quantized bytes-per-token or this
    # ceiling would be sized against the wrong footprint.
    if served_preallocates and memory_limit is None:
        limit = (
            KV_CONTEXT_BUDGET_TOKENS
            if limit is None
            else min(limit, KV_CONTEXT_BUDGET_TOKENS)
        )
    return limit
