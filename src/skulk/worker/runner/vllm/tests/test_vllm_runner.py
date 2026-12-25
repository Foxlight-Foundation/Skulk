# pyright: reportPrivateUsage=false, reportAny=false
"""Unit tests for the pure helpers of the vLLM served-backend runner.

The live subprocess + streaming path is validated on GPU hardware; these cover
the pure, engine-specific logic: the ``vllm serve`` argument builder, the OpenAI
SSE parser, and the GPU-memory-utilization knob.
"""

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.types.common import CommandId, ModelId
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import AcceleratorMetrics
from skulk.shared.types.tasks import (
    CANCEL_ALL_TASKS,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.worker.runners import RunnerReady, RunnerRunning
from skulk.worker.runner.vllm.plain_chat import PLAIN_CHAT_TEMPLATE
from skulk.worker.runner.vllm.runner import (
    _DEFAULT_GPU_MEMORY_UTILIZATION,
    _DEFAULT_MAX_CONCURRENT_REQUESTS,
    _GPU_MEMORY_UTILIZATION_ENV,
    _MAX_CONCURRENT_REQUESTS_ENV,
    GpuMemoryShare,
    _configured_gpu_memory_utilization,
    _device_memory_total,
    _max_concurrent_requests,
    _read_artifact_kv_bytes_per_token,
    artifact_kv_bytes_per_token,
    build_vllm_serve_args,
    parse_openai_sse_line,
    resolve_gpu_memory_utilization,
    vllm_generation_kwargs,
    vllm_reasoning_overrides,
    vllm_server_env,
)
from skulk.worker.runner.vllm.runner import (
    Runner as VllmRunner,
)


def _params(**overrides: object) -> SimpleNamespace:
    base: dict[str, object] = dict(
        max_output_tokens=None,
        temperature=None,
        top_p=None,
        top_k=None,
        min_p=None,
        repetition_penalty=None,
        stop=None,
        seed=None,
        enable_thinking=None,
        reasoning_effort=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_vllm_generation_kwargs_uses_vllm_parameter_names() -> None:
    kwargs = vllm_generation_kwargs(
        _params(
            max_output_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            min_p=0.05,
            repetition_penalty=1.1,
            stop=["</s>"],
            seed=7,
        )
    )
    assert kwargs["max_tokens"] == 256
    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.9
    assert kwargs["top_k"] == 40
    assert kwargs["min_p"] == 0.05
    # vLLM's name, not llama.cpp's repeat_penalty (which vLLM would ignore).
    assert kwargs["repetition_penalty"] == 1.1
    assert "repeat_penalty" not in kwargs
    assert kwargs["stop"] == ["</s>"]
    assert kwargs["seed"] == 7


def test_vllm_generation_kwargs_omits_unset() -> None:
    assert vllm_generation_kwargs(_params()) == {}


def test_vllm_reasoning_overrides_maps_thinking_controls() -> None:
    assert vllm_reasoning_overrides(_params(enable_thinking=False)) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert vllm_reasoning_overrides(_params(reasoning_effort="high")) == {
        "reasoning_effort": "high"
    }
    # "none" effort is not a valid server value; disabling goes via enable_thinking.
    assert vllm_reasoning_overrides(_params(reasoning_effort="none")) == {}
    assert vllm_reasoning_overrides(_params()) == {}


def test_vllm_reasoning_overrides_use_an_effort_the_template_accepts() -> None:
    # Qwen 4's template raises on any effort but low, high and xhigh.
    card = ModelCard(
        model_id=ModelId("Qwen/Qwen4-35B-A3B-FP8"),
        storage_size=Memory.from_mb(100),
        n_layers=40,
        hidden_size=2048,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        family="qwen",
    )
    assert vllm_reasoning_overrides(
        _params(enable_thinking=True, reasoning_effort="medium"), card
    ) == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "high",
    }
    assert vllm_reasoning_overrides(
        _params(enable_thinking=False, reasoning_effort="low"), card
    ) == {"chat_template_kwargs": {"enable_thinking": False}}


def _serve_args(**overrides: object) -> list[str]:
    kwargs: dict[str, object] = dict(
        binary="/opt/vllm/bin/vllm",
        model_dir=Path("/models/org--repo"),
        served_model_name="org/repo",
        host="127.0.0.1",
        port=51234,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        trust_remote_code=False,
        max_num_seqs=32,
    )
    kwargs.update(overrides)
    return build_vllm_serve_args(**kwargs)  # type: ignore[arg-type]


def test_build_vllm_serve_args_shape() -> None:
    args = _serve_args()
    assert args[0] == "/opt/vllm/bin/vllm"
    assert args[1] == "serve"
    assert args[2] == "/models/org--repo"
    # served-model-name decouples the addressed id from the on-disk path.
    assert args[args.index("--served-model-name") + 1] == "org/repo"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "51234"
    assert args[args.index("--max-model-len") + 1] == "8192"
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.9000"
    # single-node in this slice.
    assert args[args.index("--tensor-parallel-size") + 1] == "1"
    # Required for prompt_tokens_details in the include_usage final chunk;
    # without it the cache-honest prompt rate (#631) never sees cached counts.
    assert "--enable-prompt-tokens-details" in args
    # The text-only runner must not warm encoders its admission never reserved.
    assert "--language-model-only" in args


def test_build_vllm_serve_args_reasoning_parser() -> None:
    # A card-pinned reasoning parser reaches the server; without one vLLM
    # streams a reasoning model's thinking inline as answer text.
    args = _serve_args(reasoning_parser="muse_glimmer")
    assert args[args.index("--reasoning-parser") + 1] == "muse_glimmer"
    assert "--reasoning-parser" not in _serve_args()


def test_build_vllm_serve_args_chat_template() -> None:
    args = _serve_args(chat_template="{{ messages }}")
    assert args[args.index("--chat-template") + 1] == "{{ messages }}"
    # A model with its own format never has it overridden.
    assert "--chat-template" not in _serve_args()


def test_build_vllm_serve_args_trust_remote_code() -> None:
    assert "--trust-remote-code" not in _serve_args(trust_remote_code=False)
    assert "--trust-remote-code" in _serve_args(trust_remote_code=True)


def test_parse_sse_content_delta() -> None:
    line = 'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}'
    delta = parse_openai_sse_line(line)
    assert delta is not None
    assert delta.content == "hello"
    assert delta.reasoning == ""
    assert delta.finish is None
    assert delta.done is False


def test_parse_sse_reasoning_delta() -> None:
    line = 'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}'
    delta = parse_openai_sse_line(line)
    assert delta is not None
    assert delta.reasoning == "think"
    assert delta.content == ""


def test_parse_sse_finish_reason_mapped() -> None:
    line = 'data: {"choices":[{"delta":{"content":""},"finish_reason":"length"}]}'
    delta = parse_openai_sse_line(line)
    assert delta is not None
    assert delta.finish == "length"


def test_parse_sse_preserves_content_filter() -> None:
    # vLLM can emit content_filter; it must not be collapsed to a normal stop.
    line = 'data: {"choices":[{"delta":{"content":""},"finish_reason":"content_filter"}]}'
    delta = parse_openai_sse_line(line)
    assert delta is not None
    assert delta.finish == "content_filter"


def test_parse_sse_done_sentinel() -> None:
    delta = parse_openai_sse_line("data: [DONE]")
    assert delta is not None
    assert delta.done is True


@pytest.mark.parametrize(
    "line",
    [
        "event: ping",  # non-data line
        "data: {not json}",  # malformed json
        'data: {"choices":[]}',  # choice-less payload without usage
        # usage may only ride a well-formed chunk: choices exactly [] (the
        # include_usage final chunk) or a dict-bearing choices list.
        'data: {"usage":{"prompt_tokens":5}}',  # no choices key at all
        'data: {"choices":"x","usage":{"prompt_tokens":5}}',  # malformed choices
        'data: {"choices":[42],"usage":{"prompt_tokens":5}}',  # non-dict choice
        "",  # blank
    ],
)
def test_parse_sse_skips_non_deltas(line: str) -> None:
    assert parse_openai_sse_line(line) is None


def test_parse_sse_usage_final_chunk() -> None:
    # The stream_options include_usage final chunk: empty choices, engine-exact
    # counts (#631). Must parse into a usage-bearing delta, not be skipped.
    line = (
        'data: {"choices":[],"usage":{"prompt_tokens":1000,'
        '"completion_tokens":40,"prompt_tokens_details":{"cached_tokens":990}}}'
    )
    delta = parse_openai_sse_line(line)
    assert delta is not None
    assert delta.usage == {
        "prompt_tokens": 1000,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 990},
    }
    assert delta.content == "" and delta.finish is None and not delta.done


def test_parse_sse_usage_on_choice_chunk() -> None:
    # Some servers attach usage on the last choice-bearing chunk instead of a
    # separate one; it must ride along with the delta.
    line = (
        'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":7,"completion_tokens":2}}'
    )
    delta = parse_openai_sse_line(line)
    assert delta is not None
    assert delta.content == "hi"
    assert delta.finish == "stop"
    assert delta.usage == {"prompt_tokens": 7, "completion_tokens": 2}


def test_usage_count_bool_and_shape_guards() -> None:
    from skulk.worker.runner.vllm.runner import _usage_count

    assert _usage_count({"prompt_tokens": 1000}, "prompt_tokens") == 1000
    assert _usage_count({"prompt_tokens": True}, "prompt_tokens") is None
    assert _usage_count({"prompt_tokens": -1}, "prompt_tokens") is None
    assert _usage_count({"prompt_tokens": "10"}, "prompt_tokens") is None
    assert _usage_count(None, "prompt_tokens") is None


def test_gpu_memory_utilization_unset_is_not_pinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(_GPU_MEMORY_UTILIZATION_ENV, raising=False)
    assert _configured_gpu_memory_utilization() is None


def test_gpu_memory_utilization_env_pins_the_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_GPU_MEMORY_UTILIZATION_ENV, "0.75")
    assert _configured_gpu_memory_utilization() == 0.75


@pytest.mark.parametrize("bad", ["nonsense", "0", "1.5", "-0.2"])
def test_gpu_memory_utilization_ignores_bad_values(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    # Unparseable or out-of-(0,1] values are ignored, so the runner sizes vLLM
    # from its placement rather than passing a fraction that fails at spawn.
    monkeypatch.setenv(_GPU_MEMORY_UTILIZATION_ENV, bad)
    assert _configured_gpu_memory_utilization() is None


_GIB = 1024**3
_GB10_TOTAL = 130_595_991_552
_QWEN_7B_KV = 2 * 28 * 4 * 128 * 2
"""The artifact bound for the 7B shape below: 28 layers, 4 KV heads, 128 wide."""


def _sized_card(*, kv_heads: int | None = 4) -> ModelCard:
    """A 14 GiB, 28-layer text card shaped like the served Qwen2.5-7B."""
    return ModelCard(
        model_id=ModelId("org/sized"),
        storage_size=Memory.from_bytes(14 * _GIB),
        n_layers=28,
        hidden_size=3584,
        supports_tensor=False,
        num_key_value_heads=kv_heads,
        tasks=[ModelTask.TextGeneration],
    )


def test_artifact_bound_derives_head_width_from_hidden_size() -> None:
    config: dict[str, object] = {
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "hidden_size": 3584,
    }
    assert artifact_kv_bytes_per_token(config) == _QWEN_7B_KV


def test_artifact_bound_reads_nested_wide_head_geometry() -> None:
    """Gemma 4 nests its decoder and names wider heads for global layers.

    Its 8 KV heads at 256 wide outweigh the single 512-wide global head, so
    every layer counts at 2048 elements for keys and again for values.
    """
    config: dict[str, object] = {
        "model_type": "gemma4_unified",
        "text_config": {
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_global_key_value_heads": 1,
            "hidden_size": 3840,
        },
    }
    assert artifact_kv_bytes_per_token(config) == 2 * 48 * 8 * 256 * 2


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"num_hidden_layers": 28, "hidden_size": 3584},
        {"num_hidden_layers": "28", "num_attention_heads": 28, "hidden_size": 3584},
        {"text_config": {"num_hidden_layers": 0, "num_attention_heads": 8, "head_dim": 64}},
    ],
)
def test_artifact_bound_needs_the_full_geometry(config: dict[str, object]) -> None:
    assert artifact_kv_bytes_per_token(config) is None


def test_artifact_bound_reads_the_served_directory(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        '{"num_hidden_layers": 28, "num_attention_heads": 28, '
        '"num_key_value_heads": 4, "hidden_size": 3584}'
    )
    assert _read_artifact_kv_bytes_per_token(tmp_path) == _QWEN_7B_KV


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]"])
def test_artifact_bound_is_unknown_without_a_readable_config(
    tmp_path: Path, content: str | None
) -> None:
    if content is not None:
        (tmp_path / "config.json").write_text(content)
    assert _read_artifact_kv_bytes_per_token(tmp_path) is None


def test_share_holds_the_placement_footprint() -> None:
    """The share covers the reserved footprint, rounded up to a ten-thousandth.

    14 GiB of weights at the 1.30 overhead factor, 1.75 GiB of KV cache for a
    32768-token window and the 256 MB floor come to about 20.2 GiB, which is
    about 0.1661 of a GB10's shared pool, not the fixed 0.90. The rounding
    leaves at most a ten-thousandth of the device outside the reservation.
    """
    from skulk.shared.models.memory_estimate import estimate_shard_footprint

    footprint = estimate_shard_footprint(
        _sized_card(), 1.0, context_budget=32768, resolved_backend="vllm-cuda"
    ).in_bytes
    share = resolve_gpu_memory_utilization(
        _sized_card(), 32768, "vllm-cuda", _GB10_TOTAL, None, _QWEN_7B_KV
    )
    assert share.basis == "placement"
    assert 0.16 < share.fraction < 0.17
    assert share.fraction * _GB10_TOTAL >= footprint - 1
    assert share.fraction * _GB10_TOTAL - footprint < _GB10_TOTAL / 10_000


def test_share_grows_with_the_served_window() -> None:
    short = resolve_gpu_memory_utilization(
        _sized_card(), 4096, "vllm-cuda", _GB10_TOTAL, None, _QWEN_7B_KV
    )
    long = resolve_gpu_memory_utilization(
        _sized_card(), 32768, "vllm-cuda", _GB10_TOTAL, None, _QWEN_7B_KV
    )
    assert short.fraction < long.fraction


def test_mtp_share_matches_the_same_admitted_capacity() -> None:
    """A lower declared sequence cap lowers both reservation and server budget."""
    from skulk.shared.models.engine_memory_settings import EngineMemorySettings
    from skulk.shared.models.memory_estimate import estimate_shard_footprint
    from skulk.shared.models.model_cards import RuntimeCapabilityCardConfig

    card = _sized_card().model_copy(update={"runtime": RuntimeCapabilityCardConfig(vllm_spec_method="mtp", vllm_spec_num_tokens=2)})
    small = EngineMemorySettings(vllm_max_concurrent_requests=8)
    footprint = estimate_shard_footprint(card, 1, 32768, resolved_backend="vllm-cuda", memory_settings=small).in_bytes
    share = resolve_gpu_memory_utilization(card, 32768, "vllm-cuda", _GB10_TOTAL, None, _QWEN_7B_KV, memory_settings=small)
    full = resolve_gpu_memory_utilization(card, 32768, "vllm-cuda", _GB10_TOTAL, None, _QWEN_7B_KV, memory_settings=EngineMemorySettings())
    assert full.fraction > share.fraction
    assert share.fraction * _GB10_TOTAL >= footprint - 1
    assert share.fraction * _GB10_TOTAL - footprint < _GB10_TOTAL / 10_000


def test_operator_pin_wins_over_sizing() -> None:
    share = resolve_gpu_memory_utilization(
        _sized_card(), 32768, "vllm-cuda", _GB10_TOTAL, 0.6, _QWEN_7B_KV
    )
    assert share == GpuMemoryShare(0.6, "pinned")


def test_wide_head_model_share_covers_the_artifact_cache() -> None:
    """A card's 128-wide estimate cannot shrink a wide-head model's share.

    A Gemma 4 12B shape on a 48 GiB GPU: the card estimates 6 GiB of window KV
    cache, but at the artifact's 256-wide heads the bound is 12 GiB. The share
    covers 8 GiB of weights, those 12 GiB and vLLM's runtime reserve.
    """
    card = ModelCard(
        model_id=ModelId("org/wide"),
        storage_size=Memory.from_bytes(8 * _GIB),
        n_layers=48,
        hidden_size=3840,
        supports_tensor=False,
        num_key_value_heads=8,
        tasks=[ModelTask.TextGeneration],
    )
    device_total = 48 * _GIB
    share = resolve_gpu_memory_utilization(
        card, 32768, "vllm-cuda", device_total, None, 2 * 48 * 8 * 256 * 2
    )
    assert share.basis == "placement"
    assert share.fraction * device_total >= (8 + 12 + 1) * _GIB


def test_card_without_kv_geometry_is_sized_from_its_artifact() -> None:
    """The artifact's config sizes a card that omits num_key_value_heads.

    Its footprint holds no KV cache, and sizing from it alone left vLLM 0.16
    GiB for a Qwen3-0.6B window that needs 3.5 GiB; the artifact bound covers
    the window.
    """
    card = ModelCard(
        model_id=ModelId("org/unsized"),
        storage_size=Memory.from_bytes(1_519_209_243),
        n_layers=28,
        hidden_size=1024,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    artifact = 2 * 28 * 8 * 128 * 2
    share = resolve_gpu_memory_utilization(
        card, 32768, "vllm-cuda", _GB10_TOTAL, None, artifact
    )
    assert share.basis == "placement"
    assert share.fraction * _GB10_TOTAL >= 1_519_209_243 + artifact * 32768 + _GIB


def test_unreadable_artifact_geometry_keeps_the_default_share() -> None:
    share = resolve_gpu_memory_utilization(
        _sized_card(), 32768, "vllm-cuda", _GB10_TOTAL, None, None
    )
    assert share == GpuMemoryShare(_DEFAULT_GPU_MEMORY_UTILIZATION, "no_kv_geometry")


@pytest.mark.parametrize("total", [None, 0])
def test_unknown_device_total_keeps_the_default_share(total: int | None) -> None:
    share = resolve_gpu_memory_utilization(
        _sized_card(), 32768, "vllm-cuda", total, None, _QWEN_7B_KV
    )
    assert share == GpuMemoryShare(
        _DEFAULT_GPU_MEMORY_UTILIZATION, "unknown_device_total"
    )


def test_small_model_share_covers_vllm_runtime_memory() -> None:
    """A tiny model still gets its window's KV cache after vLLM's own memory.

    Half a GiB of weights at the 1.30 factor leaves only 0.15 GiB of overhead
    allowance, less than vLLM's cold compilation and CUDA runtime reserve.
    Placement and server sizing both hold weights, 3.5 GiB of window KV
    cache and the shared 3 GiB reserve.
    """
    card = ModelCard(
        model_id=ModelId("org/tiny"),
        storage_size=Memory.from_bytes(_GIB // 2),
        n_layers=28,
        hidden_size=1024,
        supports_tensor=False,
        num_key_value_heads=8,
        tasks=[ModelTask.TextGeneration],
    )
    device_total = 24 * _GIB
    share = resolve_gpu_memory_utilization(
        card, 32768, "vllm-cuda", device_total, None, 2 * 28 * 8 * 128 * 2
    )
    assert share.basis == "placement"
    assert share.fraction * device_total >= 7.0 * _GIB


def test_share_never_exceeds_the_fixed_default() -> None:
    """Sizing never asks for more than the historical fixed share."""
    share = resolve_gpu_memory_utilization(
        _sized_card(), 32768, "vllm-cuda", 8 * _GIB, None, _QWEN_7B_KV
    )
    assert share == GpuMemoryShare(_DEFAULT_GPU_MEMORY_UTILIZATION, "placement")


def _patch_nvidia(
    monkeypatch: pytest.MonkeyPatch, accelerator: AcceleratorMetrics
) -> None:
    import skulk.utils.info_gatherer.nvidia_gpu as nvidia_gpu
    import skulk.worker.runner.vllm.runner as vllm_runner

    monkeypatch.setattr(vllm_runner.sys, "platform", "linux")
    monkeypatch.setattr(vllm_runner, "_cuda_device_total", lambda: None)
    monkeypatch.setattr(nvidia_gpu, "load_nvml", lambda: object())

    def has_nvidia_gpu(_nvml: object) -> bool:
        return True

    def read(_nvml: object, **_: object) -> AcceleratorMetrics:
        return accelerator

    monkeypatch.setattr(nvidia_gpu, "has_nvidia_gpu", has_nvidia_gpu)
    monkeypatch.setattr(nvidia_gpu, "read_accelerator_metrics", read)


def test_device_total_prefers_the_cuda_visible_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA's own total is the denominator vLLM applies its share to."""
    import skulk.worker.runner.vllm.runner as vllm_runner

    monkeypatch.setattr(vllm_runner.sys, "platform", "linux")
    monkeypatch.setattr(vllm_runner, "_cuda_device_total", lambda: 79 * _GIB)
    assert _device_memory_total("vllm-cuda") == 79 * _GIB


class _FakeCudaDriver:
    """Scriptable CUDA driver entry points for ``_cuda_device_total``."""

    def __init__(self, total: int, failing: str | None = None) -> None:
        self.total = total
        self.failing = failing

    def cuInit(self, _flags: int) -> int:  # noqa: N802 - CUDA's own naming
        return 100 if self.failing == "init" else 0

    def cuDeviceGet(self, _device: object, _ordinal: int) -> int:  # noqa: N802
        return 101 if self.failing == "device" else 0

    def cuDeviceTotalMem_v2(self, total: Any, _device: object) -> int:  # noqa: N802
        if self.failing == "total":
            return 1
        total._obj.value = self.total
        return 0


def test_cuda_device_total_reads_the_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    import skulk.worker.runner.vllm.runner as vllm_runner

    def load(_name: str) -> _FakeCudaDriver:
        return _FakeCudaDriver(_GB10_TOTAL)

    monkeypatch.setattr(vllm_runner.ctypes, "CDLL", load)
    assert vllm_runner._cuda_device_total() == _GB10_TOTAL


@pytest.mark.parametrize("failing", ["init", "device", "total"])
def test_cuda_device_total_is_unknown_when_the_driver_fails(
    monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    import skulk.worker.runner.vllm.runner as vllm_runner

    def load(_name: str) -> _FakeCudaDriver:
        return _FakeCudaDriver(_GB10_TOTAL, failing)

    monkeypatch.setattr(vllm_runner.ctypes, "CDLL", load)
    assert vllm_runner._cuda_device_total() is None


def test_cuda_device_total_is_unknown_without_the_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import skulk.worker.runner.vllm.runner as vllm_runner

    def missing(_name: str) -> object:
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(vllm_runner.ctypes, "CDLL", missing)
    assert vllm_runner._cuda_device_total() is None


def test_device_total_reads_nvml_on_a_discrete_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_nvidia(
        monkeypatch,
        AcceleratorMetrics(
            vendor="nvidia",
            name="NVIDIA A100-SXM4-80GB",
            vram_total_bytes=80 * _GIB,
            compute_capability="8.0",
        ),
    )
    assert _device_memory_total("vllm-cuda") == 80 * _GIB


def test_device_total_uses_host_memory_on_a_gb10(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVML has no memory figure on a GB10; CUDA's total is the host's memory."""
    _patch_nvidia(
        monkeypatch,
        AcceleratorMetrics(
            vendor="nvidia", name="NVIDIA GB10", compute_capability="12.1"
        ),
    )
    import skulk.worker.runner.vllm.runner as vllm_runner

    monkeypatch.setattr(
        vllm_runner.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=_GB10_TOTAL),
    )
    assert _device_memory_total("vllm-cuda") == _GB10_TOTAL


_GB10 = AcceleratorMetrics(
    vendor="nvidia", name="NVIDIA GB10", compute_capability="12.1"
)


def test_a_gb10_starts_vllm_without_the_kernel_that_fails_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM picks its CUTLASS FP8 kernel on a GB10 and dies on the first call."""
    _patch_nvidia(monkeypatch, _GB10)
    base = {"PATH": "/usr/bin"}

    environment = vllm_server_env(base, "/venv/bin/vllm", "vllm-cuda")

    assert environment["VLLM_DISABLED_KERNELS"] == "CutlassFp8BlockScaledMMKernel"
    assert environment["PATH"].split(":") == ["/venv/bin", "/usr/bin"]
    assert base == {"PATH": "/usr/bin"}


@pytest.mark.parametrize("chosen", ["", "MarlinFP8ScaledMMLinearKernel"])
def test_an_operators_kernel_choice_is_kept_on_a_gb10(
    monkeypatch: pytest.MonkeyPatch, chosen: str
) -> None:
    _patch_nvidia(monkeypatch, _GB10)

    environment = vllm_server_env(
        {"VLLM_DISABLED_KERNELS": chosen}, "/venv/bin/vllm", "vllm-cuda"
    )

    assert environment["VLLM_DISABLED_KERNELS"] == chosen


@pytest.mark.parametrize(
    ("name", "capability", "backend"),
    [
        ("NVIDIA GeForce RTX 5090", "12.0", "vllm-cuda"),
        ("NVIDIA A100-SXM4-80GB", "8.0", "vllm-cuda"),
        ("NVIDIA GB10", "12.1", "vllm-rocm"),
    ],
)
def test_other_gpus_keep_every_kernel(
    monkeypatch: pytest.MonkeyPatch, name: str, capability: str, backend: str
) -> None:
    """The kernel works, and is faster, on the GPUs it was built for."""
    _patch_nvidia(
        monkeypatch,
        AcceleratorMetrics(
            vendor="nvidia", name=name, compute_capability=capability
        ),
    )

    assert "VLLM_DISABLED_KERNELS" not in vllm_server_env({}, "/v/vllm", backend)


def test_device_total_is_unknown_without_a_memory_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_nvidia(
        monkeypatch,
        AcceleratorMetrics(
            vendor="nvidia", name="NVIDIA H100", compute_capability="9.0"
        ),
    )
    assert _device_memory_total("vllm-cuda") is None


def test_max_concurrent_requests_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_MAX_CONCURRENT_REQUESTS_ENV, raising=False)
    assert _max_concurrent_requests() == _DEFAULT_MAX_CONCURRENT_REQUESTS


def test_max_concurrent_requests_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_MAX_CONCURRENT_REQUESTS_ENV, "8")
    assert _max_concurrent_requests() == 8


@pytest.mark.parametrize("raw", ["8", "+8", "32", "0", "-3", "nonsense"])
def test_vllm_dispatch_capacity_matches_advertised_policy(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    """The served sequence cap and the shared reservation use one effective value."""
    from skulk.shared.models.engine_memory_settings import (
        resolve_engine_memory_settings,
    )

    monkeypatch.setenv(_MAX_CONCURRENT_REQUESTS_ENV, raw)
    policy = resolve_engine_memory_settings({_MAX_CONCURRENT_REQUESTS_ENV: raw}, engine="vllm")
    assert _max_concurrent_requests() == policy.vllm_max_concurrent_requests


@pytest.mark.parametrize("bad", ["nonsense", "0", "-3", "1.5"])
def test_max_concurrent_requests_rejects_bad_values(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    # Unparseable or below-1 values fall back to the default rather than
    # disabling concurrency or crashing the pool at construction.
    monkeypatch.setenv(_MAX_CONCURRENT_REQUESTS_ENV, bad)
    assert _max_concurrent_requests() == _DEFAULT_MAX_CONCURRENT_REQUESTS


# --- concurrent dispatch --------------------------------------------------
#
# These exercise the runner's dispatch orchestration (in-flight counting, status
# transitions, terminal-status classification, stale-cancel recovery) with a fake
# ``_generate`` -- no server, no GPU. The live streaming path is validated on
# hardware. The runner is built with ``__new__`` so only the dispatch state is
# set up; ``update_status`` / ``send_task_status`` are stubbed to record calls
# (and keep ``current_status`` in sync) rather than construct wire events.


def _fake_task() -> Any:
    """A duck-typed stand-in for a TextGeneration (only ids are read here)."""
    return SimpleNamespace(task_id=TaskId(), command_id=CommandId())


def _gen_params() -> "TextGenerationTaskParams":
    """A minimal valid TextGenerationTaskParams for main-loop tests."""
    from skulk.shared.types.common import ModelId

    return TextGenerationTaskParams(model=ModelId("m"), input=[])


def _bare_runner(max_concurrency: int = 4) -> Any:
    runner: Any = VllmRunner.__new__(VllmRunner)
    # The concurrent-dispatch state (locks, in-flight counter, permit semaphore,
    # thread-name prefix) is owned by ServedConcurrentDispatch; initialize it the
    # same way the real __init__ does so these tests drive the shared loop.
    runner._init_concurrent_dispatch(max_concurrency, "vllm-gen")
    runner.cancelled_tasks = set()
    runner.seen = set()
    runner.current_status = RunnerReady()
    runner.status_updates = []
    runner.task_statuses = []

    def _record_status(status: Any) -> None:
        runner.status_updates.append(status)
        runner.current_status = status

    def _record_task_status(task: Any, status: Any) -> None:
        runner.task_statuses.append((task.task_id, status))

    runner.update_status = _record_status
    runner.send_task_status = _record_task_status
    return runner


def test_dispatch_runs_generations_concurrently() -> None:
    runner = _bare_runner(max_concurrency=4)
    started = threading.Semaphore(0)
    release = threading.Event()

    def fake_generate(_task: Any) -> None:
        started.release()  # signal this generation has started
        release.wait(5)  # hold it open until the test releases all at once

    runner._generate = fake_generate
    tasks = [_fake_task() for _ in range(3)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for task in tasks:
            # Must return immediately: dispatch is non-blocking so the loop can
            # keep receiving while prior generations stream.
            runner._dispatch_generation(task, pool)
        # All three run at once (proving they are not serialized).
        for _ in range(3):
            assert started.acquire(timeout=5)
        assert runner._inflight_count() == 3
        assert isinstance(runner.current_status, RunnerRunning)
        release.set()
        pool.shutdown(wait=True)

    # Done-callbacks (terminal status + inflight decrement) run on the worker
    # threads as their futures resolve; all have run by the time shutdown returns.
    assert runner._inflight_count() == 0
    assert isinstance(runner.current_status, RunnerReady)
    running = [s for _, s in runner.task_statuses if s is TaskStatus.Running]
    complete = [s for _, s in runner.task_statuses if s is TaskStatus.Complete]
    assert len(running) == 3
    assert len(complete) == 3


def test_finish_generation_marks_cancelled_and_returns_ready() -> None:
    runner = _bare_runner()
    runner._inflight = 1
    runner.current_status = RunnerRunning()
    task = _fake_task()
    runner.cancelled_tasks.add(task.task_id)
    future: Future[None] = Future()
    future.set_result(None)

    runner._finish_generation(task, future)

    assert (task.task_id, TaskStatus.Cancelled) in runner.task_statuses
    assert runner._inflight == 0
    assert isinstance(runner.current_status, RunnerReady)


def test_finish_generation_cancel_all_marks_cancelled() -> None:
    runner = _bare_runner()
    runner._inflight = 1
    runner.current_status = RunnerRunning()
    runner.cancelled_tasks.add(CANCEL_ALL_TASKS)
    task = _fake_task()
    future: Future[None] = Future()
    future.set_result(None)

    runner._finish_generation(task, future)

    assert (task.task_id, TaskStatus.Cancelled) in runner.task_statuses


def test_idle_admission_clears_stale_cancel_all_before_dispatch() -> None:
    # A lingering cluster-wide cancel must not kill a fresh request admitted when
    # nothing else is in flight.
    runner = _bare_runner()
    runner.cancelled_tasks.add(CANCEL_ALL_TASKS)
    release = threading.Event()

    def fake_generate(_task: Any) -> None:
        release.wait(5)

    runner._generate = fake_generate
    task = _fake_task()

    with ThreadPoolExecutor(max_workers=1) as pool:
        runner._clear_stale_cancel_all_if_idle()
        runner._dispatch_generation(task, pool)
        assert CANCEL_ALL_TASKS not in runner.cancelled_tasks
        release.set()
        pool.shutdown(wait=True)

    assert (task.task_id, TaskStatus.Complete) in runner.task_statuses


def test_note_generation_status_transitions() -> None:
    runner = _bare_runner()
    assert isinstance(runner.current_status, RunnerReady)

    runner._note_generation_started()
    assert runner._inflight == 1
    assert isinstance(runner.current_status, RunnerRunning)

    # A second concurrent generation does not re-flip status.
    runner._note_generation_started()
    assert runner._inflight == 2
    assert isinstance(runner.current_status, RunnerRunning)

    # Only the LAST one to drain returns the runner to Ready.
    runner._note_generation_finished()
    assert isinstance(runner.current_status, RunnerRunning)
    runner._note_generation_finished()
    assert runner._inflight == 0
    assert isinstance(runner.current_status, RunnerReady)


def test_inflight_never_goes_negative() -> None:
    # Defensive: an extra finish (double done-callback) must not drive the count
    # below zero or spuriously toggle status.
    runner = _bare_runner()
    runner._note_generation_finished()
    assert runner._inflight == 0
    assert isinstance(runner.current_status, RunnerReady)


def test_main_broadcasts_ready_after_load_model() -> None:
    # Regression: the concurrent main() must re-broadcast the runner status after
    # a lifecycle task, because _load_model sets current_status = RunnerReady() by
    # DIRECT ASSIGNMENT (no event). Without the broadcast the runner loads but
    # never announces Ready, so the worker never dispatches a generation to it.
    # (Caught live: a probe saw statuses stop at [Idle, Loading] though the server
    # loaded fine.)
    #
    # ORDER is also load-bearing and asserted here: RunnerSupervisor._forward_events
    # asserts the runner is in an active state (Loading/Running/...) when a terminal
    # task status arrives, so the LoadModel Complete must precede the RunnerReady
    # broadcast (Loading -> Complete -> Ready), not follow it. This drives the real
    # main() loop over genuine mp channels.
    from skulk.shared.types.events import (
        Event,
        RunnerStatusUpdated,
        TaskStatusUpdated,
    )
    from skulk.shared.types.tasks import LoadModel, Shutdown, Task, TaskStatus
    from skulk.shared.types.worker.instances import InstanceId
    from skulk.shared.types.worker.runners import RunnerId, RunnerIdle
    from skulk.utils.channels import mp_channel

    runner: Any = VllmRunner.__new__(VllmRunner)
    runner._init_concurrent_dispatch(2, "vllm-gen")
    runner.cancelled_tasks = set()
    runner.seen = set()
    runner.runner_id = RunnerId("vllm-test")
    runner.current_status = RunnerIdle()

    evt_s, evt_r = mp_channel[Event]()
    task_s, task_r = mp_channel[Task]()
    _cancel_s, cancel_r = mp_channel[TaskId]()
    runner.event_sender = evt_s
    runner.task_receiver = task_r
    runner.cancel_receiver = cancel_r

    # Fakes for the lifecycle path: no real vllm serve. _load_model mimics the
    # real one's direct assignment (the exact behavior that made the bug latent).
    def fake_load(_task: Any) -> None:
        runner.current_status = RunnerReady()

    runner._load_model = fake_load
    runner._teardown_server = lambda: None
    runner._ensure_server_alive = lambda: None

    thread = threading.Thread(target=runner.main, daemon=True)
    thread.start()
    try:
        iid = InstanceId("probe-inst")
        task_s.send(LoadModel(instance_id=iid))
        load_complete_at: int | None = None
        ready_at: int | None = None
        seq = 0
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and ready_at is None:
            try:
                event = evt_r.receive_timeout(0.5)
            except Exception:
                continue
            seq += 1
            if (
                isinstance(event, TaskStatusUpdated)
                and event.task_status is TaskStatus.Complete
                and load_complete_at is None
            ):
                load_complete_at = seq
            if isinstance(event, RunnerStatusUpdated) and isinstance(
                event.runner_status, RunnerReady
            ):
                ready_at = seq
        assert ready_at is not None, "runner never broadcast RunnerReady after LoadModel"
        assert load_complete_at is not None, "LoadModel never reported Complete"
        # Ready must come AFTER the terminal Complete (the supervisor assertion).
        assert load_complete_at < ready_at, (
            "RunnerReady was broadcast before the LoadModel Complete; the supervisor "
            "asserts an active runner state on terminal task status"
        )
    finally:
        task_s.send(
            Shutdown(instance_id=InstanceId("probe-inst"), runner_id=runner.runner_id)
        )
        thread.join(timeout=5)


def test_main_backpressure_caps_submitted_generations() -> None:
    # The dispatch loop must not submit an unbounded backlog into the pool's queue:
    # with max_concurrency=2 and 4 generations forwarded at once, only 2 run
    # concurrently; the loop blocks on _dispatch_permits before dispatching the
    # 3rd/4th until a slot frees (backpressure). Drives the real main() loop.
    from skulk.shared.types.events import Event
    from skulk.shared.types.tasks import LoadModel, Shutdown, Task
    from skulk.shared.types.worker.instances import InstanceId
    from skulk.shared.types.worker.runners import RunnerId, RunnerIdle
    from skulk.utils.channels import mp_channel

    runner: Any = VllmRunner.__new__(VllmRunner)
    runner._init_concurrent_dispatch(2, "vllm-gen")
    runner.cancelled_tasks = set()
    runner.seen = set()
    runner.runner_id = RunnerId("vllm-bp")
    runner.current_status = RunnerIdle()

    evt_s, _evt_r = mp_channel[Event]()
    task_s, task_r = mp_channel[Task]()
    _cancel_s, cancel_r = mp_channel[TaskId]()
    runner.event_sender = evt_s
    runner.task_receiver = task_r
    runner.cancel_receiver = cancel_r

    started = threading.Semaphore(0)
    release = threading.Event()
    peak_lock = threading.Lock()
    peak_inflight = 0

    def fake_load(_task: Any) -> None:
        runner.current_status = RunnerReady()

    def fake_generate(_task: Any) -> None:
        nonlocal peak_inflight
        started.release()
        with peak_lock:
            peak_inflight = max(peak_inflight, runner._inflight_count())
        release.wait(5)

    runner._load_model = fake_load
    runner._generate = fake_generate
    runner._teardown_server = lambda: None
    runner._ensure_server_alive = lambda: None

    thread = threading.Thread(target=runner.main, daemon=True)
    thread.start()
    try:
        iid = InstanceId("bp-inst")
        task_s.send(LoadModel(instance_id=iid))
        # Forward 4 generations at once.
        for _ in range(4):
            task_s.send(
                TextGeneration(command_id=CommandId(), task_params=_gen_params(), instance_id=iid)
            )
        # Exactly 2 should start; a 3rd must NOT start while the first 2 are held.
        assert started.acquire(timeout=5)
        assert started.acquire(timeout=5)
        assert not started.acquire(timeout=1), "a 3rd generation ran despite the 2-permit cap"
        assert runner._inflight_count() == 2
        # Release: the remaining 2 now run as slots free.
        release.set()
        assert started.acquire(timeout=5)
        assert started.acquire(timeout=5)
        assert peak_inflight == 2, f"in-flight exceeded the cap: peak={peak_inflight}"
    finally:
        release.set()
        task_s.send(Shutdown(instance_id=InstanceId("bp-inst"), runner_id=runner.runner_id))
        thread.join(timeout=5)


def test_build_vllm_serve_args_speculative_config() -> None:
    # Card-declared MTP speculation maps to vLLM's --speculative-config JSON
    # (probe-validated shape: {"method": "mtp", "num_speculative_tokens": 2}).
    args = _serve_args(spec_method="mtp", spec_num_tokens=2)
    payload = args[args.index("--speculative-config") + 1]
    import json as _json

    assert _json.loads(payload) == {"method": "mtp", "num_speculative_tokens": 2}
    # Method without an explicit depth uses vLLM's default: no key emitted.
    args = _serve_args(spec_method="mtp")
    payload = args[args.index("--speculative-config") + 1]
    assert _json.loads(payload) == {"method": "mtp"}
    # No method: the flag must be absent entirely.
    assert "--speculative-config" not in _serve_args()
    # Draft-model methods (dflash) name the separate speculator repo in the
    # config's "model" key (vendor-published shape for the Laguna cards).
    args = _serve_args(
        spec_method="dflash",
        spec_num_tokens=15,
        spec_draft_repo="poolside/Laguna-XS-2.1-DFlash-FP8",
        spec_draft_revision="a" * 40,
    )
    payload = args[args.index("--speculative-config") + 1]
    assert _json.loads(payload) == {
        "method": "dflash",
        "num_speculative_tokens": 15,
        "model": "poolside/Laguna-XS-2.1-DFlash-FP8",
        "revision": "a" * 40,
    }
    # Deep depths must raise the scheduler's batched-token budget against the
    # pinned sequence cap: a DFlash sequence costs 1 + depth slots per decode
    # step, so batched >= seqs * (1 + depth), and the batched default is
    # vLLM-version- and hardware-band-dependent if left unpinned (0.25.1's
    # effective 2048/256 failed engine init at depth 15 with
    # "max_num_scheduled_tokens is set to -1536"). 8192 is the
    # fresh-box-validated floor for the Laguna depth-15 card.
    assert args[args.index("--max-num-batched-tokens") + 1] == "8192"
    assert args[args.index("--max-num-seqs") + 1] == "32"
    # Shallow MTP depths keep vLLM's batched default (the exact shape the
    # #649 cards validated under); the sequence cap is pinned regardless.
    shallow = _serve_args(spec_method="mtp", spec_num_tokens=2)
    assert "--max-num-batched-tokens" not in shallow
    assert shallow[shallow.index("--max-num-seqs") + 1] == "32"
    # A larger admission bound scales the budget linearly past the floor
    # (2048 + 256 * 30 = 9728 at depth 31) rather than re-hitting the wall.
    deep = _serve_args(
        max_num_seqs=256,
        spec_method="dflash",
        spec_num_tokens=31,
        spec_draft_repo="poolside/Laguna-XS-2.1-DFlash-FP8",
    )
    assert deep[deep.index("--max-num-batched-tokens") + 1] == "9728"
    assert deep[deep.index("--max-num-seqs") + 1] == "256"


def test_max_num_seqs_is_always_the_admission_bound() -> None:
    """vLLM 0.31 refuses to start a hybrid (Mamba-cache) model when
    --max-num-seqs exceeds its Mamba cache blocks, one per decode sequence;
    Qwen3.6-27B-FP8 had 161 blocks at its placement share against vLLM's
    default 256. The runner never admits more than its own bound, so the
    flag must always carry that bound, with or without speculation."""
    for bound in (1, 8, 32, 200):
        for spec in ({}, {"spec_method": "mtp", "spec_num_tokens": 2}):
            args = _serve_args(max_num_seqs=bound, **spec)
            assert args.count("--max-num-seqs") == 1
            assert args[args.index("--max-num-seqs") + 1] == str(bound)


def test_deep_speculation_budget_covers_every_admitted_sequence() -> None:
    # The invariant the budget exists for, across bounds and depths,
    # including bounds large enough that the linear term alone would fall
    # short (2048 + seqs * (depth - 1) < seqs * (1 + depth) once seqs > 1024).
    for bound in (1, 32, 256, 1024, 1500):
        for depth in (8, 15, 31, 64):
            args = _serve_args(
                max_num_seqs=bound,
                spec_method="dflash",
                spec_num_tokens=depth,
                spec_draft_repo="poolside/Laguna-XS-2.1-DFlash-FP8",
            )
            batched = int(args[args.index("--max-num-batched-tokens") + 1])
            assert batched >= bound * (1 + depth)
            assert batched >= 8192


def test_vllm_max_model_len_constant_shared_with_placement() -> None:
    # The cap lives at the placement stamp (memory_estimate.VLLM_MAX_MODEL_LEN)
    # and the runner min()s against the SAME constant as defense in depth, so
    # admission and the served window cannot disagree (PR #649 review).
    from skulk.shared.models.memory_estimate import VLLM_MAX_MODEL_LEN

    assert VLLM_MAX_MODEL_LEN == 32768


def test_tool_call_finish_surfaces_forced_choice_stop() -> None:
    # With a named tool_choice, vLLM reports the forced call under
    # finish_reason "stop" (OpenAI semantics); gating on "tool_calls" alone
    # returned an empty stop chunk to the caller (observed live on 0.28.0).
    from skulk.worker.runner.vllm.runner import tool_call_finish_surfaces

    assert tool_call_finish_surfaces("stop")
    assert tool_call_finish_surfaces("tool_calls")
    assert tool_call_finish_surfaces(None)
    # A call cut short has incomplete arguments and must not surface.
    assert not tool_call_finish_surfaces("length")
    assert not tool_call_finish_surfaces("content_filter")


def _retry_runner(health_outcomes: list[Exception | None]) -> tuple[Any, list[int], list[int]]:
    """Build a runner whose spawn/health pair is scripted, tracking both calls."""
    runner: Any = VllmRunner.__new__(VllmRunner)
    spawns: list[int] = []
    teardowns: list[int] = []
    remaining = list(health_outcomes)

    def fake_spawn(_model_dir: Path, _served: str, _n_ctx: int) -> None:
        spawns.append(len(spawns) + 1)

    def fake_health() -> None:
        outcome = remaining.pop(0)
        if outcome is not None:
            raise outcome

    def fake_teardown() -> None:
        teardowns.append(len(teardowns) + 1)

    runner._spawn_server = fake_spawn
    runner._await_health = fake_health
    runner._teardown_server = fake_teardown
    return runner, spawns, teardowns


def test_lost_port_race_retries_with_a_fresh_port() -> None:
    """A bind-time EADDRINUSE is transient and must not fail the placement.

    _pick_port proves a port free, then vllm serve binds it seconds later; in
    that window the kernel can hand the same ephemeral port to an outbound
    connection on a busy node. Retrying picks a new port.
    """
    collision = RuntimeError(
        "vllm serve exited during startup (code 1); log tail:\n"
        "OSError: [Errno 98] Address already in use"
    )
    runner, spawns, teardowns = _retry_runner([collision, None])

    runner._spawn_server_with_port_retry(Path("/models/m"), "org/m", 8192)

    assert len(spawns) == 2
    # The failed attempt is reclaimed before rebinding so no handles leak.
    assert len(teardowns) == 1


def test_port_race_retries_are_bounded() -> None:
    collision = RuntimeError(
        "vllm serve exited during startup (code 1); log tail:\n"
        "OSError: [Errno 98] Address already in use"
    )
    runner, spawns, _ = _retry_runner([collision, collision, collision])

    with pytest.raises(RuntimeError, match="Address already in use"):
        runner._spawn_server_with_port_retry(Path("/models/m"), "org/m", 8192)

    assert len(spawns) == 3


def test_other_startup_failures_are_not_retried() -> None:
    """A real fault must fail fast rather than burn attempts.

    A CUDA OOM, a missing weight shard, or a bad flag will fail identically on
    a fresh port, so retrying only delays the operator's error by minutes.
    """
    fault = RuntimeError(
        "vllm serve exited during startup (code 1); log tail:\n"
        "torch.AcceleratorError: CUDA error: out of memory"
    )
    runner, spawns, _ = _retry_runner([fault])

    with pytest.raises(RuntimeError, match="out of memory"):
        runner._spawn_server_with_port_retry(Path("/models/m"), "org/m", 8192)

    assert len(spawns) == 1


@pytest.mark.parametrize("own_format", [False, True])
def test_a_base_model_is_launched_with_the_plain_chat_format(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, own_format: bool
) -> None:
    """The real launch path reads the model's files and picks the format."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "mistral"}')
    (model_dir / "tokenizer_config.json").write_text(
        '{"chat_template": "{{ messages }}"}' if own_format else "{}"
    )
    binary = tmp_path / "vllm"
    binary.write_text("")
    binary.chmod(0o755)
    launched: list[list[str]] = []

    def resolve(*_args: object) -> str:
        return str(binary)

    def share(_model_dir: Path, _n_ctx: int) -> float:
        return 0.5

    def launch(args: list[str], **_kwargs: object) -> SimpleNamespace:
        launched.append(args)
        return SimpleNamespace()

    monkeypatch.setattr(
        "skulk.provisioning.vllm_runtime.resolve_vllm_runtime", resolve
    )
    monkeypatch.setattr("subprocess.Popen", launch)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    runner: Any = VllmRunner.__new__(VllmRunner)
    runner.runner_id = "r"
    runner._admission_bound = 32
    runner._pick_port = lambda: 51234
    runner._gpu_memory_share = share
    runner.shard_metadata = SimpleNamespace(
        resolved_backend="vllm-cuda",
        resolved_engine_build=None,
        memory_settings=None,
        model_card=ModelCard(
            model_id=ModelId("org/base"),
            storage_size=Memory.from_mb(100),
            n_layers=2,
            hidden_size=64,
            supports_tensor=False,
            tasks=[ModelTask.TextGeneration],
        ),
    )

    runner._spawn_server(model_dir, "org/base", 8192)
    runner.server_log.close()

    assert runner._plain_chat is not own_format
    assert ("--chat-template" in launched[0]) is not own_format
    if not own_format:
        template = launched[0][launched[0].index("--chat-template") + 1]
        assert template == PLAIN_CHAT_TEMPLATE
