# pyright: reportPrivateUsage=false
"""Tests for per-backend KV cache quantization (llama-server & vLLM)."""

from pathlib import Path

import pytest

from skulk.shared.models.engine_memory_settings import (
    EngineMemorySettings,
    resolve_engine_memory_settings,
    vllm_kv_scale,
)
from skulk.shared.models.gguf_memory import GgufCacheGeometry
from skulk.shared.models.llama_server_settings import (
    LlamaServerSettings,
    llama_server_kv_scale,
    resolve_llama_server_settings,
)
from skulk.shared.models.memory_estimate import (
    estimate_kv_cache_bytes,
    estimate_shard_footprint,
    per_token_kv_bytes,
)
from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.types.common import ModelId
from skulk.shared.types.memory import Memory
from skulk.worker.runner.llama_server.runner import (
    _kv_cache_server_args,
    _llama_server_kv_cache_type,
)
from skulk.worker.runner.vllm.runner import (
    build_vllm_serve_args,
    resolve_gpu_memory_utilization,
)


def _card(*, with_geometry: bool = False) -> ModelCard:
    return ModelCard(
        model_id=ModelId("local/test-model"),
        storage_size=Memory.from_gb(8),
        n_layers=32,
        hidden_size=4096,
        num_key_value_heads=8,
        attention_head_dim=128,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        gguf_file="test.gguf" if with_geometry else None,
        gguf_cache_geometry=(
            GgufCacheGeometry(
                attention_layers=8,
                recurrent_layers=24,
                nextn_layers=0,
                key_width=1024,
                value_width=1024,
                convolution_width=256,
                recurrent_width=512,
            )
            if with_geometry
            else None
        ),
    )


def test_llama_server_settings_wire_compat_at_default() -> None:
    """Default f16 kv_cache_type must be omitted on the wire for rolling upgrades."""
    default = LlamaServerSettings()
    assert default.kv_cache_type == "f16"
    dumped = default.model_dump(mode="json")
    assert "kv_cache_type" not in dumped

    q8 = LlamaServerSettings(kv_cache_type="q8_0")
    q8_dumped = q8.model_dump(mode="json")
    assert q8_dumped["kv_cache_type"] == "q8_0"
    assert LlamaServerSettings.model_validate(q8_dumped) == q8


def test_resolve_llama_server_kv_cache_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert resolve_llama_server_settings({}).kv_cache_type == "f16"
    assert (
        resolve_llama_server_settings(
            {"SKULK_LLAMA_SERVER_KV_CACHE_TYPE": "Q8_0"}
        ).kv_cache_type
        == "q8_0"
    )
    assert (
        resolve_llama_server_settings(
            {"SKULK_LLAMA_SERVER_KV_CACHE_TYPE": "q4_0"}
        ).kv_cache_type
        == "q4_0"
    )
    assert (
        resolve_llama_server_settings(
            {"SKULK_LLAMA_SERVER_KV_CACHE_TYPE": "invalid"}
        ).kv_cache_type
        == "f16"
    )

    monkeypatch.setenv("SKULK_LLAMA_SERVER_KV_CACHE_TYPE", "q8_0")
    assert _llama_server_kv_cache_type() == "q8_0"
    monkeypatch.setenv("SKULK_LLAMA_SERVER_KV_CACHE_TYPE", "bogus")
    assert _llama_server_kv_cache_type() == "f16"


def test_llama_server_kv_args_enable_flash_attn_for_quantized_kv() -> None:
    assert _kv_cache_server_args("f16") == [
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
    ]
    assert _kv_cache_server_args("q8_0") == [
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--flash-attn",
        "on",
    ]
    assert _kv_cache_server_args("q4_0") == [
        "--cache-type-k",
        "q4_0",
        "--cache-type-v",
        "q4_0",
        "--flash-attn",
        "on",
    ]


@pytest.mark.parametrize("with_geometry", [False, True])
def test_llama_server_kv_quantization_scales_memory_estimate(
    with_geometry: bool,
) -> None:
    card = _card(with_geometry=with_geometry)
    f16_per_tok = per_token_kv_bytes(
        card,
        resolved_backend="llama_server-cuda",
        llama_server_settings=LlamaServerSettings(kv_cache_type="f16"),
    )
    q8_per_tok = per_token_kv_bytes(
        card,
        resolved_backend="llama_server-cuda",
        llama_server_settings=LlamaServerSettings(kv_cache_type="q8_0"),
    )
    q4_per_tok = per_token_kv_bytes(
        card,
        resolved_backend="llama_server-cuda",
        llama_server_settings=LlamaServerSettings(kv_cache_type="q4_0"),
    )

    assert q8_per_tok == llama_server_kv_scale(f16_per_tok, "q8_0")
    assert q4_per_tok == llama_server_kv_scale(f16_per_tok, "q4_0")
    assert q4_per_tok < q8_per_tok < f16_per_tok

    # Non-llama_server lanes must NOT be discounted by llama_server_settings.
    assert (
        per_token_kv_bytes(
            card,
            resolved_backend="llama_cpp-cuda",
            llama_server_settings=LlamaServerSettings(kv_cache_type="q4_0"),
        )
        == f16_per_tok
    )

    # Placement footprint and KV estimate shrink by ~46.9% under q8_0.
    f16_kv = estimate_kv_cache_bytes(
        card,
        card.n_layers,
        32768,
        resolved_backend="llama_server-cuda",
        llama_server_settings=LlamaServerSettings(kv_cache_type="f16"),
    )
    q8_kv = estimate_kv_cache_bytes(
        card,
        card.n_layers,
        32768,
        resolved_backend="llama_server-cuda",
        llama_server_settings=LlamaServerSettings(kv_cache_type="q8_0"),
    )
    assert q8_kv.in_bytes < int(f16_kv.in_bytes * 0.55)

    f16_fp = estimate_shard_footprint(
        card,
        1.0,
        context_budget=32768,
        resolved_backend="llama_server-cuda",
        llama_server_settings=LlamaServerSettings(kv_cache_type="f16"),
    )
    q8_fp = estimate_shard_footprint(
        card,
        1.0,
        context_budget=32768,
        resolved_backend="llama_server-cuda",
        llama_server_settings=LlamaServerSettings(kv_cache_type="q8_0"),
    )
    assert q8_fp.in_bytes < f16_fp.in_bytes


def test_vllm_fp8_kv_cache_wire_compat_and_scaling() -> None:
    default = EngineMemorySettings()
    assert default.vllm_kv_cache_dtype == "auto"
    assert "vllm_kv_cache_dtype" not in default.model_dump(mode="json")

    fp8 = resolve_engine_memory_settings(
        {"SKULK_VLLM_KV_CACHE_DTYPE": "fp8"}, engine="vllm"
    )
    assert fp8.vllm_kv_cache_dtype == "fp8"
    assert fp8.model_dump(mode="json")["vllm_kv_cache_dtype"] == "fp8"
    assert (
        resolve_engine_memory_settings(
            {"SKULK_VLLM_KV_CACHE_DTYPE": "bogus"}, engine="vllm"
        ).vllm_kv_cache_dtype
        == "auto"
    )

    card = _card(with_geometry=False)
    auto_tok = per_token_kv_bytes(
        card, resolved_backend="vllm-cuda", memory_settings=default
    )
    fp8_tok = per_token_kv_bytes(
        card, resolved_backend="vllm-cuda", memory_settings=fp8
    )
    assert fp8_tok == vllm_kv_scale(auto_tok, "fp8") == auto_tok // 2

    # MLX and pluggable engines are unaffected by vllm_kv_cache_dtype.
    assert (
        per_token_kv_bytes(card, resolved_backend="mlx-metal", memory_settings=fp8)
        == auto_tok
    )

    # vLLM serve args & gpu_memory_utilization honor fp8.
    args = build_vllm_serve_args(
        "vllm",
        Path("/tmp/model"),
        "local/test-model",
        "127.0.0.1",
        8000,
        32768,
        0.5,
        False,
        16,
        kv_cache_dtype="fp8",
    )
    assert args[args.index("--kv-cache-dtype") + 1] == "fp8"

    auto_share = resolve_gpu_memory_utilization(
        card,
        32768,
        "vllm-cuda",
        32 * 1024**3,
        None,
        auto_tok,
        memory_settings=default,
    )
    fp8_share = resolve_gpu_memory_utilization(
        card,
        32768,
        "vllm-cuda",
        32 * 1024**3,
        None,
        auto_tok,
        memory_settings=fp8,
    )
    assert fp8_share.fraction < auto_share.fraction
