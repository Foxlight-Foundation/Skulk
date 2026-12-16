"""Serving settings shared by node advertisement, admission and process launch."""

from collections.abc import Mapping
from typing import Final, Literal, final

from pydantic import Field

from skulk.utils.pydantic_ext import FrozenModel

LLAMA_SERVER_DEFAULT_PARALLEL: Final = 16
LLAMA_SERVER_DEFAULT_DRAFT_DEPTH: Final = 3

LlamaServerKvCacheType = Literal["f16", "q8_0", "q4_0"]
LLAMA_SERVER_KV_CACHE_TYPES: Final[tuple[LlamaServerKvCacheType, ...]] = (
    "f16",
    "q8_0",
    "q4_0",
)
LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE: Final[LlamaServerKvCacheType] = "f16"
LLAMA_SERVER_KV_CACHE_TYPE_ENV: Final = "SKULK_LLAMA_SERVER_KV_CACHE_TYPE"


def _is_default_kv_cache_type(value: object) -> bool:
    return value == LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE


def llama_server_kv_scale(
    fp16_bytes: int, kv_cache_type: LlamaServerKvCacheType
) -> int:
    """Scale FP16 attention KV bytes to the configured llama.cpp cache quant.

    GGML Q8_0 packs 32 elements into 34 bytes (32 int8 + 2B fp16 scale) vs 64B
    for FP16 (46.9% reduction). Q4_0 packs 32 elements into 18 bytes (16B int4
    + 2B fp16 scale) vs 64B for FP16 (71.9% reduction). Rounded up so placement
    and load-guard never underestimate.
    """
    if fp16_bytes <= 0 or kv_cache_type == "f16":
        return fp16_bytes
    if kv_cache_type == "q8_0":
        return (fp16_bytes * 34 + 63) // 64
    return (fp16_bytes * 18 + 63) // 64


@final
class LlamaServerSettings(FrozenModel):
    """Node settings that change llama-server's persistent cache allocation."""

    parallel_slots: int = Field(
        default=LLAMA_SERVER_DEFAULT_PARALLEL,
        gt=0,
        description="Operator-selected concurrent slots before model-specific limits.",
    )
    speculation_enabled: bool = Field(
        default=True,
        description="Whether the node permits the model card's speculative mode.",
    )
    kv_cache_type: LlamaServerKvCacheType = Field(
        default=LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE,
        exclude_if=_is_default_kv_cache_type,
        description="GGML KV-cache quantization type for K and V tensors; omitted on the wire at default f16.",
    )

    def effective_slots(self, *, speculative_vision: bool) -> int:
        """Apply the existing serial limit only to speculative vision serving."""
        return (
            1
            if speculative_vision and self.speculation_enabled
            else self.parallel_slots
        )


def resolve_llama_server_settings(
    environment: Mapping[str, str],
) -> LlamaServerSettings:
    """Resolve existing environment controls without changing their defaults.

    Invalid slot or KV-type declarations retain the runner's historical
    defaults. The runner remains responsible for warning the operator about
    such declarations.
    """
    try:
        slots = int(environment.get("SKULK_LLAMA_SERVER_PARALLEL", "").strip())
    except ValueError:
        slots = LLAMA_SERVER_DEFAULT_PARALLEL
    if slots < 1:
        slots = LLAMA_SERVER_DEFAULT_PARALLEL
    disabled = environment.get("SKULK_LLAMA_SERVER_FORCE_NO_SPEC", "").strip().lower()
    raw_kv = environment.get(LLAMA_SERVER_KV_CACHE_TYPE_ENV, "").strip().lower()
    kv_cache_type: LlamaServerKvCacheType = LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE
    for candidate in LLAMA_SERVER_KV_CACHE_TYPES:
        if candidate == raw_kv:
            kv_cache_type = candidate
            break
    return LlamaServerSettings(
        parallel_slots=slots,
        speculation_enabled=disabled not in ("1", "true", "yes", "on"),
        kv_cache_type=kv_cache_type,
    )
