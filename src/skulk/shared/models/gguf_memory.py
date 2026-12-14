"""Artifact-derived cache geometry for llama.cpp memory admission.

Geometry describes tensors, not a measured total or a model-name heuristic.
Engine configuration supplies slot count and recurrent rollback depth separately.
The Qwen3.5 mapping follows llama.cpp b11669's qwen35 loader, hparams and
recurrent-memory implementation, re-verified against b10753 when the pin
advanced (identical state widths, FP32 state types and rollback rows). The
Qwen 4 mapping follows llama.cpp b12977's qwen4exp loader and its indexed
hybrid memory, the first build that loads the architecture. Other recurrent
architectures need their own verified mapping before they can use this
estimate.
"""

from collections.abc import Mapping, Sequence
from typing import Self, final

from pydantic import Field, model_validator

from skulk.utils.pydantic_ext import FrozenModel


def _is_zero(value: object) -> bool:
    return value == 0


@final
class GgufCacheGeometry(FrozenModel):
    """Fixed recurrent state and per-token attention dimensions of one artifact."""

    attention_layers: int = Field(ge=0, description="Target full-attention layers.")
    recurrent_layers: int = Field(ge=0, description="Target recurrent layers.")
    nextn_layers: int = Field(
        ge=0,
        description=(
            "MTP attention layers, embedded in the artifact or carried by its "
            "served draft file."
        ),
    )
    key_width: int = Field(gt=0, description="Key elements per token per layer.")
    value_width: int = Field(gt=0, description="Value elements per token per layer.")
    convolution_width: int = Field(
        ge=0, description="Convolution-state elements per recurrent layer and row."
    )
    recurrent_width: int = Field(
        ge=0, description="Recurrent-state elements per recurrent layer and row."
    )
    extra_state_width: int = Field(
        default=0,
        ge=0,
        # A card's authorization digest binds its serialized form; leaving the
        # field out while it is zero keeps the identity of every geometry
        # written before the field existed.
        exclude_if=_is_zero,
        description=(
            "Recurrent-state elements per row that belong to the model rather "
            "than to each recurrent layer, such as Qwen 4's n-gram embedding "
            "history."
        ),
    )

    @model_validator(mode="after")
    def validate_recurrent_state(self) -> Self:
        """Reject incomplete geometry instead of treating an unknown cost as zero."""
        if self.attention_layers + self.recurrent_layers <= 0:
            raise ValueError("cache geometry requires target layers")
        if self.recurrent_layers > 0 and self.recurrent_width <= 0:
            raise ValueError("recurrent layers require their state width")
        if self.recurrent_layers == 0 and (
            self.convolution_width or self.recurrent_width or self.extra_state_width
        ):
            raise ValueError("recurrent state requires recurrent layers")
        return self

    def recurrent_bytes(self, *, parallel_slots: int, rollback_depth: int) -> int:
        """Return FP32 recurrent buffers, including each slot's rollback rows.

        llama.cpp allocates both state tensors as FP32, independent of weight
        quantization or attention-cache dtype. Rollback copies multiply rows;
        they do not duplicate the model's weights or all attention caches.

        From b12977 llama.cpp keeps a single state row and replays the pending
        inputs for the Qwen3.5 and Qwen 4 layouts when rollback is on, which
        allocates less than one full row per rollback step. This figure stays
        an upper bound there and is exact without rollback.
        """
        if parallel_slots < 1 or rollback_depth < 0:
            raise ValueError("invalid recurrent cache configuration")
        return (
            (
                (self.convolution_width + self.recurrent_width)
                * self.recurrent_layers
                + self.extra_state_width
            )
            * 4
            * parallel_slots
            * (1 + rollback_depth)
        )

    def attention_bytes_per_token(self, *, embedded_mtp: bool) -> int:
        """Return FP16 K/V bytes for target and, when enabled, the MTP layers.

        The MTP context owns only the NextN layers' attention cache, whether
        those layers sit in the artifact or in its separate draft file. Its
        full context window is charged once, not per slot.
        """
        layers = self.attention_layers + (self.nextn_layers if embedded_mtp else 0)
        return layers * (self.key_width + self.value_width) * 2


def qwen35_cache_geometry(
    architecture: str,
    metadata: Mapping[str, int],
    *,
    has_recurrent_layer_override: bool = False,
) -> GgufCacheGeometry | None:
    """Resolve scalar Qwen3.5 GGUF dimensions, or return unknown for other layouts.

    Keys are architecture-relative GGUF names. An explicit recurrent-layer
    vector supersedes the interval in llama.cpp; until that vector is decoded,
    its presence must never be mistaken for the regular interval layout.
    Missing dimensions remain unknown and malformed complete dimensions raise.
    """
    if architecture != "qwen35" or has_recurrent_layer_override:
        return None
    required = (
        "block_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "ssm.conv_kernel",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.group_count",
    )
    if any(key not in metadata for key in required):
        return None
    if any(metadata[key] <= 0 for key in required):
        raise ValueError("GGUF cache dimensions must be positive")
    nextn = metadata.get("nextn_predict_layers", 0)
    layers = metadata["block_count"] - nextn
    interval = metadata.get("full_attention_interval", 4)
    if nextn < 0 or layers <= 0 or interval <= 0:
        raise ValueError("invalid GGUF attention layer layout")
    attention_layers = layers // interval
    recurrent_layers = layers - attention_layers
    inner = metadata["ssm.inner_size"]
    state = metadata["ssm.state_size"]
    groups = metadata["ssm.group_count"]
    heads = metadata["attention.head_count_kv"]
    return GgufCacheGeometry(
        attention_layers=attention_layers,
        recurrent_layers=recurrent_layers,
        nextn_layers=nextn,
        key_width=heads * metadata["attention.key_length"],
        value_width=heads * metadata["attention.value_length"],
        convolution_width=(metadata["ssm.conv_kernel"] - 1)
        * (inner + 2 * groups * state)
        if recurrent_layers
        else 0,
        recurrent_width=state * inner if recurrent_layers else 0,
    )


def qwen4exp_cache_geometry(
    architecture: str,
    metadata: Mapping[str, int],
    *,
    recurrent_layers: Sequence[bool] | None = None,
    has_recurrent_layer_override: bool = False,
    compress_ratios: Sequence[int] | None = None,
    ngram_embedding_layers: int = 0,
) -> GgufCacheGeometry | None:
    """Resolve Qwen 4 GGUF cache dimensions, or return unknown for other layouts.

    Follows llama.cpp b12977 (``src/models/qwen4exp.cpp``, the hybrid indexed
    memory and ``llama_hparams``). A Qwen 4 file mixes three kinds of state:

    - Sparse-attention layers keep ordinary keys and values for every token,
      plus one indexer key row per token (the raw key and, when the layer pools
      its keys, the pooled key beside it). The indexer cache has the key
      cache's type, so its width is added to ``key_width``.
    - Linear-attention layers keep fixed FP32 convolution and recurrent state,
      with the same widths as the Qwen3.5 layout.
    - The n-gram embedding module keeps one FP32 convolution history row for
      the whole model, reported as ``extra_state_width``.

    Keys are architecture-relative GGUF names. The files published so far carry
    an explicit recurrent-layer vector; it supersedes the interval, so a vector
    that is present but was not decoded leaves the layout unknown. Missing
    dimensions remain unknown and malformed complete dimensions raise.

    Args:
        architecture: The header's ``general.architecture``.
        metadata: Architecture-relative integer header fields.
        recurrent_layers: The decoded ``attention.recurrent_layers`` vector,
            one flag per block, when the header has one.
        has_recurrent_layer_override: Whether the header has that vector at
            all, decoded or not.
        compress_ratios: The decoded ``attention.compress_ratios`` vector, one
            entry per block; a non-zero entry marks a layer that pools its
            indexer keys. A header that stores one ratio for every layer has
            it in ``metadata`` instead.
        ngram_embedding_layers: How many layers ``ple.layers`` names.

    Returns:
        The geometry, or ``None`` when the layout is not Qwen 4 or cannot be
        resolved from the supplied facts.
    """
    if architecture != "qwen4exp":
        return None
    if has_recurrent_layer_override and recurrent_layers is None:
        return None
    required = (
        "block_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "attention.indexer.key_length",
        "ssm.conv_kernel",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.group_count",
    )
    ngram_required = (
        "embedding_length",
        "hyper_connection.count",
        "ple.conv_kernel",
        "ple.ngram_size",
    )
    if ngram_embedding_layers > 0:
        required = (*required, *ngram_required)
    if any(key not in metadata for key in required):
        return None
    if any(metadata[key] <= 0 for key in required):
        raise ValueError("GGUF cache dimensions must be positive")
    nextn = metadata.get("nextn_predict_layers", 0)
    block_count = metadata["block_count"]
    layers = block_count - nextn
    if nextn < 0 or layers <= 0 or ngram_embedding_layers < 0:
        raise ValueError("invalid GGUF attention layer layout")
    if recurrent_layers is not None:
        if len(recurrent_layers) < block_count:
            raise ValueError("GGUF recurrent-layer vector is shorter than the model")
        recurrent_count = sum(1 for flag in recurrent_layers[:layers] if flag)
    else:
        interval = metadata.get("full_attention_interval", 4)
        if interval <= 0:
            raise ValueError("invalid GGUF attention layer layout")
        recurrent_count = layers - layers // interval
    attention_layers = layers - recurrent_count
    if compress_ratios is None and "attention.compress_ratios" in metadata:
        # llama.cpp also accepts one ratio for every layer in place of a vector.
        compress_ratios = (metadata["attention.compress_ratios"],)
    pooled_ratios = {ratio for ratio in compress_ratios or () if ratio != 0}
    if len(pooled_ratios) > 1 or any(ratio < 2 for ratio in pooled_ratios):
        # llama.cpp refuses these files: every pooling layer shares one ratio
        # above one.
        raise ValueError("invalid GGUF indexer compress ratios")
    # One indexer row holds the raw key, and the pooled key beside it when the
    # model pools (``indexer_kpool_row`` in the loader).
    indexer_width = metadata["attention.indexer.key_length"] * (
        2 if pooled_ratios else 1
    )
    inner = metadata["ssm.inner_size"]
    state = metadata["ssm.state_size"]
    groups = metadata["ssm.group_count"]
    heads = metadata["attention.head_count_kv"]
    if ngram_embedding_layers > 0 and recurrent_count == 0:
        raise ValueError("GGUF n-gram embedding layer requires a recurrent layer")
    return GgufCacheGeometry(
        attention_layers=attention_layers,
        recurrent_layers=recurrent_count,
        nextn_layers=nextn,
        key_width=heads * metadata["attention.key_length"] + indexer_width,
        value_width=heads * metadata["attention.value_length"],
        convolution_width=(metadata["ssm.conv_kernel"] - 1)
        * (inner + 2 * groups * state)
        if recurrent_count
        else 0,
        recurrent_width=state * inner if recurrent_count else 0,
        extra_state_width=(metadata["ple.conv_kernel"] - 1)
        * metadata["ple.ngram_size"]
        * metadata["hyper_connection.count"]
        * metadata["embedding_length"]
        if ngram_embedding_layers > 0
        else 0,
    )


def card_declares_cache_geometry(architecture: str) -> bool:
    """Whether a signed card, not its header evidence, carries this layout.

    The registry's signed header evidence holds a fixed list of integer fields
    and one flag saying a recurrent-layer vector exists. That is enough for
    Qwen3.5. Qwen 4 also needs the vector itself, the indexer key width and the
    n-gram embedding fields, which that format cannot carry and released
    clients would reject. Its signed card therefore declares the geometry, and
    evidence that cannot resolve a layout must not erase or contradict it.
    """
    return architecture == "qwen4exp"


def gguf_cache_geometry_from_header(
    architecture: str,
    metadata: Mapping[str, int],
    *,
    has_recurrent_layer_override: bool = False,
    recurrent_layers: Sequence[bool] | None = None,
    compress_ratios: Sequence[int] | None = None,
    ngram_embedding_layers: int = 0,
) -> GgufCacheGeometry | None:
    """Resolve cache geometry for any architecture with a verified mapping.

    The single entry point for header-derived geometry: it picks the mapping
    by architecture and returns ``None`` for every layout without one, so an
    unmapped architecture never inherits another model's formula.
    """
    if architecture == "qwen4exp":
        return qwen4exp_cache_geometry(
            architecture,
            metadata,
            recurrent_layers=recurrent_layers,
            has_recurrent_layer_override=has_recurrent_layer_override,
            compress_ratios=compress_ratios,
            ngram_embedding_layers=ngram_embedding_layers,
        )
    return qwen35_cache_geometry(
        architecture,
        metadata,
        has_recurrent_layer_override=has_recurrent_layer_override,
    )
