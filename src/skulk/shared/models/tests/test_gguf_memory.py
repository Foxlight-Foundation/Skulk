"""Cache accounting from artifact geometry and configured engine dimensions."""

import pytest
from pydantic import ValidationError

from skulk.shared.models.gguf_memory import (
    card_declares_cache_geometry,
    gguf_cache_geometry_from_header,
    qwen4exp_cache_geometry,
    qwen35_cache_geometry,
)


def metadata() -> dict[str, int]:
    """Return the intrinsic dimensions of the pinned Qwen3.5 9B artifact."""
    return {
        "block_count": 33,
        "embedding_length": 4096,
        "attention.head_count_kv": 4,
        "attention.key_length": 256,
        "attention.value_length": 256,
        "context_length": 262144,
        "ssm.conv_kernel": 4,
        "ssm.inner_size": 4096,
        "ssm.state_size": 128,
        "ssm.group_count": 16,
        "full_attention_interval": 4,
        "nextn_predict_layers": 1,
    }


def test_recurrent_allocation_matches_engine_tensor_dimensions() -> None:
    """Reserve both FP32 state buffers and all 64 retained sequence rows."""
    geometry = qwen35_cache_geometry("qwen35", metadata())
    assert geometry is not None
    assert geometry.attention_layers == 8
    assert geometry.recurrent_layers == 24
    assert geometry.nextn_layers == 1
    assert geometry.convolution_width == 24576
    assert geometry.recurrent_width == 524288
    assert geometry.recurrent_bytes(parallel_slots=16, rollback_depth=3) == 3372220416
    assert geometry.recurrent_bytes(parallel_slots=1, rollback_depth=0) == 52690944
    assert geometry.attention_bytes_per_token(embedded_mtp=False) == 32768
    assert geometry.attention_bytes_per_token(embedded_mtp=True) == 36864


def test_geometry_uses_dimensions_without_model_size_or_quantization_guess() -> None:
    """Different layer/width/slot/depth choices change their own tensor factors."""
    values = metadata() | {
        "block_count": 17,
        "ssm.inner_size": 2048,
        "ssm.group_count": 8,
        "attention.value_length": 128,
    }
    geometry = qwen35_cache_geometry("qwen35", values)
    assert geometry is not None
    assert geometry.recurrent_bytes(parallel_slots=8, rollback_depth=2) == 316145664
    assert geometry.attention_bytes_per_token(embedded_mtp=True) == 15360


@pytest.mark.parametrize("architecture", ["qwen35moe", "qwen3next", "mamba", "llama"])
def test_unmapped_architectures_do_not_inherit_qwen35_formula(
    architecture: str,
) -> None:
    """Similar names and partial fields cannot prove the same engine allocation."""
    assert qwen35_cache_geometry(architecture, metadata()) is None


def test_incomplete_or_overridden_layout_stays_unknown() -> None:
    """Unknown dimensions and explicit layer vectors cannot become zero-cost state."""
    values = metadata()
    del values["ssm.state_size"]
    assert qwen35_cache_geometry("qwen35", values) is None
    assert (
        qwen35_cache_geometry("qwen35", metadata(), has_recurrent_layer_override=True)
        is None
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("nextn_predict_layers", 33),
        ("nextn_predict_layers", -1),
        ("ssm.conv_kernel", 0),
        ("full_attention_interval", 0),
    ],
)
def test_malformed_complete_geometry_is_rejected(field: str, value: int) -> None:
    """Complete but invalid geometry is not accepted as a usable memory bound."""
    with pytest.raises(ValueError):
        qwen35_cache_geometry("qwen35", metadata() | {field: value})


def test_geometry_requires_strict_numeric_fields() -> None:
    """Serialized intrinsic geometry cannot coerce strings into dimensions."""
    geometry = qwen35_cache_geometry("qwen35", metadata())
    assert geometry is not None
    with pytest.raises(ValidationError):
        type(geometry).model_validate(geometry.model_dump() | {"key_width": "1024"})


def qwen4_metadata() -> dict[str, int]:
    """Integer header fields of the pinned Qwen4-35B-A3B Q4_K_M first shard."""
    return {
        "block_count": 40,
        "context_length": 1048576,
        "embedding_length": 2048,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": 256,
        "attention.value_length": 256,
        "ssm.conv_kernel": 4,
        "ssm.state_size": 128,
        "ssm.group_count": 16,
        "ssm.time_step_rank": 32,
        "ssm.inner_size": 4096,
        "full_attention_interval": 4,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 256,
        "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 2048,
        "ple.ngram_size": 3,
        "ple.heads_per_ngram": 8,
        "ple.conv_kernel": 4,
        "embedding_length_per_layer_input": 128,
    }


def qwen4_recurrent_layers() -> list[bool]:
    """The header's layer vector: three linear-attention layers, then one sparse."""
    return [(index + 1) % 4 != 0 for index in range(40)]


def qwen4_compress_ratios() -> list[int]:
    """The header's pooling ratios: four on each sparse-attention layer."""
    return [4 if (index + 1) % 4 == 0 else 0 for index in range(40)]


def test_qwen4_geometry_matches_the_engine_allocation() -> None:
    """Sparse layers cache keys, values and indexer keys; linear layers keep state."""
    geometry = qwen4exp_cache_geometry(
        "qwen4exp",
        qwen4_metadata(),
        recurrent_layers=qwen4_recurrent_layers(),
        has_recurrent_layer_override=True,
        compress_ratios=qwen4_compress_ratios(),
        ngram_embedding_layers=1,
    )
    assert geometry is not None
    assert geometry.attention_layers == 10
    assert geometry.recurrent_layers == 30
    assert geometry.nextn_layers == 0
    # Two KV heads of 256, plus a raw and a pooled 128-wide indexer key.
    assert geometry.key_width == 768
    assert geometry.value_width == 512
    assert geometry.convolution_width == 24576
    assert geometry.recurrent_width == 524288
    # (4 - 1) history columns, 3-gram, 4 hyper-connection streams of width 2048.
    assert geometry.extra_state_width == 73728
    assert geometry.attention_bytes_per_token(embedded_mtp=False) == 25600
    assert geometry.recurrent_bytes(parallel_slots=1, rollback_depth=0) == 66158592
    assert geometry.recurrent_bytes(parallel_slots=16, rollback_depth=0) == 1058537472


def test_qwen4_layer_vector_supersedes_the_interval() -> None:
    """An explicit vector decides the split; without one the interval does."""
    values = qwen4_metadata()
    vector = [True] * 36 + [False] * 4
    explicit = qwen4exp_cache_geometry(
        "qwen4exp", values, recurrent_layers=vector, has_recurrent_layer_override=True
    )
    assert explicit is not None
    assert (explicit.attention_layers, explicit.recurrent_layers) == (4, 36)
    by_interval = qwen4exp_cache_geometry("qwen4exp", values)
    assert by_interval is not None
    assert (by_interval.attention_layers, by_interval.recurrent_layers) == (10, 30)
    # Without pooling the indexer row holds the raw key alone.
    assert by_interval.key_width == 640
    assert by_interval.extra_state_width == 0
    # One ratio stored for every layer pools the same way a vector does.
    single_ratio = qwen4exp_cache_geometry(
        "qwen4exp", values | {"attention.compress_ratios": 4}
    )
    assert single_ratio is not None
    assert single_ratio.key_width == 768


def test_qwen4_unknown_facts_stay_unknown() -> None:
    """A vector that was not decoded or a missing width never becomes a guess."""
    values = qwen4_metadata()
    assert (
        qwen4exp_cache_geometry("qwen4exp", values, has_recurrent_layer_override=True)
        is None
    )
    without_indexer = values.copy()
    del without_indexer["attention.indexer.key_length"]
    assert qwen4exp_cache_geometry("qwen4exp", without_indexer) is None
    without_history = values.copy()
    del without_history["ple.conv_kernel"]
    assert (
        qwen4exp_cache_geometry("qwen4exp", without_history, ngram_embedding_layers=1)
        is None
    )
    assert qwen4exp_cache_geometry("qwen35", values) is None


def test_qwen4_malformed_layout_is_rejected() -> None:
    """Files llama.cpp refuses do not get a geometry."""
    values = qwen4_metadata()
    with pytest.raises(ValueError, match="shorter than the model"):
        qwen4exp_cache_geometry(
            "qwen4exp",
            values,
            recurrent_layers=[True] * 8,
            has_recurrent_layer_override=True,
        )
    with pytest.raises(ValueError, match="compress ratios"):
        qwen4exp_cache_geometry("qwen4exp", values, compress_ratios=[4, 8])
    with pytest.raises(ValueError, match="compress ratios"):
        qwen4exp_cache_geometry("qwen4exp", values, compress_ratios=[1])
    with pytest.raises(ValueError, match="positive"):
        qwen4exp_cache_geometry("qwen4exp", values | {"ssm.inner_size": 0})
    with pytest.raises(ValueError, match="requires a recurrent layer"):
        qwen4exp_cache_geometry(
            "qwen4exp",
            values,
            recurrent_layers=[False] * 40,
            has_recurrent_layer_override=True,
            ngram_embedding_layers=1,
        )


def test_header_geometry_picks_the_mapping_by_architecture() -> None:
    """Each mapped architecture uses its own formula; the rest stay unknown."""
    assert gguf_cache_geometry_from_header(
        "qwen35", metadata()
    ) == qwen35_cache_geometry("qwen35", metadata())
    assert gguf_cache_geometry_from_header(
        "qwen4exp",
        qwen4_metadata(),
        has_recurrent_layer_override=True,
        recurrent_layers=qwen4_recurrent_layers(),
        compress_ratios=qwen4_compress_ratios(),
        ngram_embedding_layers=1,
    ) == qwen4exp_cache_geometry(
        "qwen4exp",
        qwen4_metadata(),
        recurrent_layers=qwen4_recurrent_layers(),
        has_recurrent_layer_override=True,
        compress_ratios=qwen4_compress_ratios(),
        ngram_embedding_layers=1,
    )
    assert gguf_cache_geometry_from_header("llama", metadata()) is None
    assert card_declares_cache_geometry("qwen4exp")
    assert not card_declares_cache_geometry("qwen35")


def test_zero_extra_state_is_left_out_of_the_serialized_geometry() -> None:
    """A geometry written before the field existed keeps its serialized form."""
    qwen35 = qwen35_cache_geometry("qwen35", metadata())
    assert qwen35 is not None
    assert "extra_state_width" not in qwen35.model_dump(mode="json")
    qwen4 = qwen4exp_cache_geometry(
        "qwen4exp",
        qwen4_metadata(),
        recurrent_layers=qwen4_recurrent_layers(),
        has_recurrent_layer_override=True,
        compress_ratios=qwen4_compress_ratios(),
        ngram_embedding_layers=1,
    )
    assert qwen4 is not None
    dumped = qwen4.model_dump(mode="json")
    assert dumped["extra_state_width"] == 73728
    assert type(qwen4).model_validate(dumped) == qwen4
