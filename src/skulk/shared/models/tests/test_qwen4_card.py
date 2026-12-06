# pyright: reportPrivateUsage=false
"""The signed Qwen 4 card, as Skulk reads it.

The fixture is a copy of the registry seed card for
``ggml-org/Qwen4-35B-A3B-GGUF``. These tests hold the contract between that
card and this build: it parses, it resolves to the model's thinking controls,
its declared cache geometry drives memory admission, its MTP head is found and
sized, and this build offers it on the served llama.cpp engine only.
"""

import tomllib

from skulk.download.download_utils import same_repo_served_draft_files
from skulk.shared.backends import platform_compatible_backends
from skulk.shared.models.capabilities import (
    family_predates_in_process_llama_cpp,
    resolve_model_capability_profile,
)
from skulk.shared.models.gguf_memory import qwen4exp_cache_geometry
from skulk.shared.models.llama_server_settings import LlamaServerSettings
from skulk.shared.models.memory_estimate import (
    engine_parameter_bytes,
    estimate_recurrent_cache_bytes,
    estimate_shard_footprint,
    per_token_kv_bytes,
)
from skulk.shared.models.model_cards import (
    ModelCard,
    ReasoningFormat,
    card_requires_newer_skulk,
)
from skulk.shared.models.tests.test_gguf_memory import (
    qwen4_compress_ratios,
    qwen4_metadata,
    qwen4_recurrent_layers,
)
from skulk.shared.tests.model_card_fixtures import fixture_card_path
from skulk.shared.types.text_generation import resolve_reasoning_params
from skulk.worker.runner.llama_server.runner import (
    _effective_server_parallel,
    _lazy_mode_server_args,
)

_MODEL_ID = "ggml-org/Qwen4-35B-A3B-GGUF"


def _card() -> ModelCard:
    return ModelCard.model_validate(
        tomllib.loads(fixture_card_path(_MODEL_ID).read_text())
    )


def test_card_pins_split_weights_projector_and_mtp_head() -> None:
    card = _card()
    assert card.gguf_file == "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    assert card.vision is not None and card.vision.has_pinned_projector
    assert card.artifact_bundle is not None
    assert card.runtime is not None
    assert card.runtime.served_spec_type == "draft_mtp"
    assert card.runtime.served_spec_n_max == 2
    # A draft in the base repository inherits the card's revision, and a card
    # with a bundle downloads exactly the bundle's files, so the head is listed.
    assert card.runtime.served_spec_draft_repo == str(card.artifact_repository)
    assert same_repo_served_draft_files(card) == ["mtp-Qwen4-35B-A3B-Q4_0.gguf"]
    sizes = {item.path: item.size_bytes for item in card.artifact_bundle.files}
    shards = [
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    ]
    assert {*shards, card.vision.projector_file, "mtp-Qwen4-35B-A3B-Q4_0.gguf"} <= (
        sizes.keys()
    )
    # Admission counts the weights that load: the shards and the head.
    assert card.storage_size.in_bytes == sum(
        sizes[name] for name in (*shards, "mtp-Qwen4-35B-A3B-Q4_0.gguf")
    )


def test_card_resolves_the_models_thinking_controls() -> None:
    card = _card()
    profile = resolve_model_capability_profile(card.model_id, model_card=card)
    assert profile.supports_thinking and profile.supports_thinking_toggle
    assert profile.thinking_format == ReasoningFormat.TokenDelimited
    assert profile.reasoning_effort_levels == ("low", "high", "xhigh")
    assert profile.preserve_reasoning_history is True
    assert profile.supports_tool_calling is True
    assert profile.supports_image_input is True
    # Thinking on with no effort uses the template's own default.
    assert resolve_reasoning_params(None, True, profile) == ("high", True)
    assert resolve_reasoning_params("medium", None, profile) == ("high", True)
    assert resolve_reasoning_params("minimal", None, profile) == ("low", True)
    assert resolve_reasoning_params(None, False, profile) == ("none", False)


def test_declared_geometry_matches_the_header_mapping_and_drives_admission() -> None:
    card = _card()
    # The card's numbers are what the header mapping yields for the real
    # files. The main file has forty blocks and no MTP layer; the head file's
    # header describes the same forty plus one sparse-attention MTP layer.
    main_file = qwen4exp_cache_geometry(
        "qwen4exp",
        qwen4_metadata(),
        recurrent_layers=qwen4_recurrent_layers(),
        has_recurrent_layer_override=True,
        compress_ratios=qwen4_compress_ratios(),
        ngram_embedding_layers=1,
    )
    head_file = qwen4exp_cache_geometry(
        "qwen4exp",
        qwen4_metadata() | {"block_count": 41, "nextn_predict_layers": 1},
        recurrent_layers=[*qwen4_recurrent_layers(), False],
        has_recurrent_layer_override=True,
        compress_ratios=[*qwen4_compress_ratios(), 4],
        ngram_embedding_layers=1,
    )
    assert main_file is not None and head_file is not None
    assert head_file == main_file.model_copy(update={"nextn_layers": 1})
    assert card.gguf_cache_geometry == head_file
    # Vision with drafting is served one request at a time, so one slot. Each
    # draft step keeps a rollback row: (1 + 2) rows of FP32 state.
    assert _effective_server_parallel(card) == 1
    assert per_token_kv_bytes(card, resolved_backend="llama_server-vulkan") == 28160
    assert (
        estimate_recurrent_cache_bytes(
            card, resolved_backend="llama_server-vulkan"
        ).in_bytes
        == 3 * 66158592
    )
    # With speculation off on the node: no MTP cache, every slot, no rollback.
    plain = LlamaServerSettings(speculation_enabled=False)
    assert (
        per_token_kv_bytes(
            card, resolved_backend="llama_server-vulkan", llama_server_settings=plain
        )
        == 25600
    )
    assert (
        estimate_recurrent_cache_bytes(
            card, resolved_backend="llama_server-vulkan", llama_server_settings=plain
        ).in_bytes
        == plain.effective_slots(speculative_vision=False) * 66158592
    )


def test_card_keeps_its_ngram_table_on_disk_on_the_served_engine() -> None:
    card = _card()
    assert card.runtime is not None
    # per_layer_token_embd.weight in the second shard: 128 x 160,003,584
    # elements at IQ4_NL (32 elements in 18 bytes).
    table = 128 * 160_003_584 // 32 * 18
    assert card.runtime.served_lazy_weight_bytes == table == 11_520_258_048
    assert _lazy_mode_server_args(card.runtime) == ["--lazy-mode", "on"]
    stored = card.storage_size.in_bytes
    assert (
        engine_parameter_bytes(card, resolved_backend="llama_server-vulkan").in_bytes
        == stored - table
    )
    assert (
        engine_parameter_bytes(card, resolved_backend="llama_cpp-vulkan").in_bytes
        == stored
    )
    # At the default 32,768-token window the served engine is admitted at
    # about 24.9 GiB (26.7 GB) where the whole file needs about 36.5 GiB.
    # Measured at load on a 64 GB AMD machine, with the head and projector:
    # 23.1 GB.
    served = estimate_shard_footprint(
        card, 1.0, 32768, resolved_backend="llama_server-vulkan"
    )
    whole = estimate_shard_footprint(
        card, 1.0, 32768, resolved_backend="llama_cpp-vulkan"
    )
    assert 24.5 < served.in_gb < 25.2
    assert 36.0 < whole.in_gb < 37.0


def test_card_is_offered_on_the_served_engine_only() -> None:
    card = _card()
    assert family_predates_in_process_llama_cpp(card)
    # The card declares every llama.cpp lane, as any GGUF does. This build's
    # platform truth removes the in-process binding, which cannot load it.
    declared = frozenset(card.placement.compatible_backends)
    assert any(tag.startswith("llama_cpp-") for tag in declared)
    assert platform_compatible_backends(
        declared,
        card_serves_vision=True,
        card_has_pinned_projector=card.vision is not None
        and card.vision.has_pinned_projector,
        card_family_predates_in_process_binding=(
            family_predates_in_process_llama_cpp(card)
        ),
    ) == {
        "llama_server-vulkan",
        "llama_server-rocm",
        "llama_server-cuda",
        "llama_server-cpu",
    }


def test_card_requires_the_release_that_ships_the_engine() -> None:
    card = _card()
    assert card_requires_newer_skulk(card, "2.0.2") is not None
    assert card_requires_newer_skulk(card, "2.0.3") is None
