"""Descriptor Schema 2: frozen JSON schemas, negotiation, broad compatibility and options."""

from __future__ import annotations

import copy
import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import JsonValue, TypeAdapter

from skulk.engines.descriptor import (
    CHAT_OPERATION_FEATURES,
    IMPLEMENTED_CHAT_OPERATION_FEATURES,
    MAX_ENGINE_DESCRIPTOR_BYTES,
    MAX_OPTIONS_DEPTH,
    MAX_OPTIONS_SCHEMA_BYTES,
    MAX_OPTIONS_VALUE_BYTES,
    SCHEMAS_DIR,
    EngineOptionsError,
    EnginePackageDescriptor,
    HostOperationSpec,
    classify_model_compatibility,
    descriptor_v2_json_schema,
    manifest_v2_json_schema,
    negotiate_descriptor,
    negotiate_operation,
    parse_engine_descriptor,
    prepare_cache_key,
    resolve_engine_options,
    verify_stamped_engine_options,
)
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.extensions.validation import validate_against_schema
from skulk.provisioning.engine_packages import EnginePackageRefusedError
from skulk.provisioning.tests.engine_package_fixtures import (
    Claims,
    engine_claims,
    engine_claims_v2,
    engine_descriptor_v2,
)


def _parse(doc: Claims) -> EnginePackageDescriptor:
    return parse_engine_descriptor(json.dumps(doc).encode("utf-8"))


def _refused(doc: Claims | bytes) -> str:
    raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode("utf-8")
    with pytest.raises(EnginePackageRefusedError) as caught:
        parse_engine_descriptor(raw)
    return caught.value.code


def test_frozen_json_schemas_match_pydantic_models_and_validate_fixtures() -> None:
    """Frozen schema files in git must stay locked to the Pydantic contracts."""
    manifest_file = SCHEMAS_DIR / "manifest-v2.schema.json"
    descriptor_file = SCHEMAS_DIR / "descriptor-v2.schema.json"
    assert manifest_file.is_file() and descriptor_file.is_file()

    json_obj = TypeAdapter(dict[str, JsonValue])
    frozen_manifest = json_obj.validate_json(manifest_file.read_bytes())
    frozen_descriptor = json_obj.validate_json(descriptor_file.read_bytes())
    assert frozen_manifest == manifest_v2_json_schema()
    assert frozen_descriptor == descriptor_v2_json_schema()

    Draft202012Validator.check_schema(frozen_manifest)
    Draft202012Validator.check_schema(frozen_descriptor)

    v1_claims = engine_claims()
    v2_claims, v2_descriptor_bytes = engine_claims_v2()
    v2_descriptor = json_obj.validate_json(v2_descriptor_bytes)
    manifest_schema: dict[str, object] = dict(frozen_manifest)
    descriptor_schema: dict[str, object] = dict(frozen_descriptor)
    assert validate_against_schema(v1_claims, manifest_schema, what="manifest") is None
    assert validate_against_schema(v2_claims, manifest_schema, what="manifest") is None
    assert (
        validate_against_schema(v2_descriptor, descriptor_schema, what="descriptor")
        is None
    )


def test_descriptor_bounds_are_enforced() -> None:
    assert _refused(b"") == "descriptor_invalid"
    assert _refused(b" " * (MAX_ENGINE_DESCRIPTOR_BYTES + 1)) == "descriptor_invalid"
    assert _refused(b"{not json") == "descriptor_invalid"


def test_unknown_optional_features_and_namespaced_extensions_are_ignored() -> None:
    """VE4: unknown optional features and namespaced extensions do not break hosts."""
    assert IMPLEMENTED_CHAT_OPERATION_FEATURES == CHAT_OPERATION_FEATURES
    doc = engine_descriptor_v2()
    chat = doc["operations"]
    assert isinstance(chat, dict)
    chat["chat"] = {
        "interface_version": 2,
        "features": [
            "text",
            "usage",
            "reasoning",
            "tools",
            "images",
            "logprobs",
            "multi_stream",
            "foxlight.speculative_tree",
            "future_optional_feature",
        ],
        "required_features": ["text", "usage"],
        "max_parallel_streams": 8,
        "extensions": {"vendor_x.hint": {"batch": True}},
    }
    doc["extensions"] = {"foxlight.build_notes": "gfx1151-tuned"}
    descriptor = _parse(doc)

    negotiated = negotiate_operation(descriptor, "chat")
    assert negotiated.supported is True
    assert negotiated.refusal_code is None
    assert negotiated.negotiated_features == CHAT_OPERATION_FEATURES
    assert negotiated.ignored_features == frozenset(
        {"foxlight.speculative_tree", "future_optional_feature"}
    )
    assert negotiated.max_parallel_streams == 8

    capped_host = {
        "chat": HostOperationSpec(
            interface_versions=frozenset({1, 2}),
            supported_features=CHAT_OPERATION_FEATURES,
            max_parallel_streams=4,
        )
    }
    capped = negotiate_operation(descriptor, "chat", host_operations=capped_host)
    assert capped.supported is True
    assert capped.negotiated_features == CHAT_OPERATION_FEATURES
    assert capped.max_parallel_streams == 4


@pytest.mark.parametrize(
    "chat_feature",
    sorted(CHAT_OPERATION_FEATURES),
)
def test_all_standard_chat_features_succeed_when_optional_or_required(
    chat_feature: str,
) -> None:
    """All seven standard Protocol 2 chat features negotiate cleanly."""
    features_list: list[JsonValue] = list(sorted({"text", chat_feature}))
    optional_doc = engine_descriptor_v2()
    optional_doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": features_list,
            "required_features": [],
        }
    }
    optional_neg = negotiate_operation(_parse(optional_doc), "chat")
    assert optional_neg.supported is True
    assert chat_feature in optional_neg.negotiated_features
    assert optional_neg.ignored_features == frozenset()

    required_doc = engine_descriptor_v2()
    required_doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": features_list,
            "required_features": [chat_feature],
        }
    }
    required_neg = negotiate_operation(_parse(required_doc), "chat")
    assert required_neg.supported is True
    assert chat_feature in required_neg.negotiated_features
    assert required_neg.missing_required_features == frozenset()


@pytest.mark.parametrize(
    "unknown_feature",
    ["audio_in", "foxlight.future_feature", "future_required_feature"],
)
def test_unimplemented_chat_features_succeed_when_optional_and_refuse_when_required(
    unknown_feature: str,
) -> None:
    """Optional unknown Schema 2 chat features stay usable; requiring them refuses."""
    optional_doc = engine_descriptor_v2()
    optional_doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": ["text", unknown_feature],
            "required_features": [],
        }
    }
    optional_desc = _parse(optional_doc)
    optional_neg = negotiate_operation(optional_desc, "chat")
    assert optional_neg.supported is True
    assert optional_neg.negotiated_features == frozenset({"text"})
    assert optional_neg.ignored_features == frozenset({unknown_feature})

    required_doc = engine_descriptor_v2()
    required_doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": ["text", unknown_feature],
            "required_features": [unknown_feature],
        }
    }
    required_desc = _parse(required_doc)
    required_neg = negotiate_operation(required_desc, "chat")
    assert required_neg.supported is False
    assert required_neg.refusal_code == "feature_unsupported"
    assert required_neg.missing_required_features == frozenset({unknown_feature})


def test_non_namespaced_extension_keys_are_refused() -> None:
    doc = engine_descriptor_v2()
    doc["extensions"] = {"unqualified_key": True}
    assert _refused(doc) == "descriptor_invalid"


def test_unknown_required_feature_marks_only_that_operation_unsupported() -> None:
    """VE4: an unknown required_feature disables only its operation, not siblings."""
    doc = engine_descriptor_v2()
    ops = doc["operations"]
    assert isinstance(ops, dict)
    ops["rerank"] = {
        "interface_version": 2,
        "features": ["scores", "quantum_attention"],
        "required_features": ["quantum_attention"],
    }
    descriptor = _parse(doc)
    host_ops = {
        "chat": HostOperationSpec(
            interface_versions=frozenset({1, 2}),
            supported_features=frozenset({"text", "usage", "reasoning"}),
        ),
        "rerank": HostOperationSpec(
            interface_versions=frozenset({2}),
            supported_features=frozenset({"scores"}),
        ),
    }

    summary = negotiate_descriptor(descriptor, host_operations=host_ops)
    assert summary.usable is True
    assert summary.unusable_code is None
    assert set(summary.supported_operations) == {"chat"}
    assert set(summary.unsupported_operations) == {"rerank"}
    rerank = summary.unsupported_operations["rerank"]
    assert rerank.refusal_code == "feature_unsupported"
    assert rerank.missing_required_features == frozenset({"quantum_attention"})


def test_package_with_zero_supported_operations_reports_feature_unsupported() -> None:
    doc = engine_descriptor_v2()
    doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": ["text", "future_mandatory"],
            "required_features": ["future_mandatory"],
        }
    }
    descriptor = _parse(doc)

    summary = negotiate_descriptor(descriptor)
    assert summary.usable is False
    assert summary.unusable_code == "feature_unsupported"
    assert summary.operations["chat"].refusal_code == "feature_unsupported"


@pytest.mark.parametrize(
    "bad_change",
    [
        {"allowed_models": ["Qwen/Qwen3-8B"]},
        {"repositories": ["meta-llama/Llama-3.3-70B"]},
        {"model_ids": ["org/model"]},
        {"architectures": ["Qwen/Qwen3-8B"]},
        {"architectures": ["unknown:card-123"]},
        {"allow_unlisted_architectures": False, "architectures": []},
        {"encodings": ["fp16"], "excluded_encodings": ["FP16"]},
    ],
)
def test_broad_compatibility_forbids_repo_allowlists_and_contradictions(
    bad_change: Claims,
) -> None:
    """BC1, BC5: descriptors cannot encode model-repository allowlists."""
    doc = engine_descriptor_v2()
    doc.update(bad_change)
    assert _refused(doc) == "descriptor_invalid"


def test_broad_compatibility_three_valued_classification() -> None:
    """CM1-CM3, BC2-BC4: derivatives match by architecture; general loaders yield unknown."""
    specific = _parse(engine_descriptor_v2())

    # Derivative / fine-tune sharing architecture 'qwen2' is compatible (BC2).
    assert (
        classify_model_compatibility(
            specific,
            artifact_format="safetensors",
            architecture="qwen2",
            encoding="fp16",
            available_components=frozenset({"tokenizer"}),
        ).result
        == "compatible"
    )
    # Wrong container format is incompatible (CM1).
    verdict = classify_model_compatibility(
        specific,
        artifact_format="gguf",
        architecture="qwen2",
        encoding="fp16",
        available_components=frozenset({"tokenizer"}),
    )
    assert (verdict.result, verdict.reason_code) == (
        "incompatible",
        "artifact_format_unsupported",
    )
    # Excluded encoding is incompatible (BC3).
    excluded = classify_model_compatibility(
        specific,
        artifact_format="safetensors",
        architecture="qwen2",
        encoding="nf4",
        available_components=frozenset({"tokenizer"}),
    )
    assert (excluded.result, excluded.reason_code) == (
        "incompatible",
        "encoding_excluded",
    )
    # Unlisted concrete architecture on a family-specific loader is incompatible.
    unlisted_specific = classify_model_compatibility(
        specific,
        artifact_format="safetensors",
        architecture="mamba2",
        encoding="fp16",
        available_components=frozenset({"tokenizer"}),
    )
    assert (unlisted_specific.result, unlisted_specific.reason_code) == (
        "incompatible",
        "architecture_unsupported",
    )
    # Uncurated architecture ('unknown:<id>' or None) yields 'unknown', not false incompatible.
    uncurated = classify_model_compatibility(
        specific,
        artifact_format="safetensors",
        architecture="unknown:custom-card",
        encoding="fp16",
        available_components=frozenset({"tokenizer"}),
    )
    assert (uncurated.result, uncurated.reason_code) == (
        "unknown",
        "architecture_unknown",
    )

    # General format loader (BC4): unlisted architecture yields 'unknown' so inspect/load can run.
    general_doc = engine_descriptor_v2()
    general_doc["artifact_formats"] = ["gguf"]
    general_doc["architectures"] = ["llama", "qwen2"]
    general_doc["allow_unlisted_architectures"] = True
    general_doc["encodings"] = []
    general_doc["required_components"] = []
    general = _parse(general_doc)
    unlisted_general = classify_model_compatibility(
        general,
        artifact_format="gguf",
        architecture="brand_new_family",
        encoding="q4_k_m",
    )
    assert (unlisted_general.result, unlisted_general.reason_code) == (
        "unknown",
        "architecture_unlisted",
    )


def _nested_object_schema(depth: int) -> dict[str, JsonValue]:
    node: dict[str, JsonValue] = {"type": "integer", "minimum": 1, "default": 1}
    for level in range(depth, 0, -1):
        node = {
            "type": "object",
            "additionalProperties": False,
            "properties": {f"level_{level}": node},
        }
    return node


def test_options_schema_enforces_depth_4_and_16_kib_bounds() -> None:
    """OP1: depth 4 is accepted; depth 5 and > 16 KiB schemas are refused."""
    doc4 = engine_descriptor_v2()
    doc4["options_schema"] = _nested_object_schema(MAX_OPTIONS_DEPTH)
    doc4["option_defaults"] = {}
    parsed4 = _parse(doc4)
    resolved = resolve_engine_options(
        parsed4,
        launch_overrides={"level_1": {"level_2": {"level_3": {"level_4": 7}}}},
    )
    assert resolved.options == {"level_1": {"level_2": {"level_3": {"level_4": 7}}}}

    doc5 = engine_descriptor_v2()
    doc5["options_schema"] = _nested_object_schema(MAX_OPTIONS_DEPTH + 1)
    doc5["option_defaults"] = {}
    assert _refused(doc5) == "descriptor_invalid"

    oversized_props: dict[str, JsonValue] = {
        f"opt_{index}": {
            "type": "string",
            "description": "x" * 350,
        }
        for index in range(55)
    }
    oversized_schema: dict[str, JsonValue] = {
        "type": "object",
        "additionalProperties": False,
        "properties": oversized_props,
    }
    assert len(canonical_json(oversized_schema)) > MAX_OPTIONS_SCHEMA_BYTES
    doc_big = engine_descriptor_v2()
    doc_big["options_schema"] = oversized_schema
    doc_big["option_defaults"] = {}
    assert _refused(doc_big) == "descriptor_invalid"


@pytest.mark.parametrize(
    "bad_schema",
    [
        # Remote or local $ref / $dynamicRef / $id
        {
            "type": "object",
            "additionalProperties": False,
            "$ref": "#/defs/opt",
            "properties": {},
        },
        {
            "type": "object",
            "additionalProperties": False,
            "$dynamicRef": "#meta",
            "properties": {},
        },
        {
            "type": "object",
            "additionalProperties": False,
            "$id": "https://evil.invalid/schema.json",
            "properties": {},
        },
        # HTTP / HTTPS URLs inside allowed text/enum/default keywords
        {
            "type": "object",
            "additionalProperties": False,
            "description": "Fetch https://evil.invalid/hook",
            "properties": {},
        },
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "endpoint": {
                    "type": "string",
                    "default": "http://127.0.0.1:8080",
                }
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["https://remote.invalid"],
                }
            },
        },
        # Regex pattern or combinators or UI hooks
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {"tag": {"type": "string", "pattern": "^(a+)+$"}},
        },
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {"tag": {"type": "string", "ui:widget": "script"}},
        },
        # additionalProperties omitted or true
        {"type": "object", "properties": {"a": {"type": "boolean"}}},
        {
            "type": "object",
            "additionalProperties": True,
            "properties": {"a": {"type": "boolean"}},
        },
        # Array items must be primitive types, never objects or nested arrays
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "nested": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"x": {"type": "integer"}},
                    },
                }
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "matrix": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "integer"}},
                }
            },
        },
    ],
)
def test_options_schema_rejects_non_subset_keywords_urls_and_hooks(
    bad_schema: dict[str, JsonValue],
) -> None:
    doc = engine_descriptor_v2()
    doc["options_schema"] = bad_schema
    doc["option_defaults"] = {}
    assert _refused(doc) == "descriptor_invalid"


def test_resolve_engine_options_merges_layers_and_hashes_deterministically() -> None:
    """OP2: package defaults -> per-model config -> per-launch overrides -> canonical digest."""
    descriptor = _parse(engine_descriptor_v2())

    first = resolve_engine_options(
        descriptor,
        model_options={
            "kv_cache_dtype": "fp16",
            "prefill": {"chunk_tokens": 4096},
        },
        launch_overrides={"max_num_seqs": 16},
    )
    # Reversed insertion order must yield the exact same SHA-256 options_digest.
    second = resolve_engine_options(
        descriptor,
        model_options={
            "prefill": {"chunk_tokens": 4096},
            "kv_cache_dtype": "fp16",
        },
        launch_overrides={"max_num_seqs": 16},
    )

    assert first.options == {
        "kv_cache_dtype": "fp16",
        "max_num_seqs": 16,
        "prefill": {"chunk_tokens": 4096, "pinned_host_buffers": True},
    }
    assert first.options_digest == second.options_digest
    assert (
        verify_stamped_engine_options(first.options, first.options_digest)
        == first.options_digest
    )
    assert prepare_cache_key(
        build_digest="a" * 64,
        model_id="org/model",
        source_revision="b" * 40,
        options_digest=first.options_digest,
    ) == prepare_cache_key(
        build_digest="a" * 64,
        model_id="org/model",
        source_revision="b" * 40,
        options_digest=second.options_digest,
    )


@pytest.mark.parametrize(
    "bad_override",
    [
        {"unknown_knob": 1},
        {"kv_cache_dtype": "int4"},
        {"max_num_seqs": True},
        {"max_num_seqs": 0},
        {"max_num_seqs": 999},
        {"prefill": {"pinned_host_buffers": 1}},
        {"prefill": {"extra": "no"}},
    ],
)
def test_resolve_engine_options_raises_settings_invalid_on_bad_values(
    bad_override: dict[str, JsonValue],
) -> None:
    descriptor = _parse(engine_descriptor_v2())
    with pytest.raises(EngineOptionsError) as caught:
        resolve_engine_options(descriptor, launch_overrides=bad_override)
    assert caught.value.code == "settings_invalid"


def test_oversized_resolved_options_and_digest_drift_raise_settings_invalid() -> None:
    doc = copy.deepcopy(engine_descriptor_v2())
    doc["options_schema"] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "a": {"type": "string", "maxLength": 10000},
            "b": {"type": "string", "maxLength": 10000},
        },
    }
    doc["option_defaults"] = {}
    descriptor = _parse(doc)

    with pytest.raises(EngineOptionsError) as oversized:
        resolve_engine_options(
            descriptor,
            launch_overrides={"a": "x" * 9000, "b": "y" * (MAX_OPTIONS_VALUE_BYTES)},
        )
    assert oversized.value.code == "settings_invalid"

    with pytest.raises(EngineOptionsError) as drifted:
        verify_stamped_engine_options({"a": "ok"}, "0" * 64)
    assert drifted.value.code == "settings_invalid"
