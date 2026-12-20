"""Offline profile interoperability and isolation from the serving dialect."""

from pathlib import Path
from typing import TypedDict

import pytest
from pydantic import JsonValue, TypeAdapter

from skulk.engines.artifact_facts import FactValue
from skulk.engines.compatibility_profiles import (
    COMPATIBILITY_FEATURE,
    CompatibilityProfile,
    evaluate_compatibility_profile,
    negotiate_profiled_operation,
    parse_profiled_descriptor,
)
from skulk.engines.descriptor import (
    EnginePackageDescriptor,
    negotiate_operation,
    parse_engine_descriptor,
)
from skulk.extensions.runtime_artifacts import canonical_json


class _Case(TypedDict):
    name: str
    profile: JsonValue
    facts: dict[str, FactValue]
    expected: str


class _Invalid(TypedDict):
    name: str
    profile: JsonValue


class _Examples(TypedDict):
    schema_version: int
    cases: list[_Case]
    invalid_profiles: list[_Invalid]


_EXAMPLES = tuple(
    TypeAdapter(_Examples).validate_json(
        Path(__file__).with_name(name).read_bytes(), strict=True
    )
    for name in ("compatibility-v1.json", "inspection-v1.json")
)
_MARKER = COMPATIBILITY_FEATURE


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=c["name"]) for suite in _EXAMPLES for c in suite["cases"]],
)
def test_shared_profiles(case: _Case) -> None:
    """Every shared example has the same result when parsed alone and in an operation."""
    assert all(suite["schema_version"] == 1 for suite in _EXAMPLES)
    verdict = evaluate_compatibility_profile(case["profile"], case["facts"])
    assert verdict.result == case["expected"]
    assert verdict.detail
    assert (verdict.reason_code is None) == (verdict.result == "compatible")
    descriptor = _descriptor(
        required=[_MARKER], extensions={_MARKER: case["profile"]}, inspect=True
    )
    outcome = negotiate_profiled_operation(descriptor, "chat")
    assert outcome.negotiated.supported
    assert outcome.profile is not None
    assert outcome.profile.evaluate(case["facts"]) == verdict


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=c["name"])
        for suite in _EXAMPLES
        for c in suite["invalid_profiles"]
    ],
)
def test_invalid_rule_disables_operation(case: _Invalid) -> None:
    """Malformed required rules cannot become a model verdict or a legacy match."""
    with pytest.raises(ValueError):
        evaluate_compatibility_profile(case["profile"], {})
    descriptor = _descriptor(required=[_MARKER], extensions={_MARKER: case["profile"]})
    outcome = negotiate_profiled_operation(descriptor, "chat")
    assert not outcome.negotiated.supported
    assert outcome.negotiated.refusal_code == "feature_unsupported"
    assert outcome.profile is None


def _descriptor(
    *,
    required: list[str] | None = None,
    optional: list[str] | None = None,
    extensions: dict[str, JsonValue] | None = None,
    global_extensions: dict[str, JsonValue] | None = None,
    version: int = 2,
    inspect: bool = False,
) -> EnginePackageDescriptor:
    return parse_engine_descriptor(
        canonical_json(
            {
                "schema_version": 2,
                "operations": {
                    "chat": {
                        "interface_version": version,
                        "features": ["text", "tools", *(optional or [])],
                        "required_features": ["usage", *(required or [])],
                        "extensions": extensions or {},
                    },
                    "other": {"extensions": {_MARKER: None}},
                },
                "extensions": global_extensions or {},
                "inspect": {"supported": inspect},
                "artifact_formats": ["mlx"],
                "allow_unlisted_architectures": True,
            }
        )
    )


def _rule(field: str = "bits", op: str = "eq", value: JsonValue = 4) -> JsonValue:
    return {
        "schema_version": 1,
        "profiles": [{"all": [{"field": field, "op": op, "value": value}]}],
    }


@pytest.mark.parametrize("version", [1, 2])
def test_required_marker_stays_out_of_chat(version: int) -> None:
    """Only the offline reader consumes the marker, leaving other features intact."""
    descriptor = _descriptor(
        version=version,
        required=[_MARKER],
        extensions={_MARKER: _rule(), "vendor.note": "optional"},
    )
    original = descriptor.model_dump_json()
    assert not negotiate_operation(descriptor, "chat").supported
    outcome = negotiate_profiled_operation(descriptor, "chat")
    assert outcome.profile is not None
    assert outcome.negotiated == negotiate_operation(
        _descriptor(version=version), "chat"
    )
    assert outcome.negotiated.negotiated_features == (
        {"text", "usage"} if version == 1 else {"text", "usage", "tools"}
    )
    assert descriptor.model_dump_json() == original
    assert not negotiate_profiled_operation(descriptor, "other").negotiated.supported


def test_legacy_operations_and_unrelated_requirements() -> None:
    """Keep unprofiled negotiation unchanged and never consume unrelated requirements."""
    legacy = _descriptor(extensions={"vendor.compatibility_v1": {}})
    for name in ("chat", "missing"):
        outcome = negotiate_profiled_operation(legacy, name)
        assert outcome.profile is None
        assert outcome.negotiated == negotiate_operation(legacy, name)
    descriptor = _descriptor(
        required=[_MARKER, "vendor.required"], extensions={_MARKER: _rule()}
    )
    refused = negotiate_profiled_operation(descriptor, "chat")
    assert not refused.negotiated.supported
    assert refused.profile is None
    assert refused.negotiated.missing_required_features == {"vendor.required"}


@pytest.mark.parametrize(
    "descriptor",
    [
        _descriptor(optional=[_MARKER]),
        _descriptor(required=[_MARKER]),
        _descriptor(extensions={_MARKER: _rule()}),
        _descriptor(
            required=[_MARKER], optional=[_MARKER], extensions={_MARKER: _rule()}
        ),
        _descriptor(global_extensions={_MARKER: _rule()}),
        _descriptor(global_extensions={"foxlight.compatibility_v2": {}}),
        _descriptor(optional=["foxlight.compatibility_v2"]),
        _descriptor(extensions={"foxlight.compatibility_v2": _rule()}),
        _descriptor(
            required=["foxlight.compatibility_v2"],
            extensions={"foxlight.compatibility_v2": _rule()},
        ),
    ],
)
def test_reserved_marker_is_operation_scoped_and_mandatory(
    descriptor: EnginePackageDescriptor,
) -> None:
    """An unrecognized or misplaced profile never silently downgrades."""
    outcome = negotiate_profiled_operation(descriptor, "chat")
    assert outcome.negotiated.refusal_code == "feature_unsupported"
    assert not outcome.negotiated.supported
    assert outcome.profile is None


@pytest.mark.parametrize(
    ("field", "op", "value"),
    [
        ("architecture", "eq", "a" * 65),
        ("container", "eq", "é"),
        ("gate_dtype", "eq", "U32\n"),
        ("config", "in", ["absent", "missing"]),
        ("bits", "eq", 4.0),
        ("bits", "eq", [4]),
        ("bits", "in", 4),
        ("bits", "in", [True]),
        ("tie_word_embeddings", "in", [False, 1]),
        ("tie_word_embeddings", "eq", 0),
        ("tie_word_embeddings", "lte", True),
    ],
)
def test_domain_boundaries(field: str, op: str, value: JsonValue) -> None:
    """No bool/integer conversion, non-ASCII tokens or implicit array coercion."""
    with pytest.raises(ValueError):
        CompatibilityProfile.parse(_rule(field, op, value))


def test_size_limits() -> None:
    """Check both inclusive count limits and the independent extension byte budget."""

    def profile(count: int, tests: int) -> JsonValue:
        predicates: list[JsonValue] = [
            {"field": "layers", "op": "gte", "value": n + 1} for n in range(tests)
        ]
        alternatives: list[JsonValue] = [{"all": predicates} for _ in range(count)]
        return {"schema_version": 1, "profiles": alternatives}

    CompatibilityProfile.parse(profile(16, 1))
    CompatibilityProfile.parse(profile(1, 32))
    for invalid in (profile(17, 1), profile(1, 33), profile(16, 32)):
        with pytest.raises(ValueError):
            CompatibilityProfile.parse(invalid)


def test_strict_observations_and_boolean_membership() -> None:
    """Keep false distinct from unknown and from the integer zero."""
    rule = _rule("tie_word_embeddings", "in", [False])
    assert (
        evaluate_compatibility_profile(rule, {"tie_word_embeddings": False}).result
        == "compatible"
    )
    assert evaluate_compatibility_profile(rule, {}).result == "unknown"
    with pytest.raises(ValueError):
        evaluate_compatibility_profile(rule, {"tie_word_embeddings": 0})
    with pytest.raises(ValueError):
        evaluate_compatibility_profile(_rule(), {"bits": True})


def test_reject_ambiguous_descriptor_bytes_before_normalization() -> None:
    """Strict offline parsing sees duplicate keys and repeated required markers."""
    descriptor = _descriptor(required=[_MARKER], extensions={_MARKER: _rule()})
    raw = descriptor.model_dump_json().encode()
    assert parse_profiled_descriptor(raw) == descriptor
    with pytest.raises(ValueError, match="duplicate descriptor key"):
        parse_profiled_descriptor(
            raw.replace(b'"field":', b'"field":"layers","field":', 1)
        )
    with pytest.raises(ValueError, match="duplicate compatibility requirement"):
        parse_profiled_descriptor(
            raw.replace(
                b'"required_features":[',
                b'"required_features":["foxlight.compatibility_v1",',
                1,
            )
        )


def test_future_reader_requirement_keeps_its_identity() -> None:
    """An unavailable v2 profile does not report a missing v1 reader."""
    future = "foxlight.compatibility_v2"
    descriptor = _descriptor(required=[future], extensions={future: _rule()})
    outcome = negotiate_profiled_operation(descriptor, "chat")
    assert outcome.negotiated.missing_required_features == {future}
    assert outcome.profile is None


def _inspection_rule(flag: JsonValue) -> dict[str, JsonValue]:
    return {
        "schema_version": 1,
        "requires_inspection": flag,
        "profiles": [
            {"all": [{"field": "bits", "op": "eq", "value": 4}]},
            {"all": [{"field": "model_type", "op": "eq", "value": "text_v2"}]},
        ],
    }


@pytest.mark.parametrize("flag", [False, 1, 1.0, 0, "true", None, {}, []])
def test_inspection_flag_only_allows_literal_true(flag: JsonValue) -> None:
    """Reject coercible booleans and false when inspection is explicitly requested."""
    with pytest.raises(ValueError):
        CompatibilityProfile.parse(_inspection_rule(flag))


def test_inspection_declaration_and_alternatives() -> None:
    """Require descriptor support and let contradictions veto even mandatory inspection."""
    rule = _inspection_rule(True)
    unavailable = _descriptor(required=[_MARKER], extensions={_MARKER: rule})
    assert not negotiate_profiled_operation(unavailable, "chat").negotiated.supported
    permitted = _descriptor(
        required=[_MARKER], extensions={_MARKER: rule}, inspect=True
    )
    op = negotiate_profiled_operation(permitted, "chat")
    assert op.negotiated.supported and op.profile and op.profile.requires_inspection
    assert _MARKER not in op.negotiated.negotiated_features
    # An incomplete alternative cannot obscure a fully matched one.
    matched = op.profile.evaluate({"model_type": "text_v2"})
    assert (
        matched.result == "unknown"
        and matched.reason_code == "profile_inspection_required"
    )
    missing = op.profile.evaluate({"bits": 6, "architecture": "text_v2"})
    assert (
        missing.result == "unknown" and missing.reason_code == "profile_facts_missing"
    )
    incompatible = op.profile.evaluate({"bits": 6, "model_type": "Text_v2"})
    assert incompatible.result == "incompatible"
    assert incompatible.reason_code == "profile_contradiction"
    legacy = CompatibilityProfile.parse(_rule("model_type", "eq", "text_v2"))
    assert not legacy.requires_inspection
    assert "requires_inspection" not in legacy.model_dump()
    assert legacy.evaluate({"architecture": "text_v2"}).result == "unknown"
    assert legacy.evaluate({"model_type": "text_v2"}).result == "compatible"
