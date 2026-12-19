"""Independent selection hashes and optional signed summary binding."""

from pathlib import Path
from typing import TypedDict

import pytest
from pydantic import JsonValue, TypeAdapter

from skulk.engines.artifact_facts import (
    ArtifactBinding,
    ArtifactSelection,
    read_artifact_facts,
)
from skulk.engines.compatibility_profiles import evaluate_compatibility_profile
from skulk.extensions.runtime_artifacts import canonical_json


class _Selection(TypedDict):
    name: str
    selection: dict[str, JsonValue]


class _Case(_Selection):
    expected: str
    artifact_facts: dict[str, JsonValue]


class _Examples(TypedDict):
    schema_version: int
    cases: list[_Case]
    invalid_selections: list[_Selection]


_EXAMPLES = TypeAdapter(_Examples).validate_json(
    Path(__file__).with_name("selection-v1.json").read_bytes(), strict=True
)
_LEGACY = _EXAMPLES["cases"][0]
_CARD_ID = "card_" + "a" * 52
_BUNDLE_ID = "bundle_" + "b" * 52


def _binding(case: _Case) -> ArtifactBinding:
    selection = ArtifactSelection.model_validate_json(canonical_json(case["selection"]))
    return ArtifactBinding.from_selection(
        selection,
        card_id=_CARD_ID,
        bundle_id=_BUNDLE_ID if case["name"] == "nested_index" else None,
    )


@pytest.mark.parametrize(
    "case", [pytest.param(c, id=c["name"]) for c in _EXAMPLES["cases"]]
)
def test_selection_digest_and_summary(case: _Case) -> None:
    """Recompute each digest from the complete selection, independent of the summary."""
    assert _EXAMPLES["schema_version"] == 1
    binding = _binding(case)
    assert binding.selection_sha256 == case["expected"]
    evidence = read_artifact_facts(case["artifact_facts"], expected=binding)
    assert evidence.reason_code is None
    assert evidence.evidence_sha256
    assert evidence.facts == {"config": "present", "hidden_size": 2048}


@pytest.mark.parametrize(
    "case", [pytest.param(c, id=c["name"]) for c in _EXAMPLES["invalid_selections"]]
)
def test_invalid_selection(case: _Selection) -> None:
    """Never repair an ambiguous or invalid source manifest into a selection."""
    with pytest.raises(ValueError):
        ArtifactSelection.model_validate_json(canonical_json(case["selection"]))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("path", "dir/\u0080"),
        ("path", "dir/\u007f"),
        ("size_bytes", -1),
        ("size_bytes", 2**53),
        ("size_bytes", 2.0),
        ("object_id", "sha256:" + "A" * 64),
        ("object_id", "git-sha1:" + "1" * 39),
        ("extra", "ignored"),
    ],
)
def test_selection_member_bounds(field: str, value: JsonValue) -> None:
    """Only canonical paths, safe integer sizes and exact content IDs are accepted."""
    member: dict[str, JsonValue] = {
        "path": "model",
        "size_bytes": 1,
        "object_id": "sha256:" + "a" * 64,
    }
    member[field] = value
    selection: dict[str, JsonValue] = {**_LEGACY["selection"], "files": [member]}
    with pytest.raises(ValueError):
        ArtifactSelection.model_validate_json(canonical_json(selection))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("card_id", "card_" + "c" * 52),
        ("repository", "Example/demo"),
        ("revision", "b" * 40),
        ("root", "alternate"),
        ("selected_file", "model.safetensors"),
        ("bundle_id", _BUNDLE_ID),
        ("selection_sha256", "0" * 64),
    ],
)
def test_mismatched_binding_contributes_no_evidence(field: str, value: str) -> None:
    """A stale summary can neither admit nor exclude the current selection."""
    record = _LEGACY["artifact_facts"]
    binding = record["binding"]
    assert isinstance(binding, dict)
    stale: dict[str, JsonValue] = {**record, "binding": {**binding, field: value}}
    evidence = read_artifact_facts(stale, expected=_binding(_LEGACY))
    assert evidence.reason_code == "facts_unbound"
    assert not evidence.facts
    assert evidence.evidence_sha256 is None
    for width in (2048, 4096):
        verdict = evaluate_compatibility_profile(
            {
                "schema_version": 1,
                "profiles": [
                    {"all": [{"field": "hidden_size", "op": "eq", "value": width}]}
                ],
            },
            evidence.facts,
        )
        assert verdict.result == "unknown"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", True),
        ("extractor_version", 2),
        ("extractor_version", 1.0),
        ("support", True),
        ("complete_components", ["config", "config"]),
        ("complete_components", ["unknown"]),
        ("facts", {"repository": "new"}),
        ("facts", {"bits": True}),
        ("facts", {"bits": 4.0}),
        ("facts", {"gate_bits": "8"}),
        ("facts", {"tie_word_embeddings": 1}),
        ("facts", {"tokenizer": "absent"}),
        ("facts", {"architecture": "x" * 8192}),
        ("facts", {"layers": None}),
    ],
)
def test_invalid_summary_is_ignored_atomically(field: str, value: JsonValue) -> None:
    """Isolate optional evidence failures from the rest of the catalog."""
    record = {**_LEGACY["artifact_facts"], field: value}
    evidence = read_artifact_facts(record, expected=_binding(_LEGACY))
    assert evidence.reason_code == "facts_invalid"
    assert not evidence.facts
    assert evidence.evidence_sha256 is None


def test_ambiguous_or_missing_evidence() -> None:
    """A record cannot establish its own loader root, even for a legacy card."""
    record = _LEGACY["artifact_facts"]
    assert read_artifact_facts(record, expected=None).reason_code == "facts_unbound"
    assert (
        read_artifact_facts(None, expected=_binding(_LEGACY)).reason_code
        == "facts_missing"
    )


def test_summary_hash_binds_observations_and_coverage() -> None:
    """Revised metadata changes the evidence digest even with unchanged artifact bytes."""
    binding = _binding(_LEGACY)
    record = _LEGACY["artifact_facts"]
    original = read_artifact_facts(record, expected=binding)
    edited: dict[str, JsonValue] = {
        **record,
        "facts": {
            "config": "absent",
            "tie_word_embeddings": False,
            "bits": 4,
            "gate_bits": 8,
        },
    }
    revised = read_artifact_facts(edited, expected=binding)
    assert revised.facts == edited["facts"]
    assert revised.facts["tie_word_embeddings"] is False
    assert (
        revised.evidence_sha256 and revised.evidence_sha256 != original.evidence_sha256
    )
    expanded = read_artifact_facts(
        {**edited, "complete_components": ["config", "tokenizer"]}, expected=binding
    )
    assert expanded.facts == revised.facts
    assert (
        expanded.evidence_sha256 and expanded.evidence_sha256 != revised.evidence_sha256
    )


def test_verified_packaging_is_separate_from_the_container() -> None:
    """An optional observation cannot override the signed envelope format."""
    binding = _binding(_LEGACY)
    summary = _LEGACY["artifact_facts"]
    projected = read_artifact_facts(summary, expected=binding, artifact_format="mlx")
    assert projected.facts["format"] == "mlx"
    assert "container" not in projected.facts
    conflict = read_artifact_facts(
        {**summary, "facts": {"format": "safetensors", "hidden_size": 2048}},
        expected=binding,
        artifact_format="mlx",
    )
    assert conflict.reason_code == "facts_unbound"
    assert not conflict.facts


def test_root_model_type_is_independent_of_architecture() -> None:
    """Keep the root loader discriminator distinct from the nested text architecture."""
    binding = _binding(_LEGACY)
    summary = _LEGACY["artifact_facts"]
    old = read_artifact_facts(
        {**summary, "facts": {"architecture": "text"}}, expected=binding
    )
    assert "model_type" not in old.facts
    evidence = read_artifact_facts(
        {**summary, "facts": {"architecture": "text", "model_type": "whole_model"}},
        expected=binding,
    )
    assert evidence.facts == {"architecture": "text", "model_type": "whole_model"}
    assert evidence.evidence_sha256 and evidence.evidence_sha256 != old.evidence_sha256
    for invalid in ("", "contains spaces", "x" * 65, 128, True):
        assert not read_artifact_facts(
            {**summary, "facts": {"model_type": invalid}}, expected=binding
        ).facts
