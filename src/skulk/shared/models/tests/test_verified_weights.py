"""Tests for Skulk Core's Verify-Before-Load v1 pre-load admission gate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from skulk.shared.models.remote_code_approval import MODEL_TRUST_FAILURE_MARKER
from skulk.shared.models.verified_weights import (
    AdmissionDecision,
    AdmissionMode,
    VerifiedWeightsError,
    verify_model_directory_for_load,
)
from skulk.store.config import (
    SkulkConfig,
    VerifiedWeightsConfig,
    without_unset_sections,
)


@dataclass(frozen=True)
class _FakeReceipt:
    allowed: bool
    decision: AdmissionDecision
    reason_code: str | None
    detail: str
    authority_class: str = "publisher-release"
    manifest_id: str | None = "a" * 64
    policy_version: int = 1


def test_disabled_or_unset_config_is_zero_overhead_noop(tmp_path: Path) -> None:
    cfg_unset = SkulkConfig()
    res_unset = verify_model_directory_for_load(tmp_path, config=cfg_unset)
    assert res_unset.allowed is True
    assert res_unset.mode == "disabled"
    assert res_unset.decision == "allow"

    cfg_disabled = SkulkConfig(verified_weights=VerifiedWeightsConfig(mode="disabled"))
    res_disabled = verify_model_directory_for_load(tmp_path, config=cfg_disabled)
    assert res_disabled.allowed is True
    assert res_disabled.mode == "disabled"

    # Unset section stays omitted from serialized config YAML.
    assert "verified_weights" not in str(
        without_unset_sections(cfg_unset.model_dump(mode="json"))
    )


def test_active_config_requires_policy_path() -> None:
    with pytest.raises(ValidationError):
        VerifiedWeightsConfig(mode="enforce", policy_path=None)
    with pytest.raises(ValidationError):
        VerifiedWeightsConfig(mode="observe", policy_path="   ")


def test_missing_policy_fails_closed_in_enforce_and_observes_in_observe(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "nonexistent-policy.json"
    enforce_cfg = SkulkConfig(
        verified_weights=VerifiedWeightsConfig(mode="enforce", policy_path=str(missing))
    )
    with pytest.raises(VerifiedWeightsError) as exc_info:
        verify_model_directory_for_load(tmp_path, config=enforce_cfg)
    assert exc_info.value.reason_code == "policy_unavailable"
    assert str(exc_info.value).startswith(f"{MODEL_TRUST_FAILURE_MARKER}:")
    assert "policy_unavailable" in str(exc_info.value)

    observe_cfg = SkulkConfig(
        verified_weights=VerifiedWeightsConfig(mode="observe", policy_path=str(missing))
    )
    observed = verify_model_directory_for_load(tmp_path, config=observe_cfg)
    assert observed.allowed is True
    assert observed.decision == "observe_only"
    assert observed.reason_code == "policy_unavailable"


def test_authentic_and_tampered_abliterated_models_under_enforce_and_observe(
    tmp_path: Path,
) -> None:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text('{"schema_version": "pmf.runtime-policy.v1"}\n')

    enforce_cfg = SkulkConfig(
        verified_weights=VerifiedWeightsConfig(
            mode="enforce", policy_path=str(policy_path), policy_version=2
        )
    )
    observe_cfg = SkulkConfig(
        verified_weights=VerifiedWeightsConfig(
            mode="observe", policy_path=str(policy_path), policy_version=2
        )
    )

    def allow_verifier(
        model_dir: Path,
        policy_bytes: bytes,
        mode: AdmissionMode,
        min_ver: int,
    ) -> _FakeReceipt:
        assert model_dir == tmp_path
        assert policy_bytes
        assert mode == "enforce"
        assert min_ver == 2
        return _FakeReceipt(
            allowed=True,
            decision="allow",
            reason_code=None,
            detail="verified publisher release closure",
            policy_version=2,
        )

    admitted = verify_model_directory_for_load(
        tmp_path, config=enforce_cfg, verifier=allow_verifier
    )
    assert admitted.allowed is True
    assert admitted.decision == "allow"
    assert admitted.authority_class == "publisher-release"

    # Simulated abliteration (tampered_bytes) is refused deterministically in enforce.
    def deny_abliterated(
        _model_dir: Path,
        _policy_bytes: bytes,
        mode: AdmissionMode,
        _min_ver: int,
    ) -> _FakeReceipt:
        return _FakeReceipt(
            allowed=(mode == "observe"),
            decision="observe_only" if mode == "observe" else "deny",
            reason_code="tampered_bytes",
            detail="byte digest mismatch for weights file: model.safetensors",
            policy_version=2,
        )

    with pytest.raises(VerifiedWeightsError) as denied_exc:
        verify_model_directory_for_load(
            tmp_path, config=enforce_cfg, verifier=deny_abliterated
        )
    assert denied_exc.value.reason_code == "tampered_bytes"
    assert isinstance(denied_exc.value, PermissionError)
    assert str(denied_exc.value).startswith(f"{MODEL_TRUST_FAILURE_MARKER}:")

    observed = verify_model_directory_for_load(
        tmp_path, config=observe_cfg, verifier=deny_abliterated
    )
    assert observed.allowed is True
    assert observed.decision == "observe_only"
    assert observed.reason_code == "tampered_bytes"


def test_verifier_backend_exception_fails_closed_in_enforce(tmp_path: Path) -> None:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}\n")
    enforce_cfg = SkulkConfig(
        verified_weights=VerifiedWeightsConfig(
            mode="enforce", policy_path=str(policy_path)
        )
    )

    def broken_verifier(
        _model_dir: Path,
        _policy_bytes: bytes,
        _mode: AdmissionMode,
        _min_ver: int,
    ) -> _FakeReceipt:
        raise RuntimeError("verifier unavailable")

    with pytest.raises(VerifiedWeightsError) as exc_info:
        verify_model_directory_for_load(
            tmp_path, config=enforce_cfg, verifier=broken_verifier
        )
    assert exc_info.value.reason_code == "policy_unavailable"
