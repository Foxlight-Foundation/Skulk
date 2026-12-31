"""Tests for per-feed post-quantum enforcement: floors, the latch, outcomes."""

import base64
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
from loguru import logger

from skulk.security.pq_companion import (
    POLICY_PATH,
    PqCompanionError,
    PqRoot,
    context_bytes,
    signed_message,
)
from skulk.security.pq_feed import (
    PqFeedGuard,
    PqFeedState,
    PqRequiredError,
    PqRollbackError,
    check_document,
    decide_policy,
)

FEED = "registry.foxlight.ai"
NOW = datetime(2027, 1, 15, tzinfo=UTC)


def _key(label: str) -> MLDSA65PrivateKey:
    return MLDSA65PrivateKey.from_seed_bytes(
        hashlib.sha256(b"foxlight pq TEST ONLY key: " + label.encode()).digest()
    )


def _kid(key: MLDSA65PrivateKey) -> str:
    return hashlib.sha256(key.public_key().public_bytes_raw()).hexdigest()


def _pub(key: MLDSA65PrivateKey) -> str:
    return base64.b64encode(key.public_key().public_bytes_raw()).decode()


def _companion(
    name: str, data: bytes, key: MLDSA65PrivateKey, purpose: str = "companion"
) -> bytes:
    sig = key.sign(
        signed_message(name, data),
        context_bytes("policy" if purpose == "policy" else "companion"),
    )
    return json.dumps(
        {
            "format": "foxlight-pq-companion-v1",
            "name": name,
            "signatures": [
                {
                    "algorithm": "ml-dsa-65",
                    "keyid": _kid(key),
                    "sig": base64.b64encode(sig).decode(),
                }
            ],
        }
    ).encode()


def _root() -> PqRoot:
    root = _key("root")
    return PqRoot.model_validate(
        {
            "format": "skulk-pq-root-v1",
            "feed": FEED,
            "threshold": 1,
            "keys": {_kid(root): {"algorithm": "ml-dsa-65", "public": _pub(root)}},
        }
    )


def _policy(
    version: int = 1,
    required: bool = False,
    expires: str = "2031-01-01T00:00:00Z",
    timestamp: bool = False,
) -> tuple[bytes, bytes]:
    root, online = _key("root"), _key("online")
    roles: dict[str, object] = {
        "root": {"keyids": [_kid(root)], "threshold": 1},
        "targets": {"keyids": [_kid(online)], "threshold": 1},
        "snapshot": {"keyids": [_kid(online)], "threshold": 1},
    }
    if timestamp:
        roles["timestamp"] = {"keyids": [_kid(online)], "threshold": 1}
    data = json.dumps(
        {
            "format": "foxlight-pq-policy-v1",
            "feed": FEED,
            "version": version,
            "expires": expires,
            "required": required,
            "keys": {
                _kid(root): {"algorithm": "ml-dsa-65", "public": _pub(root)},
                _kid(online): {"algorithm": "ml-dsa-65", "public": _pub(online)},
            },
            "roles": roles,
        }
    ).encode()
    return data, _companion(POLICY_PATH, data, root, "policy")


TARGETS = b'{"signed": {"_type": "targets", "version": 9}}'


def _state(**values: object) -> PqFeedState:
    return PqFeedState.model_validate({"feed": FEED, **values})


def test_first_valid_policy_advances_the_floor() -> None:
    decision = decide_policy(_state(), _root(), *_policy(version=3), NOW)
    assert decision.outcome == "verified"
    assert decision.state.highest_policy_version == 3
    assert decision.state.required is False


def test_older_policy_is_a_rollback_even_when_optional() -> None:
    with pytest.raises(PqRollbackError):
        decide_policy(
            _state(highest_policy_version=4), _root(), *_policy(version=3), NOW
        )


def test_required_latches_and_survives_a_later_false() -> None:
    latched = decide_policy(
        _state(), _root(), *_policy(version=1, required=True), NOW
    ).state
    later = decide_policy(
        latched, _root(), *_policy(version=2, required=False), NOW
    ).state
    assert later.required is True


def test_expired_policy_is_treated_as_missing_but_keeps_the_latch() -> None:
    decision = decide_policy(
        _state(required=True, highest_policy_version=1),
        _root(),
        *_policy(version=2, expires="2027-01-01T00:00:00Z"),
        NOW,
    )
    assert decision.policy is None
    assert decision.outcome == "policy_expired"
    assert decision.state.required is True
    assert decision.state.highest_policy_version == 1


def test_badly_signed_policy_is_invalid_not_trusted() -> None:
    data, _ = _policy()
    forged = _companion(POLICY_PATH, data, _key("online"), "policy")
    decision = decide_policy(_state(), _root(), data, forged, NOW)
    assert decision.outcome == "policy_invalid"
    assert decision.policy is None


def test_document_outcomes_under_an_optional_policy() -> None:
    state = _state()
    policy = decide_policy(state, _root(), *_policy(), NOW).policy
    good = _companion("9.targets.json", TARGETS, _key("online"))
    assert (
        check_document(
            state, policy, "verified", "targets", "9.targets.json", TARGETS, good
        ).outcome
        == "verified"
    )
    missing = check_document(
        state, policy, "verified", "targets", "9.targets.json", TARGETS, None
    )
    assert (missing.outcome, missing.enforced) == ("companion_missing", False)
    wrong = _companion("9.targets.json", TARGETS, _key("stranger"))
    assert (
        check_document(
            state, policy, "verified", "targets", "9.targets.json", TARGETS, wrong
        ).outcome
        == "companion_invalid"
    )
    assert (
        check_document(
            state, policy, "verified", "timestamp", "timestamp.json", b"{}", None
        ).outcome
        == "role_unassigned"
    )


def _guard(tmp_path: Path) -> PqFeedGuard:
    state_dir = tmp_path / "pq"
    state_dir.mkdir(mode=0o700)
    return PqFeedGuard(_root(), state_dir / "registry.json", clock=lambda: NOW)


def test_guard_reports_optional_failures_without_raising(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    records: list[str] = []
    sink = logger.add(lambda message: records.append(message.record["level"].name))
    try:
        guard.accept_policy(None, None)
        outcome = guard.check("targets", "9.targets.json", TARGETS, None).outcome
    finally:
        logger.remove(sink)
    assert outcome == "no_policy"
    # No policy is the normal state before a feed publishes one: debug only.
    assert "WARNING" not in records


def test_guard_refuses_everything_unverified_once_required(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.accept_policy(*_policy(required=True, timestamp=True))
    good = _companion("9.targets.json", TARGETS, _key("online"))
    assert guard.check("targets", "9.targets.json", TARGETS, good).outcome == "verified"
    with pytest.raises(PqRequiredError):
        guard.check("targets", "9.targets.json", TARGETS, None)
    with pytest.raises(PqRequiredError):
        guard.check("timestamp", "timestamp.json", b"{}", None)
    tampered = TARGETS.replace(b"9", b"8")
    with pytest.raises(PqRequiredError):
        guard.check("targets", "9.targets.json", tampered, good)


def test_guard_persists_the_latch_across_restarts(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.accept_policy(*_policy(version=5, required=True))
    restarted = PqFeedGuard(
        _root(), tmp_path / "pq" / "registry.json", clock=lambda: NOW
    )
    assert restarted.required is True
    assert restarted.state.highest_policy_version == 5
    with pytest.raises(PqRequiredError):
        restarted.accept_policy(None, None)
    with pytest.raises(PqRollbackError):
        restarted.accept_policy(*_policy(version=4, required=True))


def test_guard_state_file_is_owner_only(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.accept_policy(*_policy(version=2))
    mode = os.stat(tmp_path / "pq" / "registry.json").st_mode & 0o777
    assert mode == 0o600


def test_guard_refuses_a_damaged_state_file(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.accept_policy(*_policy(version=2, required=True))
    path = tmp_path / "pq" / "registry.json"
    path.write_bytes(b"not json")
    with pytest.raises(PqCompanionError, match="unreadable"):
        PqFeedGuard(_root(), path, clock=lambda: NOW)
