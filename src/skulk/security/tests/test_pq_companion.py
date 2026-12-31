"""Tests for post-quantum companion and policy verification.

The fixtures are the shared `foxlight-pq-companion-v1` test vectors, also
checked by the registry, the store publisher and the relay's RustCrypto
verifier. Their keys are derived from public strings: TEST ONLY.
"""

import base64
import hashlib
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.mldsa import (
    MLDSA65PrivateKey,
    MLDSA65PublicKey,
)
from pydantic import BaseModel, ConfigDict, TypeAdapter

from skulk.security.pq_companion import (
    POLICY_PATH,
    PqCompanionError,
    PqRoot,
    context_bytes,
    load_embedded_root,
    parse_policy,
    signed_message,
    verify_companion,
    verify_policy,
)

FIXTURES = Path(__file__).with_name("fixtures")


def _test_key(label: str) -> MLDSA65PrivateKey:
    seed = hashlib.sha256(b"foxlight pq TEST ONLY key: " + label.encode()).digest()
    return MLDSA65PrivateKey.from_seed_bytes(seed)


def _keyid(key: MLDSA65PrivateKey | MLDSA65PublicKey) -> str:
    public = key.public_key() if isinstance(key, MLDSA65PrivateKey) else key
    return hashlib.sha256(public.public_bytes_raw()).hexdigest()


def _public_b64(key: MLDSA65PrivateKey) -> str:
    return base64.b64encode(key.public_key().public_bytes_raw()).decode()


class _VectorKey(BaseModel):
    model_config = ConfigDict(extra="ignore")

    keyid: str
    public_b64: str


def _vector_keys() -> dict[str, MLDSA65PublicKey]:
    keys = TypeAdapter(dict[str, _VectorKey]).validate_json(
        (FIXTURES / "test-keys.json").read_bytes()
    )
    return {
        entry.keyid: MLDSA65PublicKey.from_public_bytes(
            base64.b64decode(entry.public_b64)
        )
        for label, entry in keys.items()
        if label in ("A", "B")
    }


def _companion(
    name: str, data: bytes, keys: list[MLDSA65PrivateKey], context: str
) -> bytes:
    message = signed_message(name, data)
    document = {
        "format": "foxlight-pq-companion-v1",
        "name": name,
        "signatures": [
            {
                "algorithm": "ml-dsa-65",
                "keyid": _keyid(key),
                "sig": base64.b64encode(
                    key.sign(
                        message,
                        context_bytes("policy" if context == "policy" else "companion"),
                    )
                ).decode(),
            }
            for key in keys
        ],
    }
    return json.dumps(document).encode()


def _test_root(feed: str = "registry.foxlight.ai") -> PqRoot:
    root_key = _test_key("root")
    return PqRoot.model_validate(
        {
            "format": "skulk-pq-root-v1",
            "feed": feed,
            "threshold": 1,
            "keys": {
                _keyid(root_key): {
                    "algorithm": "ml-dsa-65",
                    "public": _public_b64(root_key),
                }
            },
        }
    )


def _policy_bytes(**overrides: object) -> bytes:
    root_key, online = _test_key("root"), _test_key("online")
    document: dict[str, object] = {
        "format": "foxlight-pq-policy-v1",
        "feed": "registry.foxlight.ai",
        "version": 1,
        "expires": "2031-01-01T00:00:00Z",
        "required": False,
        "keys": {
            _keyid(root_key): {
                "algorithm": "ml-dsa-65",
                "public": _public_b64(root_key),
            },
            _keyid(online): {"algorithm": "ml-dsa-65", "public": _public_b64(online)},
        },
        "roles": {
            "root": {"keyids": [_keyid(root_key)], "threshold": 1},
            "targets": {"keyids": [_keyid(online)], "threshold": 1},
            "snapshot": {"keyids": [_keyid(online)], "threshold": 1},
        },
    }
    document.update(overrides)
    return json.dumps(document, sort_keys=True).encode()


def _signed_policy(**overrides: object) -> tuple[bytes, bytes]:
    data = _policy_bytes(**overrides)
    return data, _companion(POLICY_PATH, data, [_test_key("root")], "policy")


def test_shared_vectors_verify_at_threshold_two() -> None:
    keys = _vector_keys()
    for name in ("7.root.json", "catalog/catalog-v3.json"):
        data = (FIXTURES / "files" / name).read_bytes()
        companion = (FIXTURES / "files" / f"{name}.mldsa").read_bytes()
        assert verify_companion(name, data, companion, keys, 2) == frozenset(keys)


@pytest.mark.parametrize(
    ("name", "data_path", "companion_path", "threshold"),
    [
        (
            "7.root.json",
            "negative/tampered-file.7.root.json",
            "files/7.root.json.mldsa",
            1,
        ),
        (
            "catalog/catalog-v3.json",
            "files/catalog/catalog-v3.json",
            "files/7.root.json.mldsa",
            1,
        ),
        (
            "catalog/catalog-v3.json",
            "files/catalog/catalog-v3.json",
            "negative/renamed-companion.json",
            1,
        ),
        (
            "7.root.json",
            "files/7.root.json",
            "negative/stranger-signed.7.root.json.mldsa",
            1,
        ),
        (
            "7.root.json",
            "files/7.root.json",
            "negative/duplicate-signer.7.root.json.mldsa",
            2,
        ),
        (
            "7.root.json",
            "files/7.root.json",
            "negative/wrong-context.7.root.json.mldsa",
            1,
        ),
    ],
    ids=[
        "tampered",
        "other-file",
        "renamed",
        "stranger",
        "duplicate-counts-once",
        "wrong-context",
    ],
)
def test_shared_negative_vectors_are_refused(
    name: str, data_path: str, companion_path: str, threshold: int
) -> None:
    with pytest.raises(PqCompanionError):
        verify_companion(
            name,
            (FIXTURES / data_path).read_bytes(),
            (FIXTURES / companion_path).read_bytes(),
            _vector_keys(),
            threshold,
        )


def test_unknown_algorithm_entries_are_ignored_not_trusted() -> None:
    data = (FIXTURES / "files" / "7.root.json").read_bytes()
    original = (FIXTURES / "files" / "7.root.json.mldsa").read_bytes()
    # Rename the algorithm of the first entry only; the second stays ml-dsa-65.
    companion = original.replace(b'"ml-dsa-65"', b'"slh-dsa-sha2-128s"', 1)
    assert companion != original
    assert len(verify_companion("7.root.json", data, companion, _vector_keys(), 1)) == 1
    with pytest.raises(PqCompanionError):
        verify_companion("7.root.json", data, companion, _vector_keys(), 2)


def test_oversized_and_malformed_companions_are_refused() -> None:
    data = (FIXTURES / "files" / "7.root.json").read_bytes()
    with pytest.raises(PqCompanionError, match="too large"):
        verify_companion(
            "7.root.json", data, b" " * (256 * 1024 + 1), _vector_keys(), 1
        )
    with pytest.raises(PqCompanionError, match="not valid"):
        verify_companion("7.root.json", data, b"{}", _vector_keys(), 1)
    with pytest.raises(PqCompanionError, match="single-line"):
        signed_message("a\nb", data)


def test_policy_verifies_against_the_root_and_reads_roles() -> None:
    policy, companion = _signed_policy()
    parsed = verify_policy(policy, companion, _test_root())
    targets = parsed.role_keys("targets")
    assert targets is not None and targets[1] == 1
    assert parsed.role_keys("timestamp") is None


def test_policy_signed_with_companion_context_is_refused() -> None:
    policy = _policy_bytes()
    companion = _companion(POLICY_PATH, policy, [_test_key("root")], "companion")
    with pytest.raises(PqCompanionError):
        verify_policy(policy, companion, _test_root())


def test_policy_signed_by_an_online_key_is_refused() -> None:
    policy = _policy_bytes()
    companion = _companion(POLICY_PATH, policy, [_test_key("online")], "policy")
    with pytest.raises(PqCompanionError):
        verify_policy(policy, companion, _test_root())


def test_policy_for_another_feed_is_refused() -> None:
    policy, companion = _signed_policy(feed="skulkapps.foxlight.ai")
    with pytest.raises(PqCompanionError, match="not registry.foxlight.ai"):
        verify_policy(policy, companion, _test_root())


def test_policy_with_unknown_fields_still_parses() -> None:
    policy, companion = _signed_policy(future_field={"anything": True})
    assert verify_policy(policy, companion, _test_root()).version == 1


def test_policy_naming_undefined_or_mismatched_keys_is_refused() -> None:
    online = _test_key("online")
    with pytest.raises(PqCompanionError, match="undefined key"):
        parse_policy(
            _policy_bytes(
                roles={
                    "root": {"keyids": ["00" * 32], "threshold": 1},
                    "targets": {"keyids": [_keyid(online)], "threshold": 1},
                    "snapshot": {"keyids": [_keyid(online)], "threshold": 1},
                }
            )
        )
    with pytest.raises(PqCompanionError, match="does not match"):
        parse_policy(
            _policy_bytes(
                keys={
                    "ab" * 32: {"algorithm": "ml-dsa-65", "public": _public_b64(online)}
                }
            )
        )


def test_policy_threshold_that_cannot_be_met_is_refused() -> None:
    online = _test_key("online")
    root_key = _test_key("root")
    with pytest.raises(PqCompanionError, match="cannot be met"):
        parse_policy(
            _policy_bytes(
                roles={
                    "root": {"keyids": [_keyid(root_key)], "threshold": 1},
                    "targets": {"keyids": [_keyid(online)], "threshold": 2},
                    "snapshot": {"keyids": [_keyid(online)], "threshold": 1},
                }
            )
        )


def test_policy_expiry_must_carry_a_zone() -> None:
    with pytest.raises(PqCompanionError, match="time zone"):
        parse_policy(_policy_bytes(expires="2031-01-01T00:00:00"))


def test_embedded_roots_match_the_ceremony_fingerprints() -> None:
    # Fingerprints recorded at the 2026-12-04 key ceremony (foxlight-docs
    # initiatives/foxlight-security-posture/root-ceremony). A change here must
    # come with a recorded ceremony.
    expected = {
        "registry": (
            "registry.foxlight.ai",
            "b48220c12f236b496ebcc1eb9784a190a5b8d2245eca4ea89914c46ebf68d50a",
        ),
        "store": (
            "skulkapps.foxlight.ai",
            "0783e08ca7b9023bd758b716bbf968a799f7f7f19f75bc1e4cf31e9d3a51009a",
        ),
    }
    for feed, (name, fingerprint) in expected.items():
        root = load_embedded_root(feed)  # type: ignore[arg-type]
        assert root.feed == name
        assert root.threshold == 1
        assert set(root.trusted_keys()) == {fingerprint}
