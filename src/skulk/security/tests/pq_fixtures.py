"""Test-only post-quantum keys, companions and policies.

Every private key here is derived from a public string, so anyone can sign
with it. Nothing real may ever trust these keys.
"""

import base64
import hashlib
import json

from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from skulk.security.pq_companion import (
    POLICY_PATH,
    PqRoot,
    context_bytes,
    signed_message,
)


def fixture_key(label: str) -> MLDSA65PrivateKey:
    """A deterministic TEST ONLY ML-DSA-65 key."""
    return MLDSA65PrivateKey.from_seed_bytes(
        hashlib.sha256(b"foxlight pq TEST ONLY key: " + label.encode()).digest()
    )


def key_id(key: MLDSA65PrivateKey) -> str:
    """The companion key ID of a test key."""
    return hashlib.sha256(key.public_key().public_bytes_raw()).hexdigest()


def public_b64(key: MLDSA65PrivateKey) -> str:
    """The base64 raw public key of a test key."""
    return base64.b64encode(key.public_key().public_bytes_raw()).decode()


def companion(
    name: str, data: bytes, key: MLDSA65PrivateKey, *, policy: bool = False
) -> bytes:
    """A one-signature companion for `data` served as `name`."""
    signature = key.sign(
        signed_message(name, data), context_bytes("policy" if policy else "companion")
    )
    return json.dumps(
        {
            "format": "foxlight-pq-companion-v1",
            "name": name,
            "signatures": [
                {
                    "algorithm": "ml-dsa-65",
                    "keyid": key_id(key),
                    "sig": base64.b64encode(signature).decode(),
                }
            ],
        }
    ).encode()


def fixture_root(feed: str) -> PqRoot:
    """A post-quantum root for `feed` holding the test key "root"."""
    root = fixture_key("root")
    return PqRoot.model_validate(
        {
            "format": "skulk-pq-root-v1",
            "feed": feed,
            "threshold": 1,
            "keys": {
                key_id(root): {"algorithm": "ml-dsa-65", "public": public_b64(root)}
            },
        }
    )


def signed_policy(
    feed: str, *, required: bool, version: int = 1, timestamp: bool = True
) -> tuple[bytes, bytes]:
    """A policy for `feed`, signed by the test root, and its companion.

    The test key "online" holds every online role.
    """
    root, online = fixture_key("root"), fixture_key("online")
    role = {"keyids": [key_id(online)], "threshold": 1}
    roles: dict[str, object] = {
        "root": {"keyids": [key_id(root)], "threshold": 1},
        "targets": role,
        "snapshot": role,
        "publisher": role,
    }
    if timestamp:
        roles["timestamp"] = role
    data = json.dumps(
        {
            "format": "foxlight-pq-policy-v1",
            "feed": feed,
            "version": version,
            "expires": "2031-01-01T00:00:00Z",
            "required": required,
            "keys": {
                key_id(root): {"algorithm": "ml-dsa-65", "public": public_b64(root)},
                key_id(online): {
                    "algorithm": "ml-dsa-65",
                    "public": public_b64(online),
                },
            },
            "roles": roles,
        }
    ).encode()
    return data, companion(POLICY_PATH, data, root, policy=True)
