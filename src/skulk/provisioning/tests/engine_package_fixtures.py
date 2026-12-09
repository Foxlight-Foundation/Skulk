"""Shared builders for engine package tests: valid claims and their signed envelope."""

import json

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import JsonValue

from skulk.extensions.runtime_artifacts import canonical_json
from skulk.provisioning.engine_packages import ENGINE_SIGNATURE_DOMAIN

NOW = 1_800_000_000
PUBLISHER = "foxlight-engines"
ARCHIVE_SHA256 = "a" * 64
ADAPTER_SHA256 = "b" * 64
REQUIREMENT_SHA256 = "c" * 64
DESCRIPTOR_SHA256 = "e" * 64

Claims = dict[str, JsonValue]
ClaimPath = tuple[str | int, ...]


def public_hex(key: Ed25519PrivateKey) -> str:
    """The raw public key as the trust document writes it."""
    return (
        key.public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        .hex()
    )


def engine_claims() -> Claims:
    """Valid claims for a TensorFold build on Strix Halo, valid around ``NOW``."""
    return {
        "schema_version": 1,
        "engine_id": "foxlight.tensorfold",
        "publisher": PUBLISHER,
        "engine_version": "1.3.2",
        "generation": 1,
        "platform": "linux-glibc-x86_64",
        "lane": "rocm",
        "compute_targets": ["gfx1151"],
        "skulk_versions": ">=2.0.3,<3",
        "control_protocol": {"minimum": 1, "maximum": 2},
        "archive": {
            "filename": "tensorfold-1.3.2-linux-x86_64-gfx1151.tar.xz",
            "size": 23_939_744,
            "sha256": ARCHIVE_SHA256,
            "unpacked_size": 27_000_000,
            "executable": "bin/tensorfold-native",
        },
        "adapter": {
            "filename": "adapter.py",
            "size": 4096,
            "sha256": ADAPTER_SHA256,
            "kind": "python",
            "python_requires": ">=3.12",
        },
        "external_requirements": [
            {
                "name": "rocm-sdk-core",
                "version": "10.0.0",
                "filename": "rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl",
                "size": 900_000_000,
                "sha256": REQUIREMENT_SHA256,
                "url": "https://example.invalid/rocm/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl",
            }
        ],
        "conservative_overhead_bytes": 2 * 1024**3,
        "provenance": {
            "repository": "ashhart/TensorFold",
            "version": "1.3.2",
            "source_commit": "b472b9f84ca9505d1d31020bed8fb4b5c7fdc33a",
            "built_by": "publisher",
        },
        "issued_at": NOW - 60,
        "expires_at": NOW + 86_400,
    }


def engine_descriptor_v2() -> Claims:
    """Valid Schema 2 descriptor document for a TensorFold safetensors build."""
    return {
        "schema_version": 2,
        "operations": {
            "chat": {
                "interface_version": 2,
                "features": ["text", "usage", "reasoning"],
                "required_features": ["text"],
                "max_parallel_streams": 4,
                "extensions": {"foxlight.stream_framing": "sse-v2"},
            }
        },
        "artifact_formats": ["safetensors"],
        "architectures": ["llama", "qwen2", "qwen3", "gemma3"],
        "allow_unlisted_architectures": False,
        "encodings": ["bf16", "fp16", "fp8", "awq_4bit"],
        "excluded_encodings": ["nf4"],
        "structural_requirements": [],
        "excluded_structural_features": [],
        "required_components": ["tokenizer"],
        "runtime_requirements": {
            "min_driver_version": "6.3",
            "instruction_sets": ["avx2"],
            "requires_unified_memory": False,
        },
        "options_schema": {
            "type": "object",
            "title": "TensorFold options",
            "additionalProperties": False,
            "properties": {
                "kv_cache_dtype": {
                    "type": "string",
                    "enum": ["auto", "fp16", "fp8"],
                    "default": "auto",
                    "description": "KV cache storage type.",
                },
                "max_num_seqs": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 64,
                    "default": 4,
                },
                "prefill": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "chunk_tokens": {
                            "type": "integer",
                            "minimum": 128,
                            "maximum": 32768,
                            "default": 2048,
                        },
                        "pinned_host_buffers": {
                            "type": "boolean",
                            "default": True,
                        },
                    },
                },
            },
        },
        "option_defaults": {
            "kv_cache_dtype": "auto",
            "max_num_seqs": 4,
            "prefill": {"chunk_tokens": 2048, "pinned_host_buffers": True},
        },
        "inspect": {"supported": True, "timeout_seconds": 10},
        "prepare": {
            "supported": True,
            "max_bytes": 2 * 1024**3,
            "timeout_seconds": 120,
        },
        "extensions": {"foxlight.release_track": "ep04"},
    }


def engine_claims_v2(descriptor: Claims | None = None) -> tuple[Claims, bytes]:
    """Valid Manifest Schema 2 claims and their matching canonical descriptor bytes."""
    descriptor_doc = engine_descriptor_v2() if descriptor is None else descriptor
    raw_descriptor = canonical_json(descriptor_doc)
    import hashlib

    claims = engine_claims()
    claims["schema_version"] = 2
    claims["skulk_versions"] = ">=2.5.0,<3"
    claims["control_protocol"] = {"minimum": 2, "maximum": 2}
    claims["descriptor"] = {
        "filename": "descriptor.json",
        "size": len(raw_descriptor),
        "sha256": hashlib.sha256(raw_descriptor).hexdigest(),
    }
    return claims, raw_descriptor


def engine_signature(
    key: Ed25519PrivateKey,
    claims: Claims,
    *,
    domain: bytes = ENGINE_SIGNATURE_DOMAIN,
) -> str:
    """Sign the claims as a publisher does, under the given domain prefix."""
    return key.sign(domain + canonical_json(claims)).hex()


def engine_envelope(claims: Claims, signature: str) -> bytes:
    """The signed document: claims beside a detached signature."""
    return json.dumps({"engine": claims, "signature": signature}).encode()


def sign_engine_claims(
    key: Ed25519PrivateKey,
    claims: Claims,
    *,
    domain: bytes = ENGINE_SIGNATURE_DOMAIN,
) -> bytes:
    """A complete signed manifest document."""
    return engine_envelope(claims, engine_signature(key, claims, domain=domain))
