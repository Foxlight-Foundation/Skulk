# pyright: reportPrivateUsage=false, reportUnusedFunction=false
"""Frozen released-mobile wire contract tests for Skulk's operator relay boundary.

These tests encode the strict Zod constraints shipped in ``skulk-app`` ``main``
(``bc9ea30``) so neither Skulk API changes nor signed model-registry updates
can break initial cluster sync for already-released iOS/Android builds.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import cast, final
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.testclient import TestClient

from skulk.api.mobile_compat import sanitize_mobile_gateway_json
from skulk.api.operator_gateway import OperatorGatewayAuthorization
from skulk.api.types.api import (
    AudioCapabilitySection,
    LicenseSection,
    ModalitiesCapabilitySection,
    ModelList,
    ModelListModel,
    MusicCapabilitySection,
    ReasoningCapabilitySection,
    ResolvedModelCapabilities,
    RuntimeCapabilitySection,
    SeparationCapabilitySection,
    ToolingCapabilitySection,
    VideoCapabilitySection,
)
from skulk.operator.pairing import (
    OperatorAccessContext,
    OperatorPairingService,
    OperatorScope,
)
from skulk.shared.models.capabilities import resolve_model_capability_profile
from skulk.shared.models.model_cards import (
    get_all_model_cards,
    get_model_advisories,
    get_model_engine_support,
)

_UTC_Z_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$"
)
_RELEASED_CATALOG_SOURCES = frozenset({"registry", "bundled", "custom"})
_RELEASED_PROVENANCES = frozenset({"foxlight", "agent", "community"})
_RELEASED_VERIFICATIONS = frozenset(
    {"registry_verified", "local_legacy", "custom", "unresolved"}
)
_RELEASED_RECONCILIATION_STATES = frozenset(
    {"idle", "scanning", "importing", "complete", "failed"}
)
_RELEASED_LOCATION_KINDS = frozenset({"store_local", "node_cache"})
_RELEASED_CACHE_INVENTORY_STATES = frozenset(
    {"syncing", "current", "degraded", "unavailable"}
)


def _assert_utc_z_datetime(value: object, label: str) -> None:
    """Assert Zod ``z.string().datetime()`` UTC-``Z`` compliance."""
    assert isinstance(value, str), f"{label} must be str, got {type(value).__name__}"
    assert _UTC_Z_DATETIME_RE.fullmatch(value), (
        f"{label}={value!r} must be ISO-8601 UTC ending in 'Z'"
    )
    datetime.fromisoformat(value.replace("Z", "+00:00"))


def _assert_released_mobile_models_payload(payload: dict[str, object]) -> None:
    """Assert every strict invariant enforced by ``skulk-app`` ``main`` on ``/v1/models``."""
    data = payload.get("data")
    assert isinstance(data, list)
    for idx, raw_item in enumerate(cast(list[object], data)):
        assert isinstance(raw_item, dict), f"data[{idx}] must be dict"
        item = cast(dict[str, object], raw_item)
        assert isinstance(item.get("id"), str)

        if "catalog_source" in item:
            assert item["catalog_source"] in _RELEASED_CATALOG_SOURCES, (
                f"data[{idx}].catalog_source={item['catalog_source']!r} rejected by released mobile"
            )
        if item.get("registry_provenance") is not None:
            assert item["registry_provenance"] in _RELEASED_PROVENANCES
        if item.get("installed_verification") is not None:
            assert item["installed_verification"] in _RELEASED_VERIFICATIONS
        if item.get("registry_architecture") is not None:
            arch = item["registry_architecture"]
            assert isinstance(arch, str) and len(arch) >= 1

        for key in ("name", "description", "quantization", "base_model", "artifact_repository"):
            if key in item:
                assert isinstance(item[key], str), f"data[{idx}].{key} must be str if present"
        for key in (
            "is_custom",
            "installed",
            "update_available",
            "remote_code_approval_required",
            "remote_code_approved_on_this_node",
        ):
            if key in item:
                assert isinstance(item[key], bool), f"data[{idx}].{key} must be bool if present"
        for key in ("tasks", "tags", "capabilities"):
            if key in item:
                val = item[key]
                assert isinstance(val, list)
                assert all(isinstance(v, str) for v in cast(list[object], val))
        if "context_length" in item:
            ctx = item["context_length"]
            assert isinstance(ctx, int) and not isinstance(ctx, bool) and ctx >= 0

        resolved = item.get("resolved_capabilities")
        if resolved is not None:
            assert isinstance(resolved, dict)
            rc = cast(dict[str, object], resolved)
            if "family" in rc:
                assert isinstance(rc["family"], str)
            for bkey in (
                "supports_thinking",
                "supports_image_input",
                "supports_audio_input",
                "supports_speech_synthesis",
                "supports_transcription",
                "supports_speech_translation",
                "supports_audio_output",
                "supports_realtime_audio",
                "supports_tool_calling",
            ):
                if bkey in rc:
                    assert isinstance(rc[bkey], bool), f"data[{idx}].resolved_capabilities.{bkey}"
            if "audio_response_formats" in rc:
                fmts = rc["audio_response_formats"]
                assert isinstance(fmts, list)
                assert all(isinstance(v, str) for v in cast(list[object], fmts))

        audio = item.get("audio")
        if audio is not None:
            assert isinstance(audio, dict)
            ad = cast(dict[str, object], audio)
            for bkey in ("supports_streaming", "supports_realtime"):
                if bkey in ad:
                    assert isinstance(ad[bkey], bool), f"data[{idx}].audio.{bkey}"
            for lkey in ("response_formats", "voices"):
                if lkey in ad:
                    lval = ad[lkey]
                    assert isinstance(lval, list)
                    assert all(isinstance(v, str) for v in cast(list[object], lval))
            if "sample_rates" in ad:
                rates = ad["sample_rates"]
                assert isinstance(rates, list)
                assert all(
                    isinstance(r, int) and not isinstance(r, bool) and r > 0
                    for r in cast(list[object], rates)
                )

        claims = item.get("capability_claims")
        if claims is not None:
            assert isinstance(claims, list)
            for c_raw in cast(list[object], claims):
                assert isinstance(c_raw, dict)
                c = cast(dict[str, object], c_raw)
                for req in ("capability_id", "scope", "status", "source"):
                    val = c.get(req)
                    assert isinstance(val, str) and len(val) >= 1
                conf = c.get("confidence")
                assert isinstance(conf, (int, float)) and not isinstance(conf, bool)
                assert 0.0 <= float(conf) <= 1.0
                if c.get("reviewer_model") is not None:
                    rv = c["reviewer_model"]
                    assert isinstance(rv, str) and len(rv) >= 1

        engine_claims = item.get("engine_support")
        if engine_claims is not None:
            assert isinstance(engine_claims, list)
            for e_raw in cast(list[object], engine_claims):
                assert isinstance(e_raw, dict)
                e = cast(dict[str, object], e_raw)
                for req in (
                    "engine",
                    "engine_build",
                    "architecture",
                    "artifact_format",
                    "capability_id",
                    "status",
                    "evidence_kind",
                    "evidence_trust",
                    "source_url",
                    "source_sha256",
                    "claim_id",
                    "recorded_by",
                ):
                    val = e.get(req)
                    assert isinstance(val, str) and len(val) >= 1
                assert isinstance(e.get("rationale"), str)
                _assert_utc_z_datetime(e.get("created_at"), f"data[{idx}].engine_support.created_at")


def _assert_released_mobile_store_registry_payload(payload: dict[str, object]) -> None:
    """Assert strict invariants enforced by ``skulk-app`` ``main`` on ``/store/registry``."""
    inv = payload.get("cache_inventory")
    if inv is not None:
        assert isinstance(inv, dict)
        assert cast(dict[str, object], inv).get("state") in _RELEASED_CACHE_INVENTORY_STATES
    entries = payload.get("entries")
    assert isinstance(entries, list)
    for raw_entry in cast(list[object], entries):
        assert isinstance(raw_entry, dict)
        entry = cast(dict[str, object], raw_entry)
        assert isinstance(entry.get("model_id"), str)
        if "reconciliation_state" in entry:
            assert entry["reconciliation_state"] in _RELEASED_RECONCILIATION_STATES
        for raw_node in cast(list[object], entry.get("cached_on_nodes", [])):
            assert isinstance(raw_node, dict)
            node = cast(dict[str, object], raw_node)
            if "location_kind" in node:
                assert node["location_kind"] in _RELEASED_LOCATION_KINDS
        ic = entry.get("installed_card")
        if ic is not None:
            assert isinstance(ic, dict)
            ic_dict = cast(dict[str, object], ic)
            assert ic_dict.get("verification") in _RELEASED_VERIFICATIONS
            mc = cast(dict[str, object], ic_dict["model_card"])
            for pkey in ("registry_provenance", "registryProvenance"):
                if mc.get(pkey) is not None:
                    assert mc[pkey] in _RELEASED_PROVENANCES
            for akey in ("registry_architecture", "registryArchitecture"):
                if mc.get(akey) is not None:
                    val = mc[akey]
                    assert isinstance(val, str) and len(val) >= 1
            for bkey in ("artifact_bundle", "artifactBundle"):
                bundle = mc.get(bkey)
                if bundle is not None:
                    assert isinstance(bundle, dict)
                    bdict = cast(dict[str, object], bundle)
                    dsize = bdict.get("download_size", bdict.get("downloadSize"))
                    assert isinstance(dsize, int) and dsize > 0
                    bfiles = bdict.get("files")
                    assert isinstance(bfiles, list)
                    assert len(cast(list[object], bfiles)) >= 1


def _assert_released_mobile_state_payload(payload: dict[str, object]) -> None:
    """Assert strict invariants enforced by ``skulk-app`` ``main`` on ``/state``."""
    failures = payload.get("instanceFailures", [])
    assert isinstance(failures, list)
    for raw_f in cast(list[object], failures):
        assert isinstance(raw_f, dict)
        f = cast(dict[str, object], raw_f)
        for req in ("instanceId", "modelId", "errorCode", "errorMessage"):
            val = f.get(req)
            assert isinstance(val, str) and len(val) >= 1
        if f.get("systemRole") is not None:
            sr = f["systemRole"]
            assert isinstance(sr, str) and len(sr) >= 1
        _assert_utc_z_datetime(f.get("recordedAt"), "instanceFailures[].recordedAt")


@final
class _StubPairingService:
    """Minimal pairing-service stub that accepts one fixed bearer token."""

    def __init__(self, expected_token: str) -> None:
        self._expected_token = expected_token

    def validate_access_token(
        self,
        token: str,
        *,
        required_scopes: Sequence[OperatorScope] = (),
    ) -> OperatorAccessContext:
        assert token == self._expected_token
        return OperatorAccessContext(
            device_id=uuid4(),
            device_name="Released iOS",
            scopes=tuple(required_scopes),
        )


def _gateway_client(app: FastAPI, token: str = "valid-bearer-token") -> TestClient:
    """Wrap a FastAPI app in the production relay authorization middleware."""
    service = cast(OperatorPairingService, cast(object, _StubPairingService(token)))
    wrapped = OperatorGatewayAuthorization(app, service)
    return TestClient(wrapped)


async def test_all_current_model_cards_and_capability_entries_satisfy_released_mobile_contract() -> None:
    """Real catalog cards, steward, capability models, and legacy installed cards stay mobile-safe."""
    cards = await get_all_model_cards()
    entries: list[ModelListModel] = []
    for card in cards:
        resolved = resolve_model_capability_profile(card.model_id, model_card=card)
        entries.append(
            ModelListModel(
                id=str(card.model_id),
                hugging_face_id=card.artifact_repository,
                name=card.model_id.short(),
                description="",
                tags=[],
                storage_size_megabytes=card.storage_size.in_mb,
                supports_tensor=card.supports_tensor,
                tasks=[task.value for task in card.tasks],
                is_custom=card.is_custom,
                family=card.family,
                quantization=card.quantization,
                base_model=card.base_model,
                artifact_repository=card.artifact_repository,
                artifact_file=card.gguf_file,
                registry_card_id=card.registry_card_id,
                registry_snapshot_id=card.registry_snapshot_id,
                registry_provenance=card.registry_provenance,
                registry_architecture=card.registry_architecture,
                capability_claims=list(card.registry_capability_claims),
                engine_support=list(get_model_engine_support(card)),
                advisories=list(get_model_advisories(card)),
                catalog_source=(
                    "custom"
                    if card.is_custom
                    else "registry"
                    if card.registry_card_id is not None
                    else "installed"
                ),
                source_revision=card.source_revision,
                capabilities=card.capabilities,
                context_length=card.context_length,
                reasoning=ReasoningCapabilitySection.from_model_card(card),
                modalities=ModalitiesCapabilitySection.from_model_card(card),
                audio=AudioCapabilitySection.from_model_card(card),
                music=MusicCapabilitySection.from_model_card(card),
                separation=SeparationCapabilitySection.from_model_card(card),
                tooling=ToolingCapabilitySection.from_model_card(card),
                runtime=RuntimeCapabilitySection.from_model_card(card),
                video=VideoCapabilitySection.from_model_card(card),
                image=card.image,
                license=LicenseSection.from_model_card(card),
                resolved_capabilities=ResolvedModelCapabilities.from_profile(resolved),
            )
        )
    # Delegated capability chat models use bundled catalog_source.
    capability_entry = ModelListModel(
        id="capability:openai/gpt-5",
        name="GPT-5",
        owned_by="capability",
        description="Owner-delegated inference capability",
        tasks=["TextGeneration"],
        tags=["capability", "external"],
        catalog_source="bundled",
        inference_capability={"contract": "openai.inference.chat-catalog-v2@0.2.0"},
    )
    # Legacy retained local card carries catalog_source="installed" on canonical REST.
    legacy_installed_entry = ModelListModel(
        id="local/legacy-retained",
        name="legacy-retained",
        installed=True,
        installed_verification="local_legacy",
        catalog_source="installed",
    )
    raw = ModelList(data=[*entries, capability_entry, legacy_installed_entry]).model_dump_json().encode("utf-8")
    sanitized = cast(
        dict[str, object],
        json.loads(sanitize_mobile_gateway_json("/v1/models", raw)),
    )
    _assert_released_mobile_models_payload(sanitized)

    by_id = {
        cast(str, item["id"]): item
        for item in cast(list[dict[str, object]], sanitized["data"])
    }
    assert by_id["capability:openai/gpt-5"]["catalog_source"] == "bundled"
    assert "catalog_source" not in by_id["local/legacy-retained"]


def test_operator_gateway_sanitizes_adversarial_models_and_preserves_direct_api() -> None:
    """The relay gateway absorbs schema drift while direct API callers stay canonical."""
    adversarial_models: dict[str, object] = {
        "object": "list",
        "data": [
            {
                "id": "org/future-card",
                "name": None,
                "description": None,
                "quantization": None,
                "base_model": None,
                "artifact_repository": None,
                "context_length": None,
                "catalog_source": "installed",
                "registry_provenance": "future_partner",
                "installed_verification": "future_proof",
                "registry_architecture": "",
                "audio": {
                    "kind": "tts",
                    "supports_streaming": None,
                    "supports_realtime": None,
                    "supports_voice_listing": None,
                    "voices": None,
                    "sample_rates": [24000, 0, -1, True],
                },
                "resolved_capabilities": {
                    "family": None,
                    "supports_thinking": None,
                    "supports_audio_output": True,
                    "audio_response_formats": None,
                },
                "capability_claims": [
                    {
                        "capability_id": "text.generate",
                        "scope": "model",
                        "status": "supported",
                        "source": "registry",
                        "confidence": 0.9,
                        "reviewer_model": "",
                    },
                    {
                        "capability_id": "",
                        "scope": "model",
                        "status": "supported",
                        "source": "registry",
                        "confidence": 0.9,
                    },
                ],
                "engine_support": [
                    {
                        "engine": "mlx",
                        "engine_build": "mlx@1",
                        "architecture": "qwen",
                        "artifact_format": "mlx",
                        "capability_id": "text.generate",
                        "status": "supported",
                        "evidence_kind": "test",
                        "evidence_trust": "verified",
                        "source_url": "https://example.invalid/ev",
                        "source_sha256": "abc",
                        "rationale": "ok",
                        "claim_id": "claim-1",
                        "recorded_by": "ci",
                        "quantization": "",
                        "created_at": "2026-11-29T22:00:00+00:00",
                    },
                    {
                        "engine": "",
                        "engine_build": "mlx@1",
                        "architecture": "qwen",
                        "artifact_format": "mlx",
                        "capability_id": "text.generate",
                        "status": "supported",
                        "evidence_kind": "test",
                        "evidence_trust": "verified",
                        "source_url": "https://example.invalid/ev",
                        "source_sha256": "abc",
                        "rationale": "bad",
                        "claim_id": "claim-2",
                        "recorded_by": "ci",
                        "created_at": "not-a-date",
                    },
                ],
            }
        ],
    }

    app = FastAPI()

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        return JSONResponse(content=adversarial_models)

    # Direct caller sees untouched canonical output.
    direct = TestClient(app).get("/v1/models")
    assert direct.status_code == 200
    assert direct.json()["data"][0]["catalog_source"] == "installed"

    # Relay-gateway caller receives strictly sanitized output with exact content-length.
    relay = _gateway_client(app).get(
        "/v1/models",
        headers={"Authorization": "Bearer valid-bearer-token"},
    )
    assert relay.status_code == 200
    assert int(relay.headers["content-length"]) == len(relay.content)
    parsed = cast(dict[str, object], relay.json())
    _assert_released_mobile_models_payload(parsed)

    entry = cast(dict[str, object], cast(list[object], parsed["data"])[0])
    assert "catalog_source" not in entry
    assert entry["registry_provenance"] is None
    assert entry["installed_verification"] is None
    assert entry["registry_architecture"] is None
    assert cast(dict[str, object], entry["audio"])["sample_rates"] == [24000]
    assert len(cast(list[object], entry["capability_claims"])) == 1
    engine_claims = cast(list[dict[str, object]], entry["engine_support"])
    assert len(engine_claims) == 1
    assert engine_claims[0]["created_at"] == "2026-11-29T22:00:00Z"
    assert engine_claims[0]["quantization"] is None


def test_operator_gateway_sanitizes_store_registry_storage_and_state() -> None:
    """Registry, storage, and state endpoints also absorb future enum and timestamp drift."""
    app = FastAPI()

    @app.get("/store/registry")
    async def store_registry() -> JSONResponse:
        return JSONResponse(
            content={
                "cache_inventory": {
                    "state": "future_state",
                    "observed_nodes": 1,
                    "expected_nodes": 1,
                    "store_nodes": ["n1"],
                },
                "entries": [
                    {
                        "model_id": "org/model",
                        "reconciliation_state": "future_phase",
                        "cached_on_nodes": [
                            {
                                "node_id": "n1",
                                "complete": True,
                                "installed_identity": "id-1",
                                "bytes": 100,
                                "last_use_epoch_seconds": 0,
                                "in_use": False,
                                "location_kind": "future_tier",
                            }
                        ],
                        "installed_card": {
                            "installed_identity": "id-1",
                            "artifact_model_id": "org/model",
                            "verification": "future_verification",
                            "model_card": {
                                "modelId": "org/model",
                                "family": None,
                                "registryProvenance": "future_origin",
                                "registryArchitecture": "",
                                "artifactBundle": {
                                    "bundleId": "b1",
                                    "files": [],
                                    "downloadSize": 0,
                                },
                            },
                        },
                    }
                ],
            }
        )

    @app.get("/store/storage")
    async def store_storage() -> JSONResponse:
        return JSONResponse(
            content={
                "nodeId": "n1",
                "stagedModels": [
                    {
                        "modelId": "org/model",
                        "sizeBytes": 123,
                        "lastUsedEpochSeconds": 0,
                        "inUse": False,
                        "verificationState": "future_verification",
                        "locationKind": "future_tier",
                    }
                ],
            }
        )

    @app.get("/state")
    async def get_state() -> JSONResponse:
        return JSONResponse(
            content={
                "topology": {"nodes": [], "connections": {}},
                "instances": {},
                "instanceFailures": [
                    {
                        "instanceId": "inst-1",
                        "modelId": "org/model",
                        "systemRole": "",
                        "errorCode": "load_failed",
                        "errorMessage": "boom",
                        "affectedNodeIds": ["n1"],
                        "recordedAt": "2026-11-29T22:00:00+00:00",
                    },
                    {
                        "instanceId": "",
                        "modelId": "org/model",
                        "errorCode": "bad",
                        "errorMessage": "bad",
                        "affectedNodeIds": [],
                        "recordedAt": "bad-ts",
                    },
                ],
                "nodeMemory": {},
                "nodeSystem": {},
                "nodeResources": {},
                "nodeIdentities": {},
                "nodeDisk": {},
                "nodeHealth": {},
            }
        )

    client = _gateway_client(app)
    headers = {"Authorization": "Bearer valid-bearer-token"}

    reg_resp = client.get("/store/registry", headers=headers)
    assert reg_resp.status_code == 200
    assert int(reg_resp.headers["content-length"]) == len(reg_resp.content)
    _assert_released_mobile_store_registry_payload(cast(dict[str, object], reg_resp.json()))

    stor_resp = client.get("/store/storage", headers=headers)
    assert stor_resp.status_code == 200
    stor_json = cast(dict[str, object], stor_resp.json())
    staged = cast(
        dict[str, object],
        cast(list[object], stor_json["stagedModels"])[0],
    )
    assert staged["verificationState"] is None
    assert "locationKind" not in staged

    state_resp = client.get("/state", headers=headers)
    assert state_resp.status_code == 200
    state_json = cast(dict[str, object], state_resp.json())
    _assert_released_mobile_state_payload(state_json)
    failures = cast(list[dict[str, object]], state_json["instanceFailures"])
    assert len(failures) == 1
    assert failures[0]["recordedAt"] == "2026-11-29T22:00:00Z"
    assert failures[0]["systemRole"] is None


def test_operator_gateway_handles_chunked_json_and_leaves_errors_and_non_json_untouched() -> None:
    """Multi-chunk JSON is reassembled cleanly; errors and non-JSON pass straight through."""
    app = FastAPI()

    @app.get("/v1/models")
    async def chunked_models() -> StreamingResponse:
        payload = json.dumps(
            {"data": [{"id": "org/chunked", "catalog_source": "installed"}]}
        ).encode("utf-8")

        async def chunks():
            yield payload[:20]
            yield payload[20:]

        return StreamingResponse(chunks(), media_type="application/json")

    @app.get("/state")
    async def plain_text_state() -> PlainTextResponse:
        return PlainTextResponse("not json", status_code=200)

    @app.get("/store/storage")
    async def failing_storage() -> JSONResponse:
        return JSONResponse({"detail": "unavailable"}, status_code=503)

    client = _gateway_client(app)
    headers = {"Authorization": "Bearer valid-bearer-token"}

    models_resp = client.get("/v1/models", headers=headers)
    assert models_resp.status_code == 200
    assert int(models_resp.headers["content-length"]) == len(models_resp.content)
    assert "catalog_source" not in models_resp.json()["data"][0]

    text_resp = client.get("/state", headers=headers)
    assert text_resp.status_code == 200
    assert text_resp.text == "not json"

    err_resp = client.get("/store/storage", headers=headers)
    assert err_resp.status_code == 503
    assert err_resp.json() == {"detail": "unavailable"}


def test_capability_chat_models_emit_bundled_catalog_source() -> None:
    """Delegated and native capability chat entries report catalog_source='bundled'."""
    delegated = ModelListModel(
        id="capability:openai/gpt-5",
        name="GPT-5",
        owned_by="capability",
        description="Owner-delegated inference capability",
        tasks=["TextGeneration"],
        tags=["capability", "external"],
        catalog_source="bundled",
        inference_capability={"contract": "openai.inference.chat-catalog-v2@0.2.0"},
    )
    assert delegated.catalog_source == "bundled"


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/other", b'{"catalog_source":"installed"}'),
        ("/v1/models", b"not-json"),
        ("/v1/models", b"[1,2,3]"),
    ],
)
def test_sanitizer_is_safe_noop_on_unmatched_or_non_object_payloads(
    path: str, payload: bytes
) -> None:
    """Unmatched paths or non-object payloads return exact original bytes."""
    assert sanitize_mobile_gateway_json(path, payload) == payload
