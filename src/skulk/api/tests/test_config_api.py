"""Tests for the /config API endpoint."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import anyio
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from httpx2 import Response

from skulk.api import main as api_main
from skulk.api.main import API
from skulk.shared.election import ElectionMessage
from skulk.shared.types.commands import (
    ForwarderCommand,
    ForwarderDownloadCommand,
    SetModelTrustApproval,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import IndexedEvent
from skulk.store.config import (
    load_skulk_config,
    persist_model_trust_config,
    update_skulk_config_atomic,
)
from skulk.utils.channels import channel


def _json_object(response: Response) -> dict[str, object]:
    """Return a JSON response payload as a typed object mapping."""
    return cast(dict[str, object], cast(object, response.json()))


def _json_mapping(value: object) -> dict[str, object]:
    """Narrow one nested JSON object from a response payload."""
    return cast(dict[str, object], value)


def _build_api(node_id: str = "test-node") -> API:
    """Create a minimal API instance for config endpoint testing."""
    command_sender, _ = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    _, event_receiver = channel[IndexedEvent]()
    _, election_receiver = channel[ElectionMessage]()
    return API(
        NodeId(node_id),
        port=52415,
        event_receiver=event_receiver,
        command_sender=command_sender,
        download_command_sender=download_sender,
        election_receiver=election_receiver,
        enable_event_log=False,
        mount_dashboard=False,
    )


@pytest.mark.parametrize(
    ("contradiction", "message"),
    [
        ("missing_companion", "must contain local video companion"),
        ("companion_size", "size must match the artifact bundle"),
        ("no_input_slots", "max_files to permit at least one"),
    ],
)
def test_exact_card_http_rejects_incomplete_video_transactions(
    contradiction: str,
    message: str,
) -> None:
    """The public exact-card route surfaces inconsistent artifacts before mutation."""
    companion: dict[str, object] = {
        "kind": "latent_upscaler",
        "name": "selected",
        "path": "pipeline.safetensors",
        "sizeBytes": 13,
    }
    video: dict[str, object] = {"modes": ["t2va"], "companions": [companion]}
    card: dict[str, object] = {
        "modelId": "example/video-model",
        "sourceRepository": "example/upstream",
        "sourceRevision": "a" * 40,
        "storageSize": {"inBytes": 13},
        "nLayers": 1,
        "hiddenSize": 1,
        "supportsTensor": False,
        "tasks": ["TextToVideo"],
        "video": video,
        "artifactBundle": {
            "bundleId": "bundle_" + "a" * 52,
            "downloadSize": 13,
            "files": [{"path": "pipeline.safetensors", "sizeBytes": 13}],
        },
    }
    if contradiction == "missing_companion":
        companion["path"] = "missing.safetensors"
    elif contradiction == "companion_size":
        companion["sizeBytes"] = 14
    else:
        card["tasks"] = ["ReferenceToVideo"]
        video.update(
            {
                "modes": ["ref2va"],
                "audioConditioning": True,
                "audioOutput": True,
                "audioSampleRate": 48000,
                "audioChannels": 2,
                "referenceLimits": {"maxAudioClips": 1, "maxFiles": 0},
            }
        )
    api = _build_api()
    client = TestClient(api.app, client=("127.0.0.1", 50000))
    response = client.post("/models/add-card", json={"model_card": card})
    assert response.status_code == 422
    assert message in str(_json_object(response)["detail"])


def test_get_config_reports_effective_kv_backend_when_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text(
        "inference:\n  kv_cache_backend: default\nhf_token: secret-token\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SKULK_KV_CACHE_BACKEND", "optiq")

    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app)

    response = client.get("/config")

    assert response.status_code == 200
    data = _json_object(response)
    config = _json_mapping(data["config"])
    inference = _json_mapping(config["inference"])
    effective = _json_mapping(data["effective"])
    assert data["fileExists"] is True
    assert data["configPath"] == str(config_path)
    assert inference["kv_cache_backend"] == "default"
    assert config.get("hf_token") is None
    assert effective["kv_cache_backend"] == "optiq"
    assert effective["has_hf_token"] is True


def test_get_config_reports_the_default_model_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings pre-fills a switched-on store from these values."""
    from skulk.store import config as store_config

    monkeypatch.setattr(store_config.socket, "gethostname", lambda: "kite-dev.local")
    monkeypatch.setattr(store_config, "SKULK_DATA_HOME", tmp_path / "data")
    api = _build_api()
    object.__setattr__(api, "_config_path", tmp_path / "skulk.yaml")
    client = TestClient(api.app)

    effective = _json_mapping(_json_object(client.get("/config"))["effective"])

    assert effective["model_store_defaults"] == {
        "store_host": "kite-dev",
        "store_port": 12415,
        "store_http_host": "127.0.0.1",
        "store_path": str(tmp_path / "data" / "model-store"),
    }


def test_update_config_fills_a_blank_enabled_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turning the store on with blank fields saves this node's defaults (#888)."""
    from skulk.store import config as store_config

    monkeypatch.setattr(store_config.socket, "gethostname", lambda: "kite-dev.local")
    monkeypatch.setattr(store_config, "SKULK_DATA_HOME", tmp_path / "data")
    config_path = tmp_path / "skulk.yaml"
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config",
        json={
            "config": {
                "model_store": {
                    "enabled": True,
                    "store_host": "",
                    "store_http_host": "",
                    "store_path": "",
                }
            }
        },
    )

    assert response.status_code == 200
    config = load_skulk_config(config_path)
    assert config is not None and config.model_store is not None
    assert config.model_store.store_host == "kite-dev"
    assert config.model_store.store_http_host == "127.0.0.1"
    assert config.model_store.store_path == str(tmp_path / "data" / "model-store")


def test_update_config_keeps_a_named_store(tmp_path: Path) -> None:
    config_path = tmp_path / "skulk.yaml"
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config",
        json={
            "config": {
                "model_store": {
                    "store_host": "mac-studio",
                    "store_path": "/Volumes/Models",
                }
            }
        },
    )

    assert response.status_code == 200
    config = load_skulk_config(config_path)
    assert config is not None and config.model_store is not None
    assert config.model_store.store_host == "mac-studio"
    assert config.model_store.store_http_host is None
    assert config.model_store.store_path == "/Volumes/Models"


def test_get_config_treats_blank_skulk_kv_backend_as_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text(
        "inference:\n  kv_cache_backend: default\n", encoding="utf-8"
    )
    monkeypatch.setenv("SKULK_KV_CACHE_BACKEND", "")

    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app)

    response = client.get("/config")

    assert response.status_code == 200
    data = _json_object(response)
    effective = _json_mapping(data["effective"])
    assert effective["kv_cache_backend"] == "default"


def test_get_config_treats_invalid_skulk_kv_backend_as_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text(
        "inference:\n  kv_cache_backend: default\n", encoding="utf-8"
    )
    monkeypatch.setenv("SKULK_KV_CACHE_BACKEND", "typo-backend")

    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app)

    response = client.get("/config")

    assert response.status_code == 200
    data = _json_object(response)
    effective = _json_mapping(data["effective"])
    assert effective["kv_cache_backend"] == "default"


def test_update_config_rejects_non_object_request_body(tmp_path: Path) -> None:
    api = _build_api()
    object.__setattr__(api, "_config_path", tmp_path / "skulk.yaml")
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put("/config", json=["not", "an", "object"])

    assert response.status_code == 422
    assert response.json()["error"]["message"] == "Request body must be a JSON object."


def test_update_config_rejects_non_object_config_field(tmp_path: Path) -> None:
    api = _build_api()
    object.__setattr__(api, "_config_path", tmp_path / "skulk.yaml")
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put("/config", json={"config": True})

    assert response.status_code == 422
    assert (
        response.json()["error"]["message"] == "'config' field must be a JSON object."
    )


def test_update_config_preserves_existing_experiments_when_omitted(
    tmp_path: Path,
) -> None:
    """Saving unrelated settings must not clear hidden experiment toggles."""

    config_path = tmp_path / "skulk.yaml"
    config_path.write_text(
        "experiments:\n  tts_streaming: true\n  stt_realtime: true\n",
        encoding="utf-8",
    )
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config",
        json={"config": {"inference": {"kv_cache_backend": "default"}}},
    )

    assert response.status_code == 200
    config = load_skulk_config(config_path)
    assert config is not None
    assert config.experiments is not None
    assert config.experiments.tts_streaming is True
    assert config.experiments.stt_realtime is True


def test_update_config_preserves_existing_model_trust_when_omitted(
    tmp_path: Path,
) -> None:
    """An older Settings client cannot silently revoke model approvals."""
    card_id = f"card_{'a' * 52}"
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text(
        f"model_trust:\n  approved_remote_code_identities:\n    - {card_id}\n",
        encoding="utf-8",
    )
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config",
        json={"config": {"inference": {"kv_cache_backend": "default"}}},
    )

    assert response.status_code == 200
    config = load_skulk_config(config_path)
    assert config is not None
    assert config.model_trust is not None
    assert config.model_trust.approved_remote_code_identities == [card_id]


def _capture_broadcast(api: API) -> list[str]:
    """Intercept the SyncConfig broadcast a PUT /config emits."""
    captured: list[str] = []

    async def send(command: object) -> None:
        from skulk.shared.types.commands import SyncConfig

        if isinstance(command, SyncConfig):
            captured.append(command.config_yaml)

    object.__setattr__(api, "_send_download", send)
    return captured


def test_update_config_broadcasts_the_token_to_the_fleet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A token entered in one node's Settings must reach the store host.

    The token rides the PSK-encrypted config broadcast so every node,
    including the one that actually fetches from Hugging Face, converges on
    it. GET /config still never returns it.
    """
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config_path = tmp_path / "skulk.yaml"
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    broadcasts = _capture_broadcast(api)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put("/config", json={"config": {"hf_token": "fleet-token"}})

    assert response.status_code == 200
    assert len(broadcasts) == 1
    assert "hf_token: fleet-token" in broadcasts[0]
    # The HTTP surface stays secret-free even though the fabric carries it.
    get_response = client.get("/config")
    assert "fleet-token" not in get_response.text


def test_update_config_broadcasts_the_preserved_local_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saving unrelated settings re-broadcasts this node's existing token.

    That is what lets any node's Settings page act as the fleet's token
    source: the merged config, local token included, is what the fleet sees.
    """
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text("hf_token: existing-token\n", encoding="utf-8")
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    broadcasts = _capture_broadcast(api)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config", json={"config": {"inference": {"kv_cache_backend": "default"}}}
    )

    assert response.status_code == 200
    assert len(broadcasts) == 1
    assert "hf_token: existing-token" in broadcasts[0]


def test_update_config_never_broadcasts_a_blank_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blank token is dropped so it cannot clobber a real one on peers."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config_path = tmp_path / "skulk.yaml"
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    broadcasts = _capture_broadcast(api)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put("/config", json={"config": {"hf_token": ""}})

    assert response.status_code == 200
    assert len(broadcasts) == 1
    assert "hf_token" not in broadcasts[0]


def test_update_config_never_broadcasts_a_whitespace_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whitespace is truthy but not a credential; it stays off the wire."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config_path = tmp_path / "skulk.yaml"
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    broadcasts = _capture_broadcast(api)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put("/config", json={"config": {"hf_token": "   "}})

    assert response.status_code == 200
    assert len(broadcasts) == 1
    assert "hf_token" not in broadcasts[0]


def test_update_config_never_broadcasts_model_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deprecated node-local compatibility state stays off the wire."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    card_id = f"card_{'a' * 52}"
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text(
        f"model_trust:\n  approved_remote_code_identities:\n    - {card_id}\n",
        encoding="utf-8",
    )
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    broadcasts = _capture_broadcast(api)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config", json={"config": {"inference": {"kv_cache_backend": "default"}}}
    )

    assert response.status_code == 200
    assert len(broadcasts) == 1
    assert "model_trust" not in broadcasts[0]


def test_update_config_merges_latest_trust_inside_transaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrelated Settings save cannot overwrite a concurrent decision."""

    initial_identity = f"card_{'a' * 52}"
    latest_identity = f"card_{'b' * 52}"
    config_path = tmp_path / "skulk.yaml"
    persist_model_trust_config(config_path, [initial_identity])
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)

    def inject_latest_trust(
        path: Path,
        update: Callable[[dict[str, object]], dict[str, object]],
        *,
        first_start: bool | None = None,
    ) -> dict[str, object]:
        persist_model_trust_config(path, [latest_identity])
        return update_skulk_config_atomic(path, update, first_start=first_start)

    monkeypatch.setattr(
        api_main,
        "update_skulk_config_atomic",
        inject_latest_trust,
    )
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config",
        json={"config": {"inference": {"kv_cache_backend": "default"}}},
    )

    assert response.status_code == 200
    config = load_skulk_config(config_path)
    assert config is not None
    assert config.model_trust is not None
    assert config.model_trust.approved_remote_code_identities == [latest_identity]


def test_update_config_rejects_model_trust_snapshot_on_loopback(
    tmp_path: Path,
) -> None:
    """The retired model-trust snapshot cannot be mutated by current clients."""

    api = _build_api()
    object.__setattr__(api, "_config_path", tmp_path / "skulk.yaml")
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    response = client.put(
        "/config",
        json={"config": {"model_trust": {"approved_remote_code_identities": []}}},
    )

    assert response.status_code == 409
    assert "deprecated compatibility field" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        (
            "PUT",
            "/config",
            {"config": {"model_trust": {"approved_remote_code_identities": []}}},
        ),
        (
            "POST",
            f"/models/remote-code-approvals/card_{'a' * 52}",
            None,
        ),
        (
            "DELETE",
            f"/models/remote-code-approvals/card_{'a' * 52}",
            None,
        ),
        ("POST", "/models/add", {"model_id": "org/model"}),
        (
            "POST",
            "/models/add-card",
            {
                "model_card": {
                    "modelId": "org/model",
                    "storageSize": {"inBytes": 1},
                    "nLayers": 1,
                    "hiddenSize": 1,
                    "supportsTensor": False,
                    "tasks": ["TextGeneration"],
                }
            },
        ),
    ],
)
def test_sensitive_model_mutations_reject_unauthenticated_network_client(
    tmp_path: Path,
    method: str,
    path: str,
    payload: dict[str, object] | None,
) -> None:
    """The unauthenticated fabric listener cannot grant model-code authority."""

    api = _build_api()
    object.__setattr__(api, "_config_path", tmp_path / "skulk.yaml")
    client = TestClient(api.app)

    response = client.request(method, path, json=payload)

    assert response.status_code == 403
    assert "loopback" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_model_trust_decision_is_submitted_to_master(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One model approval waits for its master-indexed decision."""
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text(
        "hf_token: keep-secret\n",
        encoding="utf-8",
    )
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    card_id = f"card_{'a' * 52}"
    sent = anyio.Event()
    submitted: list[SetModelTrustApproval] = []
    completed = False

    async def send(command: object) -> None:
        submitted.append(cast(SetModelTrustApproval, command))
        sent.set()

    async def approve() -> None:
        nonlocal completed
        await api.set_cluster_remote_code_approval(card_id, approved=True)
        completed = True

    monkeypatch.setattr(api, "_send", send)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(approve)
        await sent.wait()
        await anyio.sleep(0)
        assert completed is False
        api.state = api.state.model_copy(
            update={
                "last_event_applied_idx": 0,
                "model_trust_approved_remote_code_identities": (card_id,),
            }
        )
        api._release_model_trust_decision_waiters(  # pyright: ignore[reportPrivateUsage]
            card_id,
            True,
        )

    assert completed is True
    assert len(submitted) == 1
    command = submitted[0]
    assert command.trust_identity == card_id
    assert command.approved is True
    assert config_path.read_text() == "hf_token: keep-secret\n"


@pytest.mark.asyncio
async def test_model_trust_decision_timeout_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost indexed event returns 503 and does not leak its waiter."""

    api = _build_api()

    async def send(_command: object) -> None:
        return None

    monkeypatch.setattr(api, "_send", send)
    monkeypatch.setattr(api_main, "_MODEL_TRUST_DECISION_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(HTTPException) as failure:
        await api.set_cluster_remote_code_approval(
            f"card_{'a' * 52}",
            approved=True,
        )

    assert failure.value.status_code == 503
    assert "retry" in str(failure.value.detail).lower()
    assert not api._model_trust_decision_waiters  # pyright: ignore[reportPrivateUsage]


def test_update_config_rejects_untrusted_client_and_external_origin(
    tmp_path: Path,
) -> None:
    """All PUT /config mutations enforce operator boundary, not just model_trust."""

    config_path = tmp_path / "skulk.yaml"
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)

    # Untrusted / non-fabric client host is rejected before writing config.
    untrusted_client = TestClient(api.app)
    res_untrusted = untrusted_client.put(
        "/config",
        json={"config": {"hf_token": "attacker-token"}},
    )
    assert res_untrusted.status_code == 403
    assert not config_path.exists()

    # Cross-origin browser request from a public origin is rejected even on loopback.
    loopback_client = TestClient(api.app, client=("127.0.0.1", 50000))
    res_cross_origin = loopback_client.put(
        "/config",
        json={"config": {"inference": {"kv_cache_backend": "default"}}},
        headers={"Origin": "https://evil.example"},
    )
    assert res_cross_origin.status_code == 403
    assert not config_path.exists()


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        ("http://localhost:52415", True),
        ("http://localhost:5173", True),
        ("http://127.0.0.1:52415", True),
        ("http://192.168.0.10:52415", True),
        ("http://100.68.140.20:52415", True),
        ("http://mac-studio.local:52415", True),
        ("https://attacker.unrelated-tailnet.ts.net", False),
        ("https://evil.example", False),
        ("https://ts.net.evil.example", False),
        ("http://100.128.0.1:52415", False),
    ],
)
def test_cors_restricts_browser_origins_without_credentials(
    origin: str,
    allowed: bool,
) -> None:
    """CORS admits loopback/LAN/CGNAT/mDNS origins and rejects public/unrelated tailnets."""

    api = _build_api()
    client = TestClient(api.app, client=("127.0.0.1", 50000))
    response = client.get("/node_id", headers={"Origin": origin})

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-credentials") is None
    if allowed:
        assert response.headers.get("access-control-allow-origin") == origin
    else:
        assert response.headers.get("access-control-allow-origin") is None


def test_cors_allows_explicitly_configured_origins_without_wildcarding_tailnets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Operators can allowlist an explicit origin without trusting unrelated *.ts.net sites."""

    monkeypatch.setenv(
        "SKULK_CORS_ALLOWED_ORIGINS",
        "https://studio.trusted-tailnet.ts.net/",
    )
    api = _build_api()
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    allowed_res = client.get(
        "/node_id",
        headers={"Origin": "https://studio.trusted-tailnet.ts.net"},
    )
    assert allowed_res.status_code == 200
    assert (
        allowed_res.headers.get("access-control-allow-origin")
        == "https://studio.trusted-tailnet.ts.net"
    )
    assert allowed_res.headers.get("access-control-allow-credentials") is None

    rejected_res = client.get(
        "/node_id",
        headers={"Origin": "https://attacker.other-tailnet.ts.net"},
    )
    assert rejected_res.status_code == 200
    assert rejected_res.headers.get("access-control-allow-origin") is None


def test_served_kv_config_round_trip_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PUT/GET /config validates, promotes, and respects launch overrides for served KV settings."""
    import os

    from skulk.store.config import (
        apply_served_kv_config_to_env,
        stamp_served_kv_env_provenance,
    )

    monkeypatch.delenv("SKULK_LLAMA_SERVER_KV_CACHE_TYPE", raising=False)
    monkeypatch.delenv("SKULK_VLLM_KV_CACHE_DTYPE", raising=False)
    monkeypatch.delenv("SKULK_KV_CACHE_BITS", raising=False)
    monkeypatch.delenv("_SKULK_LLAMA_SERVER_KV_USER_SET", raising=False)
    monkeypatch.delenv("_SKULK_VLLM_KV_USER_SET", raising=False)
    monkeypatch.delenv("_SKULK_KV_BITS_USER_SET", raising=False)
    stamp_served_kv_env_provenance()

    config_path = tmp_path / "skulk.yaml"
    api = _build_api()
    object.__setattr__(api, "_config_path", config_path)
    client = TestClient(api.app, client=("127.0.0.1", 50000))

    # Defaults reported before file exists
    initial = _json_object(client.get("/config"))
    eff0 = _json_mapping(initial["effective"])
    assert eff0["llama_server_kv_cache_type"] == "f16"
    assert eff0["vllm_kv_cache_dtype"] == "auto"
    assert eff0["kv_cache_bits"] is None

    # Invalid KV type or MLX bit width is rejected with 422
    bad = client.put(
        "/config",
        json={"config": {"inference": {"llama_server_kv_cache_type": "int2"}}},
    )
    assert bad.status_code == 422
    bad_bits = client.put(
        "/config",
        json={"config": {"inference": {"kv_cache_bits": 5}}},
    )
    assert bad_bits.status_code == 422

    # Valid update promotes to env and surfaces in GET /config effective
    ok = client.put(
        "/config",
        json={
            "config": {
                "inference": {
                    "kv_cache_backend": "mlx_quantized",
                    "kv_cache_bits": 8,
                    "llama_server_kv_cache_type": "q8_0",
                    "vllm_kv_cache_dtype": "fp8",
                }
            }
        },
    )
    assert ok.status_code == 200
    assert os.environ.get("SKULK_KV_CACHE_BITS") == "8"
    assert os.environ.get("SKULK_LLAMA_SERVER_KV_CACHE_TYPE") == "q8_0"
    assert os.environ.get("SKULK_VLLM_KV_CACHE_DTYPE") == "fp8"

    after = _json_object(client.get("/config"))
    eff1 = _json_mapping(after["effective"])
    assert eff1["kv_cache_bits"] == 8
    assert eff1["llama_server_kv_cache_type"] == "q8_0"
    assert eff1["vllm_kv_cache_dtype"] == "fp8"

    # Replacement PUT omitting KV fields resets config-derived env to defaults
    reset_resp = client.put(
        "/config",
        json={"config": {"inference": {"served_context_tokens": 32768}}},
    )
    assert reset_resp.status_code == 200
    assert "SKULK_KV_CACHE_BITS" not in os.environ
    assert "SKULK_LLAMA_SERVER_KV_CACHE_TYPE" not in os.environ
    assert "SKULK_VLLM_KV_CACHE_DTYPE" not in os.environ
    after_reset = _json_object(client.get("/config"))
    eff_reset = _json_mapping(after_reset["effective"])
    assert eff_reset["kv_cache_bits"] is None
    assert eff_reset["llama_server_kv_cache_type"] == "f16"
    assert eff_reset["vllm_kv_cache_dtype"] == "auto"

    # SyncConfig omitting inference section also resets config-derived env
    apply_served_kv_config_to_env(
        {
            "kv_cache_bits": 4,
            "llama_server_kv_cache_type": "q8_0",
            "vllm_kv_cache_dtype": "fp8",
        }
    )
    assert os.environ.get("SKULK_KV_CACHE_BITS") == "4"
    assert os.environ.get("SKULK_LLAMA_SERVER_KV_CACHE_TYPE") == "q8_0"
    assert os.environ.get("SKULK_VLLM_KV_CACHE_DTYPE") == "fp8"
    apply_served_kv_config_to_env({})
    assert "SKULK_KV_CACHE_BITS" not in os.environ
    assert "SKULK_LLAMA_SERVER_KV_CACHE_TYPE" not in os.environ
    assert "SKULK_VLLM_KV_CACHE_DTYPE" not in os.environ

    # Operator-exported launch override is never clobbered by config sync or omission
    monkeypatch.setenv("SKULK_LLAMA_SERVER_KV_CACHE_TYPE", "q4_0")
    monkeypatch.setenv("_SKULK_LLAMA_SERVER_KV_USER_SET", "1")
    monkeypatch.setenv("SKULK_KV_CACHE_BITS", "4")
    monkeypatch.setenv("_SKULK_KV_BITS_USER_SET", "1")
    apply_served_kv_config_to_env(
        {"llama_server_kv_cache_type": "f16", "kv_cache_bits": 8}
    )
    assert os.environ.get("SKULK_LLAMA_SERVER_KV_CACHE_TYPE") == "q4_0"
    assert os.environ.get("SKULK_KV_CACHE_BITS") == "4"
    apply_served_kv_config_to_env({})
    assert os.environ.get("SKULK_LLAMA_SERVER_KV_CACHE_TYPE") == "q4_0"
    assert os.environ.get("SKULK_KV_CACHE_BITS") == "4"
