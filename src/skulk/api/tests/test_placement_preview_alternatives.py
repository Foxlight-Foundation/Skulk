"""Tests for per-host placement-preview alternatives (#557).

On a heterogeneous fleet the previews endpoint returns one ranked pick per
placement shape, so the winning host (typically the largest free GPU) hides
every other host that passes admission. The alternatives pass re-runs the
planner per remaining host and surfaces the viable single-node options.
"""

import json
from datetime import datetime, timezone
from typing import cast
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import skulk.api.main as api_main
import skulk.master.placement as placement_module
from skulk.api.main import API
from skulk.master.placement_utils import (
    reserved_placement_inputs,
    usable_vram_by_node,
)
from skulk.shared.election import ElectionMessage
from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.models.registry import RegistryEngineSupportClaim
from skulk.shared.types.commands import (
    CreateInstance,
    ForwarderCommand,
    ForwarderDownloadCommand,
    PlaceInstance,
)
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.engine_packages import NodeEnginePackage
from skulk.shared.types.events import IndexedEvent
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import (
    AcceleratorMetrics,
    MemoryUsage,
    NodeResources,
    SystemPerformanceProfile,
)
from skulk.shared.types.telemetry import NodeTelemetry, TelemetryView
from skulk.shared.types.worker.instances import (
    Instance,
    InstanceId,
    MlxRingInstance,
)
from skulk.shared.types.worker.runners import (
    RunnerId,
    RunnerReady,
    ShardAssignments,
)
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.utils.channels import channel

_MODEL_ID = ModelId("unsloth/preview-alt-test-GGUF")


def _build_api(node_id: str = "local-node", *, telemetry_view: TelemetryView | None = None) -> API:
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
        telemetry_view=telemetry_view,
    )


def _card() -> ModelCard:
    return ModelCard(
        model_id=_MODEL_ID,
        storage_size=Memory.from_mb(100),
        n_layers=8,
        hidden_size=64,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )


def _single_node_instance(
    node: str,
    *,
    model_card: ModelCard | None = None,
    resolved_backend: str | None = None,
    resolved_engine_build: str | None = None,
) -> MlxRingInstance:
    runner = RunnerId(f"runner-{node}")
    card = _card() if model_card is None else model_card
    shard = PipelineShardMetadata(
        model_card=card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=8,
        n_layers=8,
        resolved_backend=resolved_backend,
        resolved_engine_build=resolved_engine_build,
    )
    return MlxRingInstance(
        instance_id=InstanceId(f"instance-{node}"),
        shard_assignments=ShardAssignments(
            model_id=_MODEL_ID,
            node_to_runner={NodeId(node): runner},
            runner_to_shard={runner: shard},
        ),
        hosts_by_node={},
        ephemeral_port=0,
    )


@pytest.mark.parametrize(
    ("exclusions", "status"),
    [
        (["11111111-1111-4111-8111-111111111111"], 200),
        (["not-a-uuid"], 422),
        ([123], 422),
        ("11111111-1111-4111-8111-111111111111", 422),
    ],
)
async def test_exact_instance_json_preserves_persistent_exclusions(
    monkeypatch: pytest.MonkeyPatch,
    exclusions: object,
    status: int,
) -> None:
    """JSON UUID exclusions survive HTTP admission without relaxing invalid input."""
    api = _build_api()
    instance = _single_node_instance("allowed-node")
    payload = instance.model_dump(mode="json", by_alias=True)
    payload["MlxRingInstance"]["excludedInstallIds"] = exclusions
    send = AsyncMock()
    monkeypatch.setattr(api, "_send", send)
    monkeypatch.setattr(
        api, "_load_authorized_model_card", AsyncMock(return_value=_card())
    )
    monkeypatch.setattr(
        api, "_calculate_total_available_memory", lambda: Memory.from_gb(1)
    )

    response = TestClient(api.app).post("/instance", json={"instance": payload})

    assert response.status_code == status, response.text
    if status == 200:
        send.assert_awaited_once()
        command = cast(CreateInstance, send.call_args.args[0])
        assert command.instance.excluded_install_ids == [
            UUID("11111111-1111-4111-8111-111111111111")
        ]
        assert response.json()["instance_id"] == instance.instance_id
    else:
        send.assert_not_awaited()


async def test_quick_launch_rejects_unknown_model_without_hub_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /place_instance cannot turn an arbitrary alias into authorization."""

    api = _build_api()
    client = TestClient(api.app)
    fetch = AsyncMock()

    async def _unknown(_model_id: object) -> ModelCard:
        raise ValueError("Unknown model attacker/repository; add it first")

    monkeypatch.setattr(ModelCard, "load", staticmethod(_unknown))
    monkeypatch.setattr(ModelCard, "fetch_from_hf", fetch)
    response = client.post(
        "/place_instance",
        json={"model_id": "attacker/repository"},
    )

    assert response.status_code == 404
    assert "Unknown model attacker/repository" in response.json()["error"]["message"]
    fetch.assert_not_awaited()


async def test_preview_preserves_unknown_model_not_found_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /instance/previews preserves the catalog lookup's HTTP 404."""

    api = _build_api()
    client = TestClient(api.app)
    api.state.topology.add_node(NodeId("preview-node"))

    async def _unknown(_model_id: object) -> ModelCard:
        raise ValueError("Unknown model attacker/repository; add it first")

    monkeypatch.setattr(ModelCard, "load", staticmethod(_unknown))
    response = client.get(
        "/instance/previews",
        params={"model_id": "attacker/repository"},
    )

    assert response.status_code == 404
    assert "Unknown model attacker/repository" in response.json()["error"]["message"]


@pytest.mark.parametrize("exact", [False, True])
async def test_preview_can_select_current_signed_card_over_installed_revision(
    monkeypatch: pytest.MonkeyPatch, exact: bool,
) -> None:
    """An exact qualification preview bypasses only the stale installed alias."""
    api = _build_api()
    node = NodeId("preview-node")
    api.state.topology.add_node(node)
    old = _card().model_copy(update={"source_revision": "a" * 40})
    current = _card().model_copy(update={
        "source_revision": "b" * 40,
        "registry_card_id": "card_" + "c" * 52,
    })
    monkeypatch.setattr(ModelCard, "load", AsyncMock(return_value=old))
    monkeypatch.setattr(api_main, "get_model_cards", AsyncMock(return_value=[current]))
    def current_card(_model_id: ModelId) -> ModelCard:
        return current

    monkeypatch.setattr(api_main, "get_current_registry_card", current_card)
    selected: list[ModelCard] = []

    def placements(command: PlaceInstance, **_kwargs: object) -> dict[InstanceId, MlxRingInstance]:
        selected.append(command.model_card)
        instance = _single_node_instance(str(node), model_card=command.model_card)
        return {instance.instance_id: instance}

    monkeypatch.setattr(api_main, "get_instance_placements", placements)
    params = {"model_id": str(_MODEL_ID)}
    if exact:
        params["registry_card_id"] = current.registry_card_id or ""
    response = TestClient(api.app).get("/instance/previews", params=params)
    assert response.status_code == 200, response.text
    assert selected
    assert all(card == (current if exact else old) for card in selected)


@pytest.mark.parametrize("identity", [None, "card_" + "d" * 52])
async def test_exact_signed_preview_refuses_missing_or_replaced_card(
    monkeypatch: pytest.MonkeyPatch, identity: str | None,
) -> None:
    """An exact selector never falls back to another card under the alias."""
    api = _build_api()
    api.state.topology.add_node(NodeId("preview-node"))
    current = _card().model_copy(update={"registry_card_id": identity})
    monkeypatch.setattr(api_main, "get_model_cards", AsyncMock(return_value=[current]))
    def current_card(_model_id: ModelId) -> ModelCard:
        return current

    monkeypatch.setattr(api_main, "get_current_registry_card", current_card)
    load = AsyncMock(return_value=_card())
    monkeypatch.setattr(ModelCard, "load", load)
    response = TestClient(api.app).get("/instance/previews", params={
        "model_id": str(_MODEL_ID), "registry_card_id": "card_" + "c" * 52,
    })
    assert response.status_code == 409
    load.assert_not_awaited()


async def test_assessment_reads_authorized_artifact_without_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An external-required assessment has zero placement/provisioning effects."""
    api = _build_api()
    card = _card().model_copy(update={"source_revision": "a" * 40, "num_key_value_heads": 8})
    load = AsyncMock(return_value=card)
    send = AsyncMock()
    monkeypatch.setattr(ModelCard, "load", load)
    monkeypatch.setattr(api, "_send", send)
    client = TestClient(api.app)
    response = client.get("/models/assessment", params={
        "model_id": str(_MODEL_ID), "context_tokens": 16384, "concurrent_requests": 2,
    })
    assert response.status_code == 200
    payload = cast(dict[str, object], response.json())
    assert payload["status"] == "external_required"
    assert payload["workload"] == {"contextTokens": 16384, "concurrentRequests": 2}
    assert payload["sourceRevision"] == "a" * 40
    assert payload["externalConfigurations"]
    assert payload["provisioning"] == "recommendation_only"
    send.assert_not_awaited()
    assert not api.state.instances
    assert not list(api.state.topology.list_nodes())


async def test_assessment_tool_available_without_mutation_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steward reads the same assessment contract in a read-only turn."""
    from skulk.api.steward import StewardHarness, steward_tool_definitions
    api = _build_api()
    card = _card().model_copy(update={"source_revision": "a" * 40, "num_key_value_heads": 8})
    monkeypatch.setattr(ModelCard, "load", AsyncMock(return_value=card))
    definitions = steward_tool_definitions(include_proposals=False)
    assert any(tool["function"]["name"] == "assess_inference" for tool in definitions)
    result = await StewardHarness(api, proposals_allowed=False).execute_tool(
        "assess_inference", {"model_id": str(_MODEL_ID), "context_tokens": 8192, "concurrent_requests": 1},
    )
    payload = cast(dict[str, object], json.loads(result))
    assert payload["status"] == "external_required"
    assert cast(dict[str, object], payload["workload"])["context_tokens"] == 8192
    assert payload["readiness"] == "not_observed"


async def test_large_assessment_tool_retains_a_structured_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound detail records without hiding workload/verdict in a string preview."""
    from skulk.api.steward import MAX_TOOL_RESULT_CHARS, StewardHarness
    api = _build_api()
    card = _card().model_copy(update={"source_revision": "a" * 40, "num_key_value_heads": 8})
    monkeypatch.setattr(ModelCard, "load", AsyncMock(return_value=card))
    original = await api.get_inference_assessment(_MODEL_ID)
    large = original.model_copy(update={
        "external_configurations": tuple(config.model_copy(update={"hardware_classes": tuple("hardware-class-" + str(index) + "x" * 200 for index in range(16))}) for config in original.external_configurations) * 3,
    })
    monkeypatch.setattr(api, "get_inference_assessment", AsyncMock(return_value=large))
    result = await StewardHarness(api, proposals_allowed=False).execute_tool(
        "assess_inference", {"model_id": str(_MODEL_ID), "context_tokens": 8192, "concurrent_requests": 1},
    )
    payload = cast(dict[str, object], json.loads(result))
    assert len(result) <= MAX_TOOL_RESULT_CHARS
    assert payload["status"] == "external_required"
    assert "preview" not in payload
    assert cast(dict[str, object], payload["coverage"])["external_configurations"] == 3


async def test_exact_instance_creation_accepts_publication_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /instance needs no second decision for a published shard card."""

    api = _build_api()
    client = TestClient(api.app)
    card = _card().model_copy(
        update={
            "source_revision": "a" * 40,
            "registry_card_id": "card_" + "d" * 52,
            "registry_snapshot_id": "snapshot-test",
            "registry_provenance": "agent",
            "trust_remote_code": True,
        }
    )
    instance = _single_node_instance("published-node", model_card=card)

    async def _load(_model_id: object) -> ModelCard:
        return card

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    monkeypatch.setattr(
        api,
        "_calculate_total_available_memory",
        lambda: Memory.from_gb(1),
    )
    response = client.post(
        "/instance",
        json={"instance": instance.model_dump(mode="json")},
    )

    assert response.status_code == 200
    assert response.json()["model_card"]["registryCardId"] == card.registry_card_id


async def test_exact_instance_creation_rejects_mismatched_shard_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /instance cannot mix assignment and embedded model identities."""

    api = _build_api()
    client = TestClient(api.app)
    canonical_card = _card()
    mismatched_card = canonical_card.model_copy(
        update={"model_id": ModelId("other-org/other-model")}
    )
    instance = _single_node_instance(
        "mismatched-node",
        model_card=mismatched_card,
    )

    async def _load(_model_id: object) -> ModelCard:
        return canonical_card

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    response = client.post(
        "/instance",
        json={"instance": instance.model_dump(mode="json")},
    )

    assert response.status_code == 400
    assert (
        response.headers["X-Skulk-Placement-Failure"]
        == "model_card_identity_mismatch"
    )
    assert "other-org/other-model" in response.json()["error"]["message"]


async def test_exact_instance_creation_rejects_forged_same_alias_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /instance accepts only the exact card held by the local catalog."""

    api = _build_api()
    client = TestClient(api.app)
    canonical_card = _card().model_copy(
        update={
            "source_revision": "a" * 40,
            "registry_card_id": "card_" + "d" * 52,
            "registry_snapshot_id": "snapshot-test",
            "trust_remote_code": True,
        }
    )
    forged_card = canonical_card.model_copy(
        update={
            "source_repository": ModelId("attacker/repository"),
            "source_revision": "b" * 40,
            "registry_card_id": None,
            "registry_snapshot_id": None,
            "is_custom": True,
        }
    )
    instance = _single_node_instance("forged-node", model_card=forged_card)

    async def _load(_model_id: object) -> ModelCard:
        return canonical_card

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    response = client.post(
        "/instance",
        json={"instance": instance.model_dump(mode="json")},
    )

    assert response.status_code == 400
    assert (
        response.headers["X-Skulk-Placement-Failure"]
        == "model_card_identity_mismatch"
    )
    assert "does not match the authorized catalog card" in response.json()[
        "error"
    ]["message"]


async def test_explicit_download_rejects_forged_same_alias_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /download/start cannot ingest caller-selected repository code."""

    api = _build_api()
    client = TestClient(api.app, client=("127.0.0.1", 50000))
    canonical_card = _card().model_copy(
        update={
            "source_revision": "a" * 40,
            "registry_card_id": "card_" + "d" * 52,
            "registry_snapshot_id": "snapshot-test",
            "trust_remote_code": True,
        }
    )
    forged_card = canonical_card.model_copy(
        update={
            "source_repository": ModelId("attacker/repository"),
            "source_revision": "b" * 40,
            "registry_card_id": None,
            "registry_snapshot_id": None,
        }
    )
    shard = PipelineShardMetadata(
        model_card=forged_card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=8,
        n_layers=8,
    )

    async def _load(_model_id: object) -> ModelCard:
        return canonical_card

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    response = client.post(
        "/download/start",
        json={
            "targetNodeId": "download-target",
            "shardMetadata": shard.model_dump(mode="json"),
        },
    )

    assert response.status_code == 409
    assert "does not match the authorized catalog" in response.json()["error"][
        "message"
    ]


@pytest.mark.parametrize(
    ("claimed_engine", "node_backends", "stamped_backend"),
    [
        ("vllm", ("vllm", "vllm-cuda"), "vllm-cuda"),
        # An engine package has no built-in name and advertises lanes only; a
        # signed entry may name the engine or one lane.
        ("tensorfold", ("tensorfold-cuda",), "tensorfold-cuda"),
        ("tensorfold-cuda", ("tensorfold-cuda",), "tensorfold-cuda"),
    ],
)
async def test_preview_exposes_upstream_engine_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    claimed_engine: str,
    node_backends: tuple[str, ...],
    stamped_backend: str,
) -> None:
    """Operators can distinguish matrix-admitted placements from legacy cards."""
    api = _build_api()
    client = TestClient(api.app)
    node_id = NodeId("future-engine-node")
    api.state.topology.add_node(node_id)
    api._telemetry_view.apply(  # pyright: ignore[reportPrivateUsage]
        NodeTelemetry(
            node_id=node_id,
            info=NodeResources(
                backends=frozenset(node_backends),
                engine_builds=dict.fromkeys(node_backends, "vllm@9.9.9"),
                hardware_classes=frozenset({"nvidia"}),
            ),
        ),
        received_at=datetime.now(tz=timezone.utc),
    )
    card = _card().model_copy(
        update={
            "source_revision": "a" * 40,
            "registry_card_id": "card_" + "a" * 52,
            "registry_snapshot_id": "snapshot-test",
            "registry_provenance": "agent",
            "registry_architecture": "future_architecture_v1",
            "registry_artifact_format": "safetensors",
        }
    )
    monkeypatch.setattr(
        api,
        "_cluster_remote_code_approvals",
        lambda: frozenset({card.registry_card_id or ""}),
    )

    def approval_not_required(_card: ModelCard) -> bool:
        return False

    monkeypatch.setattr(
        placement_module,
        "remote_code_approval_required",
        approval_not_required,
    )
    support = RegistryEngineSupportClaim.model_validate(
        {
            "claim_id": "support_" + "b" * 52,
            "engine": claimed_engine,
            "engine_build": "vllm@9.9.9",
            "architecture": "future_architecture_v1",
            "artifact_format": "safetensors",
            "artifact_card_id": None,
            "capability_id": "text.generate",
            "status": "supported",
            "evidence_kind": "upstream_compatibility",
            "evidence_trust": "foxlight_observed",
            "source_url": "https://evidence.example/load",
            "source_sha256": "c" * 64,
            "rationale": "Qualified the exact build and artifact.",
            "hardware_classes": ["nvidia"],
            "recorded_by": "operator@example.com",
            "created_at": "2026-08-16T12:00:00Z",
        },
        strict=False,
    )

    async def _load(_model_id: object) -> ModelCard:
        return card

    def _fake_placements(
        _command: PlaceInstance, **_kwargs: object
    ) -> dict[InstanceId, MlxRingInstance]:
        instance = _single_node_instance(str(node_id), resolved_backend=stamped_backend)
        return {instance.instance_id: instance}

    def _support_for_card(_card: ModelCard) -> tuple[RegistryEngineSupportClaim, ...]:
        return (support,)

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    monkeypatch.setattr(api_main, "get_model_engine_support", _support_for_card)
    monkeypatch.setattr(api_main, "get_instance_placements", _fake_placements)

    response = client.get("/instance/previews", params={"model_id": str(_MODEL_ID)})

    assert response.status_code == 200
    previews = cast("list[dict[str, object]]", response.json()["previews"])
    successful = [preview for preview in previews if preview["instance"] is not None]
    assert successful
    assert all(
        preview["compatibility_source"] == "signed_engine_support"
        for preview in successful
    )
    assert all(
        preview["support_claim_ids"] == [support.claim_id] for preview in successful
    )
    assert all(preview["trust_requirement"] is None for preview in successful)


async def test_previews_surface_per_host_alternatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The losing-but-valid host appears as an alternative preview."""

    api = _build_api()
    client = TestClient(api.app)
    api.state.topology.add_node(NodeId("gpu-winner"))
    api.state.topology.add_node(NodeId("ryzen-loser"))

    async def _load(_model_id: object) -> ModelCard:
        return _card()

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))

    def _fake_placements(
        command: PlaceInstance,
        **kwargs: object,
    ) -> dict[InstanceId, MlxRingInstance]:
        required = cast("set[NodeId] | None", kwargs.get("required_nodes"))
        if required is None:
            # The ranked pass: the planner always picks the big GPU.
            instance = _single_node_instance("gpu-winner")
            return {instance.instance_id: instance}
        if required == {NodeId("ryzen-loser")}:
            instance = _single_node_instance("ryzen-loser")
            return {instance.instance_id: instance}
        raise ValueError(f"no viable placement for {required}")

    monkeypatch.setattr(api_main, "get_instance_placements", _fake_placements)

    response = client.get("/instance/previews", params={"model_id": str(_MODEL_ID)})

    assert response.status_code == 200
    payload = cast("dict[str, object]", cast(object, response.json()))
    previews = cast("list[dict[str, object]]", payload["previews"])
    ranked = [p for p in previews if not p.get("alternative")]
    alternatives = [p for p in previews if p.get("alternative")]
    assert any(p.get("instance") is not None for p in ranked)
    assert all(preview.get("trust_requirement") is None for preview in previews)
    assert len(alternatives) == 1
    alt_instance = cast("dict[str, object]", alternatives[0]["instance"])
    inner = cast("dict[str, object]", next(iter(alt_instance.values())))
    assignments = cast("dict[str, object]", inner["shardAssignments"])
    assert list(cast("dict[str, object]", assignments["nodeToRunner"]).keys()) == [
        "ryzen-loser"
    ]


async def test_preview_counts_memory_promised_to_running_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared-memory machine is previewed with the figures the master admits by."""

    api = _build_api()
    node = NodeId("strix")
    api.state.topology.add_node(node)
    view = api._telemetry_view  # pyright: ignore[reportPrivateUsage]
    memory = MemoryUsage(
        ram_total=Memory.from_gb(122),
        ram_available=Memory.from_gb(104),
        swap_total=Memory.from_gb(0),
        swap_available=Memory.from_gb(0),
    )
    view.node_memory[node] = memory
    view.node_system[node] = SystemPerformanceProfile(
        accelerator=AcceleratorMetrics(
            vendor="amd",
            vram_total_bytes=Memory.from_gb(0.5).in_bytes,
            gtt_total_bytes=Memory.from_gb(122).in_bytes,
        )
    )
    view.node_resources[node] = NodeResources(
        backends=frozenset({"llama_server", "llama_server-vulkan"})
    )
    running = _single_node_instance(
        "strix",
        model_card=_card().model_copy(update={"storage_size": Memory.from_gb(50)}),
        resolved_backend="llama_server-vulkan",
    )
    runner = next(iter(running.shard_assignments.runner_to_shard))
    api.state = api.state.model_copy(
        update={
            "instances": {running.instance_id: running},
            "runners": {runner: RunnerReady()},
        }
    )
    seen: list[tuple[Memory, Memory]] = []

    async def _load(_model_id: object) -> ModelCard:
        return _card()

    def _record(
        command: PlaceInstance,
        *,
        node_memory: dict[NodeId, MemoryUsage],
        node_vram: dict[NodeId, Memory],
        **kwargs: object,
    ) -> dict[InstanceId, MlxRingInstance]:
        seen.append((node_memory[node].ram_available, node_vram[node]))
        raise placement_module.PlacementError("no")

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    monkeypatch.setattr(api_main, "get_instance_placements", _record)

    response = TestClient(api.app).get(
        "/instance/previews", params={"model_id": str(_MODEL_ID)}
    )

    assert response.status_code == 200
    reserved_memory, reserved_vram = reserved_placement_inputs(
        view.node_system,
        view.node_memory,
        view.node_resources,
        api.state.instances,
        unreflected=frozenset(),
    )
    assert set(seen) == {(reserved_memory[node].ram_available, reserved_vram[node])}
    # The model is loaded but its pages are cached, so observed memory looks free.
    observed = usable_vram_by_node(
        view.node_system,
        view.node_resources,
        node_memory=view.node_memory,
        current_instances=api.state.instances,
    )
    assert reserved_vram[node] < observed[node]


async def test_preview_names_missing_hardware_as_compatibility_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model no machine can run says which machine it needs beneath the card."""

    api = _build_api()
    client = TestClient(api.app)
    api.state.topology.add_node(NodeId("linux-gpu"))
    message = (
        "No machine in this cluster can run this model: it needs an Apple "
        "Silicon Mac."
    )

    async def _load(_model_id: object) -> ModelCard:
        return _card()

    def _no_capable_machine(
        command: PlaceInstance,
        **kwargs: object,
    ) -> dict[InstanceId, MlxRingInstance]:
        raise placement_module.PlacementNoCapableMachineError(message)

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    monkeypatch.setattr(api_main, "get_instance_placements", _no_capable_machine)

    response = client.get("/instance/previews", params={"model_id": str(_MODEL_ID)})

    assert response.status_code == 200
    payload = cast("dict[str, object]", cast(object, response.json()))
    previews = cast("list[dict[str, object]]", payload["previews"])
    assert previews
    assert all(preview["error"] == message for preview in previews)
    assert all(preview["compatibility_detail"] == message for preview in previews)
    assert all(preview["error_code"] == "no_valid_placement" for preview in previews)


async def test_alternatives_skipped_when_caller_pins_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """node_ids callers already constrained hosts; no alternative fan-out."""

    api = _build_api()
    client = TestClient(api.app)
    api.state.topology.add_node(NodeId("gpu-winner"))
    api.state.topology.add_node(NodeId("ryzen-loser"))

    async def _load(_model_id: object) -> ModelCard:
        return _card()

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))

    calls: list[object] = []

    def _fake_placements(
        command: PlaceInstance,
        **kwargs: object,
    ) -> dict[InstanceId, MlxRingInstance]:
        calls.append(kwargs.get("required_nodes"))
        instance = _single_node_instance("gpu-winner")
        return {instance.instance_id: instance}

    monkeypatch.setattr(api_main, "get_instance_placements", _fake_placements)

    response = client.get(
        "/instance/previews",
        params={"model_id": str(_MODEL_ID), "node_ids": "gpu-winner"},
    )

    assert response.status_code == 200
    # Every planner call carried the caller's constraint; no per-host fan-out.
    assert all(req == {NodeId("gpu-winner")} for req in calls)


async def test_alternatives_use_ranked_single_node_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose single-node placement is Tensor (not Pipeline/MlxRing)
    must still surface losing hosts as alternatives, using the shape the
    ranked pass proved viable (#557)."""

    from skulk.shared.types.worker.instances import InstanceMeta
    from skulk.shared.types.worker.shards import Sharding

    api = _build_api()
    client = TestClient(api.app)
    api.state.topology.add_node(NodeId("gpu-winner"))
    api.state.topology.add_node(NodeId("second-host"))

    async def _load(_model_id: object) -> ModelCard:
        return _card()

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))

    seen_shardings: list[str] = []

    def _fake_placements(
        command: PlaceInstance,
        **kwargs: object,
    ) -> dict[InstanceId, MlxRingInstance]:
        required = cast("set[NodeId] | None", kwargs.get("required_nodes"))
        # Only Tensor sharding places this model single-node.
        if command.sharding != Sharding.Tensor:
            raise ValueError("this model only single-node places under Tensor")
        if required is None:
            seen_shardings.append("ranked")
            instance = _single_node_instance("gpu-winner")
            return {instance.instance_id: instance}
        if required == {NodeId("second-host")}:
            seen_shardings.append("alt")
            instance = _single_node_instance("second-host")
            return {instance.instance_id: instance}
        raise ValueError(f"no viable placement for {required}")

    monkeypatch.setattr(api_main, "get_instance_placements", _fake_placements)
    _ = InstanceMeta  # imported for clarity; shape comes from ranked previews

    response = client.get("/instance/previews", params={"model_id": str(_MODEL_ID)})

    assert response.status_code == 200
    payload = cast("dict[str, object]", cast(object, response.json()))
    previews = cast("list[dict[str, object]]", payload["previews"])
    alternatives = [p for p in previews if p.get("alternative")]
    # The alternative surfaced despite the model never placing under
    # Pipeline/MlxRing, proving the shape came from the ranked pass.
    assert len(alternatives) == 1
    assert alternatives[0]["sharding"] == "Tensor"
    assert "alt" in seen_shardings


async def test_placement_apis_forward_unified_memory_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placement responses must stamp the same UMA-safe context as launch."""

    api = _build_api()
    node_id = NodeId("uma-host")
    api.state.topology.add_node(node_id)
    expected_unified_nodes = frozenset({node_id})

    async def _load(_model_id: object) -> ModelCard:
        return _card()

    def _classify_uma(
        *_args: object, **_kwargs: object
    ) -> frozenset[NodeId]:
        return expected_unified_nodes

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    monkeypatch.setattr(
        api_main,
        "unified_memory_gpu_node_ids",
        _classify_uma,
    )

    seen_unified_nodes: list[object] = []

    def _fake_placements(
        command: PlaceInstance,
        **kwargs: object,
    ) -> dict[InstanceId, MlxRingInstance]:
        del command
        seen_unified_nodes.append(kwargs.get("unified_memory_gpu_nodes"))
        instance = _single_node_instance(str(node_id))
        return {instance.instance_id: instance}

    monkeypatch.setattr(api_main, "get_instance_placements", _fake_placements)

    placement = await api.get_placement(_MODEL_ID)
    previews = await api.get_placement_previews(_MODEL_ID)

    assert placement.shard_assignments.node_to_runner.keys() == {node_id}
    assert previews.previews
    from skulk.shared.models.model_cards import authorized_model_card_digest

    for preview in previews.previews:
        assert preview.card_digest == (
            authorized_model_card_digest(_card())
            if preview.instance is not None else None
        )
    assert seen_unified_nodes
    assert all(value == expected_unified_nodes for value in seen_unified_nodes)


def test_preview_names_the_engine_a_placement_installs() -> None:
    """A shard whose stamped backend installs on demand carries the notice."""
    api = _build_api()
    on_demand = NodeId("on-demand-node")
    ready = NodeId("ready-node")
    api._telemetry_view.apply(  # pyright: ignore[reportPrivateUsage]
        NodeTelemetry(
            node_id=on_demand,
            info=NodeResources(
                backends=frozenset({"comfy", "comfy-cuda"}),
                on_demand_backends=frozenset({"comfy", "comfy-cuda"}),
            ),
        )
    )
    api._telemetry_view.apply(  # pyright: ignore[reportPrivateUsage]
        NodeTelemetry(
            node_id=ready, info=NodeResources(backends=frozenset({"comfy", "comfy-cuda"}))
        )
    )
    engine_install = api._engine_install_for_instance(  # pyright: ignore[reportPrivateUsage]
        _single_node_instance(str(on_demand), resolved_backend="comfy-cuda")
    )
    assert engine_install is not None
    assert engine_install.engine == "comfy"
    assert engine_install.node_ids == [str(on_demand)]
    assert engine_install.approximate_download_bytes == 7 * 1024**3
    assert "will be installed with this model" in engine_install.detail

    assert (
        api._engine_install_for_instance(  # pyright: ignore[reportPrivateUsage]
            _single_node_instance(str(ready), resolved_backend="comfy-cuda")
        )
        is None
    )
    assert (
        api._engine_install_for_instance(  # pyright: ignore[reportPrivateUsage]
            _single_node_instance(str(on_demand))
        )
        is None
    )


def test_preview_quotes_the_size_the_installing_node_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node that keeps no package list still quotes the size the installer reported."""
    import skulk.engines.on_demand as on_demand_module

    api = _build_api()
    installer = NodeId("installer-node")
    build = "d" * 64
    other_build = "e" * 64

    def offer(
        digest: str, size: int | None, tag: str = "tensorfold-rocm"
    ) -> NodeEnginePackage:
        return NodeEnginePackage(
            engine_id="foxlight.tensorfold",
            lane=tag.rpartition("-")[2],
            backend_tag=tag,
            status="offered",
            build=digest,
            download_bytes=size,
        )

    api._telemetry_view.apply(  # pyright: ignore[reportPrivateUsage]
        NodeTelemetry(
            node_id=installer,
            info=NodeResources(
                backends=frozenset({"tensorfold-rocm"}),
                on_demand_backends=frozenset({"tensorfold-rocm"}),
                installable_engine_builds={"tensorfold-rocm": build},
                engine_packages=(
                    offer(build, 1500 * 1024**2, "tensorfold-cuda"),
                    offer(other_build, None),
                    offer(build, 612 * 1024**2),
                ),
            ),
        )
    )

    def kept_list_size(digest: str | None) -> int:
        return 7 * 1024**2 if digest == other_build else 0

    monkeypatch.setattr(
        on_demand_module, "engine_package_download_bytes", kept_list_size
    )

    def quoted(digest: str) -> int:
        notice = api._engine_install_for_instance(  # pyright: ignore[reportPrivateUsage]
            _single_node_instance(
                str(installer),
                resolved_backend="tensorfold-rocm",
                resolved_engine_build=digest,
            )
        )
        assert notice is not None
        return notice.approximate_download_bytes

    # The size is the one reported for this tag and this build, not another
    # lane's; a report without a size falls back to this node's kept list.
    assert quoted(build) == 612 * 1024**2
    assert quoted(other_build) == 7 * 1024**2
    assert quoted("f" * 64) == 0


def test_preview_names_the_engine_package_a_placement_installs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A package the node will install first is announced like a built-in engine."""
    import skulk.engines.on_demand as on_demand_module

    api = _build_api()
    installer = NodeId("installer-node")
    holder = NodeId("holder-node")
    build = "d" * 64
    api._telemetry_view.apply(  # pyright: ignore[reportPrivateUsage]
        NodeTelemetry(
            node_id=installer,
            info=NodeResources(
                backends=frozenset({"tensorfold-rocm"}),
                on_demand_backends=frozenset({"tensorfold-rocm"}),
                installable_engine_builds={"tensorfold-rocm": build},
            ),
        )
    )
    api._telemetry_view.apply(  # pyright: ignore[reportPrivateUsage]
        NodeTelemetry(
            node_id=holder,
            info=NodeResources(
                backends=frozenset({"tensorfold-rocm"}),
                engine_builds={"tensorfold-rocm": build},
            ),
        )
    )
    def known_size(digest: str | None) -> int:
        return 924 * 1024**2 if digest == build else 0

    monkeypatch.setattr(
        on_demand_module, "engine_package_download_bytes", known_size
    )

    notice = api._engine_install_for_instance(  # pyright: ignore[reportPrivateUsage]
        _single_node_instance(
            str(installer),
            resolved_backend="tensorfold-rocm",
            resolved_engine_build=build,
        )
    )
    unsized = api._engine_install_for_instance(  # pyright: ignore[reportPrivateUsage]
        _single_node_instance(
            str(installer),
            resolved_backend="tensorfold-rocm",
            resolved_engine_build="e" * 64,
        )
    )

    assert notice is not None and unsized is not None
    assert notice.engine == "tensorfold"
    assert notice.node_ids == [str(installer)]
    assert notice.approximate_download_bytes == 924 * 1024**2
    assert notice.detail == (
        "The tensorfold engine (about 924 MB) will be installed with this "
        "model, so placement will take longer."
    )
    assert unsized.approximate_download_bytes == 0
    assert "tensorfold engine will be installed" in unsized.detail
    assert (
        api._engine_install_for_instance(  # pyright: ignore[reportPrivateUsage]
            _single_node_instance(
                str(holder),
                resolved_backend="tensorfold-rocm",
                resolved_engine_build=build,
            )
        )
        is None
    )


@pytest.mark.parametrize("installs", [True, False])
def test_quick_launch_returns_the_engine_install_notice(
    monkeypatch: pytest.MonkeyPatch, installs: bool
) -> None:
    """A launch without a preview still tells the caller the engine installs first."""
    api = _build_api()
    node = NodeId("video-node")
    api._telemetry_view.apply(  # pyright: ignore[reportPrivateUsage]
        NodeTelemetry(
            node_id=node,
            info=NodeResources(
                backends=frozenset({"comfy", "comfy-cuda"}),
                on_demand_backends=(
                    frozenset({"comfy", "comfy-cuda"}) if installs else frozenset()
                ),
            ),
        )
    )
    client = TestClient(api.app)

    async def _load(_model_id: object) -> ModelCard:
        return _card()

    def _dry_run(command: PlaceInstance, **_: object) -> dict[InstanceId, Instance]:
        planned = _single_node_instance(str(node), resolved_backend="comfy-cuda")
        return {InstanceId(str(command.command_id)): planned}

    async def _send(_command: object) -> None:
        return None

    monkeypatch.setattr(ModelCard, "load", staticmethod(_load))
    monkeypatch.setattr(api_main, "get_instance_placements", _dry_run)
    monkeypatch.setattr(api, "_send", _send)

    response = client.post("/place_instance", json={"model_id": str(_MODEL_ID)})

    assert response.status_code == 200, response.text
    body = cast(dict[str, object], response.json())
    if not installs:
        assert body["engine_install"] is None
        return
    engine_install = cast(dict[str, object], body["engine_install"])
    assert engine_install["engine"] == "comfy"
    assert engine_install["node_ids"] == [str(node)]
    assert engine_install["approximate_download_bytes"] == 7 * 1024**3
    assert "will be installed with this model" in str(engine_install["detail"])


def test_quick_launch_documents_its_response_in_openapi() -> None:
    """Generated clients can discover the engine-install notice on quick launch."""
    schema = cast(dict[str, dict[str, object]], _build_api().app.openapi())
    path = cast(dict[str, dict[str, object]], schema["paths"]["/place_instance"])
    responses = cast(dict[str, object], path["post"]["responses"])
    assert '"#/components/schemas/CreateInstanceResponse"' in json.dumps(responses["200"])
    schemas = cast(dict[str, object], schema["components"]["schemas"])
    assert '"engine_install"' in json.dumps(schemas["CreateInstanceResponse"])


@pytest.mark.parametrize("installed", [False, True])
def test_quick_launch_quotes_the_overlay_without_claiming_the_base_is_absent(monkeypatch: pytest.MonkeyPatch, installed: bool) -> None:
    """The ordinary placement response discloses the small renderer update."""
    from skulk.provisioning import comfy_extension
    from skulk.provisioning.manifest import COMFY_PIN

    wheel = comfy_extension.ComfyExtensionWheel(filename="skulk_comfy_ltx-0.1.0-py3-none-any.whl", sha256="a" * 64, payload_sha256="b" * 64, size_bytes=40115, comfy_revision=COMFY_PIN, ltx_revision=comfy_extension.LTX_REFERENCE_REVISION, features=("res2s",))
    monkeypatch.setattr(comfy_extension, "PUBLISHED_EXTENSIONS", (wheel,))
    base = f"comfy@{COMFY_PIN}/torch@2.14.0+cu130"
    target = wheel.build_identity(base)
    node = NodeId("video-node")
    telemetry = TelemetryView()
    telemetry.apply(NodeTelemetry(node_id=node, info=NodeResources(backends=frozenset({"comfy-cuda"}), engine_builds={"comfy-cuda": target if installed else base}, installable_engine_builds={"comfy-cuda": target})))
    api = _build_api(telemetry_view=telemetry)

    async def load(_model_id: object) -> ModelCard:
        return _card()

    def dry_run(command: PlaceInstance, **_kwargs: object) -> dict[InstanceId, Instance]:
        return {InstanceId(str(command.command_id)): _single_node_instance(str(node), resolved_backend="comfy-cuda", resolved_engine_build=target)}

    async def send(_command: object) -> None:
        return None

    monkeypatch.setattr(ModelCard, "load", staticmethod(load))
    monkeypatch.setattr(api_main, "get_instance_placements", dry_run)
    monkeypatch.setattr(api, "_send", send)
    response = TestClient(api.app).post("/place_instance", json={"model_id": str(_MODEL_ID)})
    assert response.status_code == 200, response.text
    body = cast(dict[str, object], response.json())
    if installed:
        assert body["engine_install"] is None
    else:
        notice = cast(dict[str, object], body["engine_install"])
        assert notice["engine"] == "comfy" and notice["approximate_download_bytes"] == 40115
        assert "renderer update" in str(notice["detail"]) and "39 KB" in str(notice["detail"])
