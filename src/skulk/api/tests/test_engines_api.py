"""The engines report: what every node said about engine packages, grouped by engine."""

from typing import cast
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

import skulk.api.main as api_main
from skulk.api.engines import (
    EngineChangeResponse,
    EngineRefreshResponse,
    EnginesResponse,
    engines_view,
)
from skulk.api.main import API
from skulk.api.operator_gateway import (
    _required_scopes,  # pyright: ignore[reportPrivateUsage]
)
from skulk.shared.election import ElectionMessage
from skulk.shared.types.commands import (
    CancelEnginePackageOperation,
    ChangeEnginePackage,
    ForwarderCommand,
    ForwarderDownloadCommand,
    SetEnginePackagePin,
    StartEnginePackageOperation,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import (
    EnginePackageOperation,
    NodeEnginePackage,
)
from skulk.shared.types.engine_pins import EnginePackagePin
from skulk.shared.types.events import (
    EnginePackageChangeCompleted,
    EnginePackageOperationCompleted,
    EnginePackagePinRefused,
    EnginePackagePinSet,
    IndexedEvent,
)
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
from skulk.utils.channels import channel

BUILD = "c" * 64
OLDER = "b" * 64
OFFERED = "d" * 64

HELD = NodeEnginePackage(
    engine_id="foxlight.tensorfold",
    lane="rocm",
    backend_tag="tensorfold-rocm",
    status="active",
    build=BUILD,
    engine_version="1.3.3",
    generation=4,
    publisher="foxlight",
    installed_builds=(OLDER, BUILD),
    rollback_build=OLDER,
    overhead_bytes=2 * 1024**3,
)
DAMAGED = NodeEnginePackage(
    engine_id="foxlight.tensorfold",
    lane="cpu",
    backend_tag="tensorfold-cpu",
    status="unusable",
    installed_builds=(BUILD,),
    problem="installation_damaged",
)
OFFER = NodeEnginePackage(
    engine_id="acme.other_engine",
    lane="cuda",
    backend_tag="other_engine-cuda",
    status="offered",
    build=OFFERED,
    engine_version="0.9",
    generation=1,
    channel="candidate",
    download_bytes=70 * 1024**2,
    overhead_bytes=1024**3,
)


def _build_api() -> API:
    command_sender, _ = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    _, event_receiver = channel[IndexedEvent]()
    _, election_receiver = channel[ElectionMessage]()
    return API(
        NodeId("test-node"),
        port=52415,
        event_receiver=event_receiver,
        command_sender=command_sender,
        download_command_sender=download_sender,
        election_receiver=election_receiver,
        enable_event_log=False,
        mount_dashboard=False,
    )


def test_packages_are_grouped_by_engine_and_ordered_by_node_then_lane() -> None:
    view = engines_view(
        {
            NodeId("node-b"): NodeResources(engine_packages=(HELD,)),
            NodeId("node-a"): NodeResources(engine_packages=(HELD, DAMAGED, OFFER)),
            NodeId("node-c"): NodeResources(),
        },
        packages_enabled=True,
    )

    assert [engine.engine_id for engine in view.engines] == [
        "acme.other_engine",
        "foxlight.tensorfold",
    ]
    assert [engine.name for engine in view.engines] == ["other_engine", "tensorfold"]
    assert [
        (entry.node_id, entry.package.lane) for entry in view.engines[1].nodes
    ] == [("node-a", "cpu"), ("node-a", "rocm"), ("node-b", "rocm")]
    assert view.engines[0].nodes[0].package == OFFER


def test_a_cluster_with_no_engine_package_reports_none() -> None:
    """No packages, no difference: built-in engines are not listed here."""
    view = engines_view(
        {NodeId("node-a"): NodeResources(backends=frozenset({"llama_cpp-vulkan"}))},
        packages_enabled=True,
    )

    assert view.engines == []


def test_a_node_with_no_package_sends_the_telemetry_it_sent_before() -> None:
    """The new field is absent from the wire unless a node has something to say."""
    plain = NodeResources().model_dump(mode="json", by_alias=True)
    reporting = NodeResources(engine_packages=(HELD,))

    assert "enginePackages" not in plain
    assert NodeResources.model_validate_json(
        reporting.model_dump_json(by_alias=True)
    ).engine_packages == (HELD,)


def test_the_route_serves_what_the_nodes_advertised() -> None:
    api = _build_api()
    api._telemetry_view.node_resources[NodeId("node-a")] = NodeResources(  # pyright: ignore[reportPrivateUsage]
        engine_packages=(HELD, DAMAGED)
    )

    response = TestClient(api.app).get("/v1/engines")

    assert response.status_code == 200
    # The wire uses camel-case names.
    assert '"packagesEnabled":true' in response.text.replace(" ", "")
    assert '"rollbackBuild"' in response.text
    body = EnginesResponse.model_validate_json(response.text)
    assert body.packages_enabled is True
    assert [engine.engine_id for engine in body.engines] == ["foxlight.tensorfold"]
    lanes = body.engines[0].nodes
    assert [entry.package for entry in lanes] == [DAMAGED, HELD]
    assert {entry.node_id for entry in lanes} == {"node-a"}


def test_the_route_says_when_packages_are_turned_off_here(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_main, "engine_packages_disabled", lambda: True)

    response = TestClient(_build_api().app).get("/v1/engines")

    assert EnginesResponse.model_validate_json(response.text) == EnginesResponse(
        packages_enabled=False, engines=[]
    )


def test_the_route_is_in_the_openapi_document() -> None:
    document = cast("dict[str, dict[str, dict[str, dict[str, object]]]]", _build_api().app.openapi())
    operation = document["paths"]["/v1/engines"]["get"]

    assert operation["tags"] == ["Engines"]
    assert operation["summary"]
    assert operation["description"]


NODE = NodeId("node-a")


def _api_holding(*packages: NodeEnginePackage) -> API:
    api = _build_api()
    api._telemetry_view.node_resources[NODE] = NodeResources(  # pyright: ignore[reportPrivateUsage]
        engine_packages=packages
    )
    return api


def _answering(
    api: API,
    *,
    code: str | None = None,
    after: NodeResources | None = None,
    sent: list[ChangeEnginePackage] | None = None,
) -> AsyncMock:
    """Stand in for the master and the node: answer each change at once."""

    async def send(command: object) -> None:
        assert isinstance(command, ChangeEnginePackage)
        if sent is not None:
            sent.append(command)
        api._engine_change_results[command.command_id] = EnginePackageChangeCompleted(  # pyright: ignore[reportPrivateUsage]
            request_id=command.command_id,
            target_node=command.target_node,
            owner_node=command.owner_node,
            success=code is None,
            code=code,
            resources=(after or NodeResources()) if code is None else None,
        )
        api._engine_change_events[command.command_id].set()  # pyright: ignore[reportPrivateUsage]

    return AsyncMock(side_effect=send)


def test_activating_a_build_asks_the_node_and_returns_what_it_then_holds() -> None:
    api = _api_holding(HELD)
    moved = HELD.model_copy(update={"build": OLDER, "rollback_build": BUILD})
    sent: list[ChangeEnginePackage] = []

    with patch.object(
        api,
        "_send",
        new=_answering(api, after=NodeResources(engine_packages=(moved,)), sent=sent),
    ):
        response = TestClient(api.app).post(
            "/v1/engines/foxlight.tensorfold/activate",
            json={"nodeId": "node-a", "lane": "rocm", "build": OLDER},
        )

    assert response.status_code == 200
    body = EngineChangeResponse.model_validate_json(response.text)
    assert (body.node_id, body.engine_id, body.lane, body.action) == (
        "node-a",
        "foxlight.tensorfold",
        "rocm",
        "activate",
    )
    assert body.package == moved
    assert '"rollbackBuild"' in response.text
    assert [
        (each.target_node, each.owner_node, each.engine_id, each.lane, each.action, each.build)
        for each in sent
    ] == [(NODE, api.node_id, "foxlight.tensorfold", "rocm", "activate", OLDER)]
    # Nothing is kept once the answer has been read.
    assert api._engine_change_events == {}  # pyright: ignore[reportPrivateUsage]
    assert api._engine_change_results == {}  # pyright: ignore[reportPrivateUsage]


def test_a_rollback_names_the_earlier_build_and_removing_the_package_may_leave_none() -> None:
    api = _api_holding(HELD)
    sent: list[ChangeEnginePackage] = []

    with patch.object(api, "_send", new=_answering(api, sent=sent)):
        client = TestClient(api.app)
        rolled_back = client.post(
            "/v1/engines/foxlight.tensorfold/rollback",
            json={"nodeId": "node-a", "lane": "rocm"},
        )
        removed_one = client.post(
            "/v1/engines/foxlight.tensorfold/remove",
            json={"nodeId": "node-a", "lane": "rocm", "build": OLDER},
        )
        removed_all = client.post(
            "/v1/engines/foxlight.tensorfold/remove",
            json={"nodeId": "node-a", "lane": "rocm"},
        )

    assert [rolled_back.status_code, removed_one.status_code, removed_all.status_code] == [
        200,
        200,
        200,
    ]
    assert [(each.action, each.build) for each in sent] == [
        # The earlier build the node reported, so the request is safe to read twice.
        ("rollback", OLDER),
        ("remove", OLDER),
        ("remove", None),
    ]
    assert removed_all.json()["package"] is None


def test_a_node_that_goes_on_offering_a_removed_package_is_reported_so() -> None:
    api = _api_holding(HELD)
    offered = HELD.model_copy(
        update={"status": "offered", "installed_builds": (), "rollback_build": None}
    )

    with patch.object(
        api, "_send", new=_answering(api, after=NodeResources(engine_packages=(offered,)))
    ):
        response = TestClient(api.app).post(
            "/v1/engines/foxlight.tensorfold/remove",
            json={"nodeId": "node-a", "lane": "rocm"},
        )

    assert response.json()["package"]["status"] == "offered"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        # A node nobody has heard from.
        ("foxlight.tensorfold/rollback", {"nodeId": "node-z", "lane": "rocm"}),
        # A lane the node does not report.
        ("foxlight.tensorfold/rollback", {"nodeId": "node-a", "lane": "metal"}),
        # An engine the node does not report.
        ("acme.absent/rollback", {"nodeId": "node-a", "lane": "rocm"}),
        # A package the node is only offered has nothing on disk to change.
        ("acme.other_engine/remove", {"nodeId": "node-a", "lane": "cuda"}),
    ],
)
def test_a_package_no_node_holds_is_not_found_and_nothing_is_sent(
    path: str, body: dict[str, str]
) -> None:
    api = _api_holding(HELD, OFFER)

    with patch.object(api, "_send", new=AsyncMock()) as send:
        response = TestClient(api.app).post(f"/v1/engines/{path}", json=body)

    assert response.status_code == 404
    assert "/v1/engines" in response.json()["error"]["message"]
    send.assert_not_awaited()


def test_a_rollback_with_no_earlier_build_is_not_found_and_nothing_is_sent() -> None:
    api = _api_holding(HELD.model_copy(update={"rollback_build": None}))

    with patch.object(api, "_send", new=AsyncMock()) as send:
        response = TestClient(api.app).post(
            "/v1/engines/foxlight.tensorfold/rollback",
            json={"nodeId": "node-a", "lane": "rocm"},
        )

    assert response.status_code == 404
    assert "keeps no earlier" in response.json()["error"]["message"]
    send.assert_not_awaited()


@pytest.mark.parametrize(
    ("code", "status", "words"),
    [
        ("generation_missing", 404, "does not hold that build"),
        ("node_unavailable", 404, "not a live member"),
        ("generation_active", 409, "Activate another build first"),
        ("generation_in_use", 409, "Stop it first"),
        ("installation_damaged", 409, "not intact"),
        ("skulk_version_unsupported", 409, "cannot run that build"),
        ("protocol_unsupported", 409, "cannot run that build"),
        ("adapter_python_unsupported", 409, "cannot run that build"),
        ("packages_disabled", 409, "turned off"),
        ("change_failed", 500, "did not confirm"),
        ("some_code_from_a_newer_node", 500, "did not confirm"),
    ],
)
def test_a_refusal_is_explained_to_a_person(code: str, status: int, words: str) -> None:
    api = _api_holding(HELD)

    with patch.object(api, "_send", new=_answering(api, code=code)):
        response = TestClient(api.app).post(
            "/v1/engines/foxlight.tensorfold/remove",
            json={"nodeId": "node-a", "lane": "rocm", "build": BUILD},
        )

    assert response.status_code == status
    assert words in response.json()["error"]["message"]


def test_a_node_that_does_not_answer_is_reported_as_unconfirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_main, "_ENGINE_CHANGE_CONFIRM_SECONDS", 0.05)
    api = _api_holding(HELD)

    with patch.object(api, "_send", new=AsyncMock()) as send:
        response = TestClient(api.app).post(
            "/v1/engines/foxlight.tensorfold/rollback",
            json={"nodeId": "node-a", "lane": "rocm"},
        )

    assert response.status_code == 503
    assert "has not answered" in response.json()["error"]["message"]
    send.assert_awaited_once()
    assert api._engine_change_events == {}  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("activate", {"nodeId": "node-a", "lane": "rocm"}),
        ("activate", {"nodeId": "node-a", "lane": "rocm", "build": "abc"}),
        ("activate", {"nodeId": "node-a", "lane": "gpu", "build": BUILD}),
        ("remove", {"nodeId": "node-a", "lane": "rocm", "build": "../" + "c" * 61}),
        ("rollback", {"lane": "rocm"}),
    ],
)
def test_a_malformed_change_is_refused_before_anything_is_sent(
    path: str, body: dict[str, str]
) -> None:
    api = _api_holding(HELD)

    with patch.object(api, "_send", new=AsyncMock()) as send:
        response = TestClient(api.app).post(
            f"/v1/engines/foxlight.tensorfold/{path}", json=body
        )

    assert response.status_code == 422
    send.assert_not_awaited()


NEWER = "e" * 64


def test_list_engines_overlays_replicated_pins_update_metadata_and_operations() -> None:
    api = _build_api()
    with_update = HELD.model_copy(
        update={
            "available_build": NEWER,
            "available_engine_version": "1.4.0",
            "available_generation": 5,
            "available_channel": "stable",
            "available_download_bytes": 120 * 1024**2,
            "update_available": True,
        }
    )
    staged = NodeEnginePackage(
        engine_id="foxlight.tensorfold",
        lane="vulkan",
        backend_tag="tensorfold-vulkan",
        status="staged",
        installed_builds=(NEWER,),
    )
    in_flight = EnginePackageOperation(
        operation_id="op-stage-1",
        node_id="node-a",
        engine_id="foxlight.tensorfold",
        lane="rocm",
        kind="stage",
        target_build=NEWER,
        phase="downloading",
        bytes_downloaded=50,
        bytes_total=100,
        started_at_unix_ms=100,
        updated_at_unix_ms=200,
    )
    pin = EnginePackagePin(
        node_id=NODE,
        engine_id="foxlight.tensorfold",
        lane="rocm",
        revision=3,
        pinned_build=BUILD,
    )
    api.state = State(engine_package_pins={NODE: {pin.slot: pin}})
    api._telemetry_view.node_resources[NODE] = NodeResources(  # pyright: ignore[reportPrivateUsage]
        engine_packages=(with_update, staged),
        engine_package_operations=(in_flight,),
    )

    response = TestClient(api.app).get("/v1/engines")

    assert response.status_code == 200
    body = EnginesResponse.model_validate_json(response.text)
    lanes = {entry.package.lane: entry.package for entry in body.engines[0].nodes}
    assert lanes["rocm"].pinned_build == BUILD
    assert lanes["rocm"].pin_revision == 3
    assert lanes["rocm"].available_build == NEWER
    assert lanes["rocm"].available_engine_version == "1.4.0"
    assert lanes["rocm"].available_generation == 5
    assert lanes["rocm"].available_channel == "stable"
    assert lanes["rocm"].available_download_bytes == 120 * 1024**2
    assert lanes["rocm"].update_available is True
    assert lanes["vulkan"].status == "staged"
    assert body.operations == [in_flight]


def test_refresh_dispatches_per_node_and_supports_single_node_or_all_nodes() -> None:
    api = _build_api()
    api._telemetry_view.node_resources[NodeId("node-a")] = NodeResources(  # pyright: ignore[reportPrivateUsage]
        engine_packages=(HELD,)
    )
    api._telemetry_view.node_resources[NodeId("node-b")] = NodeResources(  # pyright: ignore[reportPrivateUsage]
        engine_packages=(OFFER,)
    )
    sent: list[StartEnginePackageOperation] = []

    async def capture(command: object) -> None:
        assert isinstance(command, StartEnginePackageOperation)
        sent.append(command)

    with patch.object(api, "_send", new=AsyncMock(side_effect=capture)):
        client = TestClient(api.app)
        all_resp = client.post("/v1/engines/refresh")
        one_resp = client.post(
            "/v1/engines/refresh",
            json={"nodeId": "node-a", "offline": True, "operationId": "refresh-a-1"},
        )
        replay_resp = client.post(
            "/v1/engines/refresh",
            json={"nodeId": "node-a", "offline": True, "operationId": "refresh-a-1"},
        )
        missing_resp = client.post("/v1/engines/refresh", json={"nodeId": "node-z"})
        bad_id_resp = client.post(
            "/v1/engines/refresh", json={"operationId": "multi-op"}
        )

    assert all_resp.status_code == 202
    all_body = EngineRefreshResponse.model_validate_json(all_resp.text)
    assert [op.node_id for op in all_body.operations] == ["node-a", "node-b"]
    assert all(op.kind == "refresh" for op in all_body.operations)

    assert one_resp.status_code == 202
    assert replay_resp.status_code == 202
    assert len(sent) == 3  # 2 for all_resp + 1 for one_resp; replay did not re-send
    assert sent[-1].target_node == NodeId("node-a")
    assert sent[-1].offline is True
    assert sent[-1].operation_id == "refresh-a-1"

    assert missing_resp.status_code == 404
    assert bad_id_resp.status_code == 422


def test_install_resolves_channel_recommendation_and_is_idempotent() -> None:
    with_update = HELD.model_copy(
        update={"available_build": NEWER, "update_available": True}
    )
    api = _api_holding(with_update, OFFER)
    sent: list[StartEnginePackageOperation] = []

    async def capture(command: object) -> None:
        assert isinstance(command, StartEnginePackageOperation)
        sent.append(command)

    with patch.object(api, "_send", new=AsyncMock(side_effect=capture)):
        client = TestClient(api.app)
        staged = client.post(
            "/v1/engines/foxlight.tensorfold/install",
            json={"nodeId": "node-a", "lane": "rocm", "operationId": "stage-1"},
        )
        replayed = client.post(
            "/v1/engines/foxlight.tensorfold/install",
            json={"nodeId": "node-a", "lane": "rocm", "operationId": "stage-1"},
        )
        conflict = client.post(
            "/v1/engines/foxlight.tensorfold/update",
            json={"nodeId": "node-a", "lane": "rocm", "operationId": "stage-1"},
        )
        offered_stage = client.post(
            "/v1/engines/acme.other_engine/install",
            json={"nodeId": "node-a", "lane": "cuda"},
        )
        unknown_rec = client.post(
            "/v1/engines/foxlight.tensorfold/install",
            json={"nodeId": "node-a", "lane": "metal"},
        )

    assert staged.status_code == 202
    op = EnginePackageOperation.model_validate_json(staged.text)
    assert op.kind == "stage"
    assert op.target_build == NEWER
    assert replayed.status_code == 202
    assert EnginePackageOperation.model_validate_json(replayed.text).operation_id == "stage-1"
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "operation_id_conflict"
    assert offered_stage.status_code == 202
    assert EnginePackageOperation.model_validate_json(offered_stage.text).target_build == OFFERED
    assert unknown_rec.status_code == 404
    assert len(sent) == 2
    assert sent[0].target_build == NEWER
    assert sent[1].target_build == OFFERED


def test_update_enforces_expected_active_build_and_pin_guards() -> None:
    with_update = HELD.model_copy(
        update={"available_build": NEWER, "update_available": True}
    )
    api = _api_holding(with_update)
    pin = EnginePackagePin(
        node_id=NODE,
        engine_id="foxlight.tensorfold",
        lane="rocm",
        revision=2,
        pinned_build=BUILD,
    )
    api.state = State(engine_package_pins={NODE: {pin.slot: pin}})
    sent: list[StartEnginePackageOperation] = []

    async def capture(command: object) -> None:
        assert isinstance(command, StartEnginePackageOperation)
        sent.append(command)

    with patch.object(api, "_send", new=AsyncMock(side_effect=capture)):
        client = TestClient(api.app)
        pin_blocked = client.post(
            "/v1/engines/foxlight.tensorfold/update",
            json={"nodeId": "node-a", "lane": "rocm"},
        )
        stale_rev = client.post(
            "/v1/engines/foxlight.tensorfold/update",
            json={
                "nodeId": "node-a",
                "lane": "rocm",
                "pinAction": "pin_target",
                "expectedPinRevision": 1,
            },
        )
        wrong_active = client.post(
            "/v1/engines/foxlight.tensorfold/update",
            json={
                "nodeId": "node-a",
                "lane": "rocm",
                "expectedActiveBuild": OLDER,
                "pinAction": "clear_pin",
                "expectedPinRevision": 2,
            },
        )
        ok_clear = client.post(
            "/v1/engines/foxlight.tensorfold/update",
            json={
                "nodeId": "node-a",
                "lane": "rocm",
                "expectedActiveBuild": BUILD,
                "pinAction": "clear_pin",
                "expectedPinRevision": 2,
            },
        )

    assert pin_blocked.status_code == 409
    assert pin_blocked.json()["code"] == "pin_conflict"
    assert pin_blocked.json()["currentRevision"] == 2
    assert pin_blocked.json()["currentPinnedBuild"] == BUILD

    assert stale_rev.status_code == 409
    assert stale_rev.json()["code"] == "pin_revision_conflict"
    assert stale_rev.json()["currentRevision"] == 2

    assert wrong_active.status_code == 409
    assert wrong_active.json()["code"] == "active_build_changed"

    assert ok_clear.status_code == 202
    assert len(sent) == 1
    assert sent[0].kind == "update"
    assert sent[0].target_build == NEWER
    assert sent[0].expected_active_build == BUILD
    assert sent[0].pin_action == "clear"
    assert sent[0].expected_pin_revision == 2


def test_operation_get_and_cancel_surface_progress_and_committed_build() -> None:
    in_flight = EnginePackageOperation(
        operation_id="op-live-1",
        node_id="node-a",
        engine_id="foxlight.tensorfold",
        lane="rocm",
        kind="update",
        target_build=NEWER,
        phase="downloading",
        bytes_downloaded=256,
        bytes_total=1024,
        started_at_unix_ms=10,
        updated_at_unix_ms=20,
    )
    committed = EnginePackageOperation(
        operation_id="op-done-1",
        node_id="node-a",
        engine_id="foxlight.tensorfold",
        lane="rocm",
        kind="update",
        target_build=NEWER,
        phase="completed",
        committed_active_build=NEWER,
        started_at_unix_ms=10,
        updated_at_unix_ms=50,
    )
    api = _build_api()
    api._telemetry_view.node_resources[NODE] = NodeResources(  # pyright: ignore[reportPrivateUsage]
        engine_packages=(HELD,),
        engine_package_operations=(in_flight, committed),
    )
    cancelled: list[CancelEnginePackageOperation] = []

    async def capture_cancel(command: object) -> None:
        assert isinstance(command, CancelEnginePackageOperation)
        cancelled.append(command)

    with patch.object(api, "_send", new=AsyncMock(side_effect=capture_cancel)):
        client = TestClient(api.app)
        got = client.get("/v1/engines/operations/op-live-1")
        missing = client.get("/v1/engines/operations/op-missing")
        cancel_live = client.delete("/v1/engines/operations/op-live-1")
        cancel_done = client.delete("/v1/engines/operations/op-done-1")
        cancel_missing = client.delete("/v1/engines/operations/op-missing")

    assert got.status_code == 200
    assert EnginePackageOperation.model_validate_json(got.text) == in_flight
    assert missing.status_code == 404
    assert cancel_missing.status_code == 404

    assert cancel_live.status_code == 200
    assert len(cancelled) == 1
    assert cancelled[0].operation_id == "op-live-1"
    assert cancelled[0].target_node == NODE

    assert cancel_done.status_code == 200
    done_body = EnginePackageOperation.model_validate_json(cancel_done.text)
    assert done_body.committed_active_build == NEWER
    # Already terminal: no cancel command was dispatched.
    assert len(cancelled) == 1


def test_pin_put_and_delete_return_pin_or_typed_conflict() -> None:
    api = _api_holding(HELD)
    sent: list[SetEnginePackagePin] = []

    async def answer_pin(command: object) -> None:
        assert isinstance(command, SetEnginePackagePin)
        sent.append(command)
        if command.expected_revision == 99:
            api._engine_pin_results[command.command_id] = EnginePackagePinRefused(  # pyright: ignore[reportPrivateUsage]
                mutation_command_id=command.command_id,
                node_id=command.node_id,
                engine_id=command.engine_id,
                lane=command.lane,
                code="pin_revision_conflict",
                expected_revision=99,
                current_revision=1,
                current_pinned_build=BUILD,
            )
        else:
            api._engine_pin_results[command.command_id] = EnginePackagePinSet(  # pyright: ignore[reportPrivateUsage]
                mutation_command_id=command.command_id,
                pin=EnginePackagePin(
                    node_id=command.node_id,
                    engine_id=command.engine_id,
                    lane=command.lane,
                    revision=command.expected_revision + 1,
                    pinned_build=command.pinned_build,
                ),
            )
        api._engine_pin_events[command.command_id].set()  # pyright: ignore[reportPrivateUsage]

    with patch.object(api, "_send", new=AsyncMock(side_effect=answer_pin)):
        client = TestClient(api.app)
        pinned = client.put(
            "/v1/engines/foxlight.tensorfold/pin",
            json={
                "nodeId": "node-a",
                "lane": "rocm",
                "build": BUILD,
                "expectedRevision": 0,
            },
        )
        stale = client.put(
            "/v1/engines/foxlight.tensorfold/pin",
            json={
                "nodeId": "node-a",
                "lane": "rocm",
                "build": OLDER,
                "expectedRevision": 99,
            },
        )
        unpinned_query = client.delete(
            "/v1/engines/foxlight.tensorfold/pin",
            params={"nodeId": "node-a", "lane": "rocm", "expectedRevision": 1},
        )
        unpinned_body = client.request(
            "DELETE",
            "/v1/engines/foxlight.tensorfold/pin",
            json={"nodeId": "node-a", "lane": "rocm", "expectedRevision": 2},
        )

    assert pinned.status_code == 200
    pin_obj = EnginePackagePin.model_validate_json(pinned.text)
    assert pin_obj.revision == 1
    assert pin_obj.pinned_build == BUILD

    assert stale.status_code == 409
    assert stale.json()["code"] == "pin_revision_conflict"
    assert stale.json()["currentRevision"] == 1
    assert stale.json()["currentPinnedBuild"] == BUILD

    assert unpinned_query.status_code == 200
    tomb = EnginePackagePin.model_validate_json(unpinned_query.text)
    assert tomb.revision == 2
    assert tomb.pinned_build is None

    assert unpinned_body.status_code == 200
    tomb2 = EnginePackagePin.model_validate_json(unpinned_body.text)
    assert tomb2.revision == 3
    assert tomb2.pinned_build is None


def test_guarded_activate_and_rollback_forward_guards_and_normalize_clear_pin() -> None:
    api = _api_holding(HELD)
    sent: list[ChangeEnginePackage] = []

    with patch.object(
        api,
        "_send",
        new=_answering(api, after=NodeResources(engine_packages=(HELD,)), sent=sent),
    ):
        client = TestClient(api.app)
        act_resp = client.post(
            "/v1/engines/foxlight.tensorfold/activate",
            json={
                "nodeId": "node-a",
                "lane": "rocm",
                "build": OLDER,
                "expectedActiveBuild": BUILD,
                "requireExpectedActiveBuild": True,
                "pinAction": "clear_pin",
                "expectedPinRevision": 1,
            },
        )
        rb_resp = client.post(
            "/v1/engines/foxlight.tensorfold/rollback",
            json={
                "nodeId": "node-a",
                "lane": "rocm",
                "expectedActiveBuild": BUILD,
                "pinAction": "pin_target",
                "expectedPinRevision": 2,
            },
        )

    assert act_resp.status_code == 200
    assert rb_resp.status_code == 200
    assert sent[0].expected_active_build == BUILD
    assert sent[0].require_expected_active_build is True
    assert sent[0].pin_action == "clear"
    assert sent[0].expected_pin_revision == 1
    assert sent[1].expected_active_build == BUILD
    assert sent[1].pin_action == "pin_target"
    assert sent[1].expected_pin_revision == 2


def test_new_engine_routes_enforce_operator_write_scopes_and_openapi_metadata() -> None:
    api = _build_api()
    document = cast(
        "dict[str, dict[str, dict[str, dict[str, object]]]]", api.app.openapi()
    )
    expected_routes = [
        ("get", "/v1/engines"),
        ("post", "/v1/engines/refresh"),
        ("get", "/v1/engines/operations/{operation_id}"),
        ("delete", "/v1/engines/operations/{operation_id}"),
        ("post", "/v1/engines/{engine_id}/install"),
        ("post", "/v1/engines/{engine_id}/update"),
        ("post", "/v1/engines/{engine_id}/activate"),
        ("post", "/v1/engines/{engine_id}/rollback"),
        ("post", "/v1/engines/{engine_id}/remove"),
        ("put", "/v1/engines/{engine_id}/pin"),
        ("delete", "/v1/engines/{engine_id}/pin"),
    ]
    for method, path in expected_routes:
        operation = document["paths"][path][method]
        assert operation["tags"] == ["Engines"]
        assert operation["summary"]
        assert operation["description"]
        expected_scope = ("cluster:read",) if method == "get" else ("operations:write",)
        assert (
            _required_scopes(
                {"type": "http", "method": method.upper(), "path": path}
            )
            == expected_scope
        )


def test_refresh_wait_captures_operation_completed_and_updates_inventory() -> None:
    api = _api_holding(HELD)
    updated_pkg = HELD.model_copy(
        update={"available_build": NEWER, "update_available": True}
    )

    async def complete_refresh(command: object) -> None:
        assert isinstance(command, StartEnginePackageOperation)
        done_op = EnginePackageOperation(
            operation_id=command.operation_id,
            node_id=str(command.target_node),
            kind="refresh",
            phase="completed",
            message="Engine package discovery refreshed.",
            started_at_unix_ms=10,
            updated_at_unix_ms=20,
        )
        fresh_resources = NodeResources(
            engine_packages=(updated_pkg,),
            engine_package_operations=(done_op,),
        )
        completed = EnginePackageOperationCompleted(
            request_id=command.command_id,
            target_node=command.target_node,
            owner_node=command.owner_node,
            operation=done_op,
            resources=fresh_resources,
        )
        api._record_api_engine_operation(done_op)  # pyright: ignore[reportPrivateUsage]
        api._telemetry_view.node_resources[command.target_node] = fresh_resources  # pyright: ignore[reportPrivateUsage]
        api._engine_operation_results[command.command_id] = completed  # pyright: ignore[reportPrivateUsage]
        api._engine_operation_events[command.command_id].set()  # pyright: ignore[reportPrivateUsage]

    with patch.object(api, "_send", new=AsyncMock(side_effect=complete_refresh)):
        response = TestClient(api.app).post(
            "/v1/engines/refresh", json={"nodeId": "node-a", "wait": True}
        )

    assert response.status_code == 202
    body = EngineRefreshResponse.model_validate_json(response.text)
    assert body.operations[0].phase == "completed"
    assert body.engines.engines[0].nodes[0].package.available_build == NEWER
