# pyright: reportPrivateUsage=false
"""Managed Find must work without the desktop and never expose desktop authority."""

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from skulk.api.main import API
from skulk.api.preservation import create_preservation_router
from skulk.store.model_store import ModelStore
from skulk.store.preservation_host import PreservationHost
from skulk.store.tests.test_preservation_sharing import empty_host


def client_for(
    owner: PreservationHost, address: str = "127.0.0.1"
) -> httpx.AsyncClient:
    async def provider() -> PreservationHost:
        return owner

    app = FastAPI()
    app.include_router(
        create_preservation_router(provider, API.require_preservation_operator)
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(address, 1000)),
        base_url="http://localhost",
    )


async def send(
    client: httpx.AsyncClient, action: str, **fields: object
) -> httpx.Response:
    return await client.post(
        "/preservation/find",
        json={
            "owner_id": "1" * 64,
            "schema_version": "sovereign.find.v1",
            "action": action,
            "input": fields,
        },
    )


@pytest.mark.asyncio
async def test_find_authority(tmp_path: Path) -> None:
    host = empty_host(tmp_path)
    try:
        async with client_for(host, "8.8.8.8") as client:
            assert (await send(client, "find-page")).status_code == 403
        async with client_for(host) as client:
            page = await client.get("/preservation/library")
            assert page.json()["sovereign_find"] == "sovereign.find.v1"
            for action in (
                "community-choose",
                "hub-token-set",
                "library-setup",
                "adopt-review",
                "skulk-start",
                "sharing-review",
            ):
                assert (await send(client, action)).status_code == 422
            for fields in (
                {"kind": "publish"},
                {"kind": "receive", "origin": "local", "path": "/private"},
                {"kind": "restore"},
            ):
                assert (await send(client, "plan", **fields)).status_code == 409
            assert (
                await send(
                    client,
                    "openface-source",
                    enabled=True,
                    source="https://example.org",
                )
            ).status_code == 409
            assert not (host.root / "sovereign-find").exists()
            assert (
                await send(client, "start", plan_id="a" * 64, confirmed=True)
            ).status_code == 409
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_saved_search_survives_restart(tmp_path: Path) -> None:
    host = empty_host(tmp_path)
    for first in (True, False):
        if not first:
            host = PreservationHost(
                ModelStore(tmp_path / "models"), tmp_path / "private"
            )
        try:
            async with client_for(host) as client:
                if first:
                    assert (await send(client, "hub-consent", enabled=False)).is_success
                    assert (
                        await send(client, "openface-source", enabled=True)
                    ).is_success
                status = await send(client, "find-page", offset=0)
                assert status.is_success, status.text
                assert status.json()["openface_search"] is True
                assert status.json()["hub_search"] is False
                assert status.json()["openface_links"] is True
                assert "hub_token" not in status.json()
                assert str(tmp_path) not in status.text
                copies = await send(client, "copy-search", query="model.gguf", offset=0)
                assert copies.json()["results"] == []
                listing = await send(client, "search", query="model.gguf", offset=0)
                assert listing.json()["results"] == []
        finally:
            await host.close()


@pytest.mark.asyncio
async def test_managed_find_uses_one_store_owner_across_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real Find router from a second ASGI node without a second owner."""
    from foxlight_model_preservation.local_host.owner import LocalOwner
    from pydantic import JsonValue

    from skulk.api.tests.test_preservation_forwarding import (
        client_for as worker_client,
    )
    from skulk.api.tests.test_preservation_forwarding import (
        store_is_remote,
        this_node,
    )
    from skulk.store.tests.test_sovereign_keep import enroll

    host = empty_host(tmp_path)

    async def provider() -> PreservationHost:
        return host

    owner = FastAPI()
    owner.include_router(
        create_preservation_router(provider, API.require_preservation_operator)
    )
    upstream = httpx.ASGITransport(app=owner, client=("100.108.198.107", 51000))
    worker = this_node(store_is_remote, upstream)
    try:
        async with worker_client(worker) as client:
            initial = await send(client, "find-page", offset=0)
            assert initial.json()["source_choice_pending"] is True
            assert (
                initial.json()["openface_tracker"]
                is initial.json()["pirate_face_tracker"]
                is False
            )
            assert (await send(client, "browse-sources", choice="all")).is_success
            page = await send(client, "find-page", offset=0)
            assert page.json()["source_choice_pending"] is False
            assert page.json()["sovereign_swarm"] and page.json()["pirate_face_swarm"]
            assert (
                page.json()["openface_tracker"] and page.json()["pirate_face_tracker"]
            )
            assert (await send(client, "pirate-face-tracker", enabled=False)).is_success
            assert (await send(client, "openface-tracker", enabled=False)).is_success
            assert (await send(client, "openface-tracker", enabled=True)).is_success
        async with client_for(host) as local:
            assert (await send(local, "find-page", offset=0)).json()[
                "pirate_face_tracker"
            ] is False
            assert (await send(local, "find-page", offset=0)).json()[
                "openface_search"
            ] is True
            assert (await send(local, "find-page", offset=0)).json()[
                "openface_tracker"
            ] is True
            assert (await send(local, "openface-swarm", enabled=False)).is_success
            assert (await send(local, "find-page", offset=0)).json()[
                "openface_tracker"
            ] is False
            assert (await send(local, "openface-source", enabled=False)).is_success
        async with worker_client(worker) as client:
            assert (await send(client, "find-page", offset=0)).json()[
                "openface_search"
            ] is False
            folder = tmp_path / "external"
            selected = await enroll(host, folder)

            def plan(
                local_owner: LocalOwner, action: str, _body: dict[str, JsonValue]
            ) -> dict[str, JsonValue]:
                assert action == "plan"
                assert local_owner.library.root() == folder / "Saved models"
                return {
                    "kind": "receive",
                    "plan_id": "a" * 64,
                    "free_bytes": 12_345_678,
                }

            monkeypatch.setattr(LocalOwner, "control", plan)
            review = await send(
                client, "plan", kind="receive", catalog_id="b" * 64, card_id="c" * 64
            )
            assert review.is_success
            assert review.json()["location_id"] == selected
            assert review.json()["free_bytes"] == 12_345_678
            assert str(folder) not in review.text
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_library_handoff_requires_direct_trusted_access() -> None:
    """No public, proxy or cross-origin caller may inspect or start."""

    api = object.__new__(API)
    app = FastAPI()
    app.get("/store/sovereign")(api.sovereign_models)
    app.post("/store/sovereign/place")(api.sovereign_place)
    app.post("/store/sovereign/review")(api.sovereign_review)
    app.post("/store/sovereign/status")(api.sovereign_status)
    cases: tuple[tuple[str, dict[str, str]], ...] = (
        ("203.0.113.7", {}),
        ("192.168.1.11", {"Origin": "http://192.168.1.12"}),
        ("100.88.129.94", {"Origin": "https://other.invalid"}),
        ("100.88.129.94", {"Forwarded": "for=127.0.0.1"}),
        ("192.168.1.11", {"x-real-ip": "127.0.0.1"}),
        ("127.0.0.1", {"x-forwarded-for": "127.0.0.1"}),
        ("127.0.0.1", {"Origin": "https://example.org"}),
    )
    for address, headers in cases:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=(address, 1000)),
            base_url="http://localhost",
            headers=headers,
        ) as client:
            assert (await client.get("/store/sovereign")).status_code == 403
            assert (
                await client.post(
                    "/store/sovereign/review",
                    json={"copy_id": "a" * 64, "manifest_id": "b" * 64},
                )
            ).status_code == 403
            assert (
                await client.post(
                    "/store/sovereign/status", json={"review_id": "a" * 64}
                )
            ).status_code == 403
            response = await client.post(
                "/store/sovereign/place", json={"review_id": "a" * 64}
            )
            assert response.status_code == 403


@pytest.mark.asyncio
async def test_delayed_placement_retry_observes_original_command(
    tmp_path: Path,
) -> None:
    """A second view cannot resubmit during startup or replay an expired operation."""
    import time

    from skulk.api.sovereign import SovereignPlacement
    from skulk.shared.types.state import State
    from skulk.shared.types.worker.instances import InstanceId

    api = object.__new__(API)
    api.state = State()
    service = SovereignPlacement(api, tmp_path, "b" * 64)
    instance = InstanceId()
    card = "registry:fixture"
    service._operations["first"] = (instance, card, time.monotonic() - 61)
    first = await service._previous("first", card)
    assert first is not None and first.state == "starting"
    assert await service._previous("second", card) == first
    assert await service._previous("unrelated", "other") is None
    for key in ("first", "second"):
        service._operations[key] = (instance, card, time.monotonic() - 301)
    timed_out = await service._previous("first", card)
    assert timed_out is not None and timed_out.state == "failed"
    assert await service._previous("new-review", card) is None


@pytest.mark.asyncio
async def test_sovereign_observes_correlated_master_refusal(tmp_path: Path) -> None:
    """The exact failure survives teardown without exposing the cluster's error."""
    import time
    from datetime import UTC, datetime

    from skulk.api.sovereign import SovereignPlacement
    from skulk.shared.models.model_cards import ModelId
    from skulk.shared.types.state import State
    from skulk.shared.types.worker.instances import InstanceFailure, InstanceId

    api = object.__new__(API)
    service = SovereignPlacement(api, tmp_path, "b" * 64)
    failed = InstanceId()
    api.state = State(
        instance_failures=(
            InstanceFailure(
                instance_id=failed,
                model_id=ModelId("test/model"),
                error_code="placement_failed",
                error_message="Internal reason",
                recorded_at=datetime.now(UTC),
            ),
        )
    )
    service._operations["other"] = (InstanceId(), "card", time.monotonic())
    service._operations["matching"] = (failed, "card", time.monotonic())
    assert (await service._observe("other")).state == "starting"
    reply = await service._observe("matching")
    assert reply.state == "failed"
    assert reply.reason == "placement_failed"
    assert "Internal reason" not in reply.model_dump_json()

    from skulk.shared.load_failure import LoadFailure

    for message, expected in [
        (LoadFailure.PROJECTOR.message, "unsupported_projector"),
        (LoadFailure.PROJECTOR.message + " /private/model", "runner_crashed"),
    ]:
        api.state = State(
            instance_failures=(
                InstanceFailure(
                    instance_id=failed,
                    model_id=ModelId("test/model"),
                    error_code="runner_crashed",
                    error_message=message,
                    recorded_at=datetime.now(UTC),
                ),
            )
        )
        reply = await service._observe("matching")
        assert reply.state == "failed" and reply.reason == expected
        assert message not in reply.model_dump_json()
    assert "reason" not in (await service._observe("other")).model_dump()


@pytest.mark.asyncio
async def test_sovereign_inventory_checks_store_off_loop(tmp_path: Path) -> None:
    """A slow store lookup cannot block the API while filtering installed copies."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from skulk.api.sovereign import SovereignPlacement
    from skulk.store.sovereign_session import Connection

    host = empty_host(tmp_path)
    api = object.__new__(API)
    service = SovereignPlacement(api, tmp_path, "b" * 64)
    identity = Connection(installation="a" * 64, cluster_id="b" * 64, label="Test")
    item = SimpleNamespace(
        placement_id="card",
        owner_copy=None,
        card=SimpleNamespace(model_id="test/model"),
    )
    main = threading.get_ident()

    def installed(alias: str) -> Path:
        assert alias == "test/model"
        assert threading.get_ident() != main
        return tmp_path

    try:
        with (
            patch.object(
                api, "managed_library_home", AsyncMock(return_value=host.root)
            ),
            patch.object(api, "local_model_store", return_value=host.store),
            patch.object(api, "sovereign_connection", return_value=identity),
            patch("skulk.api.sovereign.browse_library", return_value=([item], 0)),
            patch.object(host.store, "get_store_path", side_effect=installed) as lookup,
        ):
            assert not (await service.inventory()).models
            lookup.assert_called_once_with("test/model")
    finally:
        await host.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", [True, False])
async def test_sovereign_submission_rechecks_after_election(revoke: bool) -> None:
    """An election during a grant read must not carry stale consent across it."""
    import asyncio

    import anyio
    from fastapi import HTTPException

    from skulk.shared.types.commands import ForwarderCommand, TestCommand
    from skulk.shared.types.common import SystemId
    from skulk.utils.channels import channel

    api = object.__new__(API)
    api.paused = False
    api.paused_ev = anyio.Event()
    api._system_id = SystemId()
    api.command_sender, receiver = channel[ForwarderCommand]()
    loop = asyncio.get_running_loop()
    checks: list[bool] = []

    async def pause() -> None:
        api.paused = True

    def authorized() -> bool:
        if not checks:
            asyncio.run_coroutine_threadsafe(pause(), loop).result(timeout=3)
            checks.append(True)
        else:
            checks.append(not revoke)
        return checks[-1]

    command = TestCommand()
    with api.command_sender, receiver, anyio.fail_after(5):
        task = asyncio.create_task(api._send(command, authorized=authorized))
        while not api.paused_ev.statistics().tasks_waiting:
            assert not task.done()
            await asyncio.sleep(0)
        assert not receiver.statistics().current_buffer_used
        api._system_id = SystemId()
        api.unpause(1)
        if revoke:
            with pytest.raises(HTTPException) as refused:
                await task
            assert refused.value.status_code == 403
        else:
            await task
            sent = receiver.receive_nowait()
            assert sent.origin == api._system_id
            assert sent.command == command
        assert not receiver.statistics().current_buffer_used
        assert checks == [True, not revoke]


def _operator_app(api: API) -> FastAPI:
    app = FastAPI()
    app.get("/store/sovereign")(api.sovereign_models)
    app.post("/store/sovereign/review")(api.sovereign_review)
    app.post("/store/sovereign/place")(api.sovereign_place)
    app.post("/store/sovereign/status")(api.sovereign_status)
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("external", [False, True])
async def test_managed_approval_starts_without_copying_and_observes_exact_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external: bool
) -> None:
    """Exercise a private managed journal through review, admission and runner feedback."""
    from unittest.mock import AsyncMock, patch

    from fastapi import HTTPException
    from foxlight_model_preservation.local_host.library import Library
    from foxlight_model_preservation.local_host.owner import Copy, Journal
    from foxlight_model_preservation.signing import encode_record

    from skulk.api.sovereign import (
        LibrarySelection,
        LibraryStart,
        LibraryStatus,
        SovereignPlacement,
    )
    from skulk.master.tests.test_qualification_card_ownership import _instance
    from skulk.shared.types.common import NodeId
    from skulk.shared.types.profiling import NodeResources
    from skulk.shared.types.state import State
    from skulk.shared.types.telemetry import TelemetryView
    from skulk.shared.types.worker.runners import RunnerReady
    from skulk.store.sovereign_library import browse_library
    from skulk.store.sovereign_session import Connection
    from skulk.store.tests.test_preservation import _capture
    from skulk.utils.runtime_files import private_directory, write_private

    host = empty_host(tmp_path)
    try:
        capture = _capture(
            tmp_path, monkeypatch, owner_bundle=True, gguf_vision=external
        )
        home = host.root / "sovereign-find"
        private_directory(home)
        storage = Library(home)
        if external:
            enrollment = storage.review(str(tmp_path / "external"))
            storage.setup(str(enrollment["review_id"]))
        data = storage.root()
        private_directory(data / "copies")
        receipt = Copy(
            copy_id="1" * 64,
            manifest_id=capture.manifest_id,
            name="Test",
            size_bytes=17,
            member_count=1,
            trust=capture.trust,
        )
        capture.store.rename(data / "copies" / receipt.copy_id)
        write_private(home / "journal.json", encode_record(Journal(copies=(receipt,))))
        write_private(home / "capture-trust.json", encode_record(capture.trust))
        (model,), errors = browse_library(home, lambda _: True)
        assert errors == 0
        if external:
            # A catalog listing owns the public alias, never the bytes of this copy.
            from skulk.shared.models.model_cards import ModelCard
            from skulk.shared.types.common import ModelId

            original = model.card

            def published(name: ModelId) -> ModelCard | None:
                return original if name == original.model_id else None

            monkeypatch.setattr(
                "skulk.store.sovereign_library.get_current_registry_card",
                published,
            )
            (model,), errors = browse_library(home, lambda _: True)
            assert not errors
            assert model.card.model_id.startswith("sovereign/")
            assert model.card.artifact_repository == original.artifact_repository
            assert model.card.artifact_bundle == original.artifact_bundle
            assert model.card.is_custom and not model.card.registry_card_id
        instance = _instance(model.card)
        api = object.__new__(API)
        api.state = State()
        api._telemetry_view = TelemetryView()
        worker = NodeId("worker")
        api._telemetry_view.node_resources[worker] = NodeResources(
            backends=frozenset({"mlx-metal"})
        )
        # The GPU compatibility probe is for a text artifact. A GGUF
        # projector requires its own vision runner, even on a GPU worker.
        gpu_card = model.card.model_copy(
            update={
                "vision": None,
                "placement": model.card.placement.model_copy(
                    update={
                        "compatible_backends": frozenset({"vllm-cuda", "vllm-rocm"})
                    }
                ),
            }
        )
        with pytest.raises(HTTPException, match="needs_vllm_gpu"):
            api.check_sovereign_backend(gpu_card)
        # A verified engine can support an artifact beyond its raw backend tags.
        with patch(
            "skulk.api.main.model_platform_backends",
            return_value=frozenset({"mlx-metal"}),
        ) as compatible:
            api.check_sovereign_backend(gpu_card)
            compatible.assert_called_once_with(
                gpu_card, api._telemetry_view.node_resources[worker]
            )
        for lane in ("vllm-cuda", "vllm-rocm"):
            api._telemetry_view.node_resources[worker] = NodeResources(
                backends=frozenset({lane})
            )
            api.check_sovereign_backend(gpu_card)
        service = SovereignPlacement(api, tmp_path, "b" * 64)
        identity = Connection(installation="a" * 64, cluster_id="b" * 64, label="Test")
        with (
            patch.object(api, "managed_library_home", AsyncMock(return_value=home)),
            patch.object(api, "local_model_store", return_value=host.store),
            patch.object(api, "sovereign_connection", return_value=identity),
            patch.object(api, "check_sovereign_backend") as backend,
            patch.object(api, "_send", AsyncMock()) as send_command,
            patch.object(
                api, "_wait_for_exact_custom_card_convergence", AsyncMock()
            ) as converge,
            patch.object(
                api, "place_sovereign_instance", AsyncMock(return_value=instance)
            ) as place,
        ):
            (entry,) = (await service.inventory()).models
            assert entry.repository == str(model.card.artifact_repository)
            assert model.card.artifact_bundle is not None
            assert entry.file_count == len(model.card.artifact_bundle.files)
            selection = LibrarySelection(
                copy_id=receipt.copy_id, manifest_id=receipt.manifest_id
            )
            with pytest.raises(HTTPException):
                await service.review_managed(
                    selection.model_copy(update={"manifest_id": "e" * 64})
                )
            backend.side_effect = HTTPException(409, "no_compatible_worker")
            with pytest.raises(HTTPException, match="no_compatible_worker"):
                await service.review_managed(selection)
            (blocked,) = (await service.inventory()).models
            assert blocked.backend_issue == "no_compatible_worker"
            with pytest.raises(HTTPException, match="no_compatible_worker"):
                await service.start(
                    LibraryStart(review_id=entry.review_id, approve_owner_copy=True)
                )
            send_command.assert_not_awaited()
            place.assert_not_awaited()
            backend.side_effect = None
            exact = await service.review_managed(selection)
            assert exact.model_id == entry.model_id
            assert exact.requires_owner_approval and not exact.already_ready
            entry = exact
            assert entry.requires_owner_approval
            review = LibraryStart(review_id=entry.review_id)
            with pytest.raises(HTTPException) as error:
                await service.start(review)
            assert error.value.status_code == 403
            assert not host.store.list_models()
            send_command.assert_not_awaited()
            approved = LibraryStart(review_id=entry.review_id, approve_owner_copy=True)
            # A detached drive must invalidate the review without creating an
            # empty replacement Library. Reconnecting the exact copy allows retry.
            source = data / "copies" / receipt.copy_id
            source.rename(capture.store)
            missing = await service.inventory()
            assert not missing.models and missing.unavailable == 1
            with pytest.raises(HTTPException) as disconnected:
                await service.start(approved)
            assert disconnected.value.status_code == 409
            send_command.assert_not_awaited()
            assert not source.exists()
            capture.store.rename(source)
            second = (await service.inventory()).models[0]
            # A management node and a browser on a third machine
            # exercise the actual HTTP endpoints on both sides of the hop.
            from dataclasses import replace
            from functools import partial

            from skulk.api.preservation_forwarding import LibraryUnreachableError
            from skulk.api.sovereign import LibraryEntry, LibraryPage
            from skulk.store.sovereign_session import Progress

            class Held:
                """This node holds the Library."""

                holds_library = True

                async def owner(self) -> PreservationHost:
                    return host

                def browsing(self) -> None:
                    return None

                async def forward_url(self) -> None:
                    return None

            api.set_library(Held())
            api._sovereign = service
            worker = object.__new__(API)
            worker.set_library(None)
            worker._sovereign = None
            origin = "http://100.88.129.93:52415"
            relay = httpx.ASGITransport(
                app=_operator_app(api), client=("100.88.129.93", 4000)
            )
            destination = AsyncMock(return_value="http://100.88.129.94:52415")
            browser = httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=_operator_app(worker),
                    client=("100.88.129.92" if external else "127.0.0.1", 4321),
                ),
                base_url=origin,
                headers={"Origin": origin, "Cookie": "local-only=1"},
            )
            with (
                patch.object(worker, "_preservation_forward_url", destination),
                patch.object(
                    httpx, "AsyncClient", partial(httpx.AsyncClient, transport=relay)
                ),
            ):
                async with browser:
                    root = "/store/sovereign"
                    listed = LibraryPage.model_validate_json(
                        (await browser.get(root)).content
                    )
                    assert len(listed.models) == 1
                    assert listed.models[0].model_id == second.model_id
                    reviewed = LibraryEntry.model_validate_json(
                        (
                            await browser.post(
                                root + "/review", json=selection.model_dump()
                            )
                        ).content
                    )
                    assert reviewed.requires_owner_approval
                    # Even a valid local-only desktop token grants no remote start.
                    private = service._review(home, model, lambda: True)
                    denied = await browser.post(
                        root + "/place",
                        json={
                            "review_id": private.review_id,
                            "approve_owner_copy": True,
                        },
                    )
                    assert denied.status_code == 403
                    # Expiry belongs to the host, not the forwarding node.
                    stale = (await service.review_managed(selection)).review_id
                    service._reviews[stale] = replace(
                        service._reviews[stale], expires=0
                    )
                    expired = await browser.post(
                        root + "/place",
                        json={"review_id": stale, "approve_owner_copy": True},
                    )
                    assert (
                        expired.status_code == 409 and "review_expired" in expired.text
                    )
                    bad = selection.model_copy(update={"manifest_id": "e" * 64})
                    assert (
                        await browser.post(root + "/review", json=bad.model_dump())
                    ).status_code == 409
                    key = listed.models[0].review_id if external else reviewed.review_id
                    operation = {"review_id": key}
                    start = {**operation, "approve_owner_copy": True}
                    assert (
                        await browser.post(root + "/place", json=operation)
                    ).status_code == 403
                    assert (
                        await browser.post(root + "/status", json=operation)
                    ).status_code == 409
                    destination.side_effect = LibraryUnreachableError("offline")
                    lost = await browser.post(root + "/place", json=start)
                    assert (
                        lost.status_code == 503
                        and "library_host_unreachable" in lost.text
                    )
                    send_command.assert_not_awaited()
                    place.assert_not_awaited()
                    destination.side_effect = None
                    result = await browser.post(root + "/place", json=start)
                    assert (
                        Progress.model_validate_json(result.content).state == "starting"
                    )
                    assert not host.store.list_models()
                    from skulk.shared.load_failure import LoadFailure
                    from skulk.shared.types.worker.runners import RunnerFailed

                    for diagnosis, phase in [
                        (LoadFailure.STARTUP, "starting"),
                        (LoadFailure.PROJECTOR, "failed"),
                    ]:
                        api.state = State(
                            instances={instance.instance_id: instance},
                            runners={
                                runner: RunnerFailed(error_message=diagnosis.message)
                                for runner in instance.shard_assignments.runner_to_shard
                            },
                        )
                        observed = await browser.post(root + "/status", json=operation)
                        progress = Progress.model_validate_json(observed.content)
                        assert progress.state == phase
                        assert progress.reason == (
                            diagnosis if phase == "failed" else None
                        )
                    api.state = State(
                        instances={instance.instance_id: instance},
                        runners={
                            runner: RunnerReady()
                            for runner in instance.shard_assignments.runner_to_shard
                        },
                    )
                    status = await browser.post(root + "/status", json=operation)
                    assert Progress.model_validate_json(status.content).state == "ready"
            # Repeated approval from the first review observes the existing instance.
            assert (await service.start(approved)).state == "ready"
            send_command.assert_awaited_once()
            converge.assert_awaited_once()
            place.assert_awaited_once()
            # Model Store gains no copy: the running node stages from the Library.
            assert not host.store.list_models()
            api.state = State(
                instances={instance.instance_id: instance},
                runners={
                    runner: RunnerReady()
                    for runner in instance.shard_assignments.runner_to_shard
                },
            )
            assert (
                await service.status(LibraryStatus(review_id=approved.review_id))
            ).state == "ready"
            assert (await service.review_managed(selection)).already_ready
            assert (await service.start(approved)).state == "ready"
            assert (
                await service.start(
                    LibraryStart(review_id=second.review_id, approve_owner_copy=True)
                )
            ).state == "ready"
            place.assert_awaited_once()
            changed = _instance(
                model.card.model_copy(update={"source_revision": "b" * 40})
            )
            api.state = State(
                instances={instance.instance_id: changed}, runners=api.state.runners
            )
            assert (await service._observe(entry.review_id)).state == "failed"
            assert not (await service.review_managed(selection)).already_ready
    finally:
        await host.close()
