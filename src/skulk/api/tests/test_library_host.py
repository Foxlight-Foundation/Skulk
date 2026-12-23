"""Choose the Library's computer from any node, over real HTTP between nodes."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI, Request
from pydantic import JsonValue

from skulk.api.library_host import (
    LibraryCluster,
    LibraryHostView,
    create_library_host_router,
)
from skulk.api.main import API
from skulk.api.preservation import create_preservation_router
from skulk.api.preservation_forwarding import (
    LibraryUnreachableError,
    PreservationForwarding,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.library_host import LibraryRecord, NodeLibrary
from skulk.shared.types.profiling import NodeIdentity
from skulk.shared.types.telemetry import TelemetryView
from skulk.store.library_browse import LibraryBrowse
from skulk.store.library_choice import LibraryChoice
from skulk.store.library_drives import LibraryDrive, LocatedDrive
from skulk.store.library_host import LibraryHost
from skulk.store.peer_exports import ArtifactExportManager
from skulk.store.preservation_contracts import PreservationPage
from skulk.store.preservation_journal import PreservationHostError
from skulk.store.tests.test_library_remote_store import serve

OWNER = "a" * 64


class OneDrive:
    """A computer with one external drive."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    async def read(self) -> tuple[LocatedDrive, ...]:
        drive = LibraryDrive(
            drive_id="1" * 32,
            name="Travel SSD",
            kind="external",
            free_bytes=10**9,
            total_bytes=2 * 10**9,
            can_hold=True,
        )
        return (LocatedDrive(drive, self.folder / "Sovereign Library"),)


class Node:
    """One computer with its own data, drives and API."""

    def __init__(self, fleet: Fleet, root: Path, name: str, can_hold: bool) -> None:
        self.fleet, self.name = fleet, name
        self.node_id, self.install_id = NodeId(name), uuid4()
        self.url = ""
        self.view = TelemetryView()
        self.exports = ArtifactExportManager()
        drive = root / "drive"
        drive.mkdir(parents=True)
        self.host = LibraryHost(
            root / "data" / "preservation",
            LibraryChoice(root / "data" / "library-host.json", str(self.install_id)),
            lambda: None,
            drives=OneDrive(drive),  # pyright: ignore[reportArgumentType]
            can_hold=can_hold,
        )
        self.cluster = LibraryCluster(
            self.host,
            self.node_id,
            self.view,
            members=lambda: [node.node_id for node in fleet.online()],
            peer_url=fleet.url,
            publish=self.publish,
            exports=self.exports,
        )

    async def publish(self, reading: NodeLibrary) -> None:
        for node in self.fleet.online():
            node.view.node_libraries[self.node_id] = reading

    def app(self) -> FastAPI:
        def admit(_request: Request) -> None:
            return None

        app = FastAPI()
        app.include_router(
            create_library_host_router(lambda: self.cluster, admit, admit)
        )
        app.include_router(
            create_preservation_router(self.cluster.owner, admit, self.cluster.browsing)
        )
        api = object.__new__(API)
        api._artifact_exports = self.exports  # pyright: ignore[reportPrivateUsage]
        api._require_artifact_export_target = lambda _request, _node: None  # type: ignore[method-assign]
        app.get("/store/internal/exports/{capability_token}/{relative_path:path}")(
            api.read_artifact_export
        )
        app.add_middleware(
            PreservationForwarding, target=self.cluster.forward_url, authorize=admit
        )
        return app


class Fleet:
    """Three computers that hear each other's readings."""

    def __init__(self, root: Path) -> None:
        self.off: set[str] = set()
        self.nodes = [
            Node(self, root / name, name, can_hold=name != "windows")
            for name in ("mac", "linux", "windows")
        ]
        for node in self.nodes:
            for peer in self.nodes:
                node.view.node_identities[peer.node_id] = NodeIdentity(
                    friendly_name=peer.name, node_install_id=UUID(str(peer.install_id))
                )

    def online(self) -> list[Node]:
        return [node for node in self.nodes if node.name not in self.off]

    async def url(self, node_id: NodeId) -> str | None:
        return next((n.url for n in self.online() if n.node_id == node_id), None)

    async def announce(self) -> None:
        for _ in range(2):
            for node in self.online():
                await node.publish(node.host.advert())
            for node in self.online():
                _ = await node.host.follow(node.cluster._adverts())  # pyright: ignore[reportPrivateUsage]


@asynccontextmanager
async def fleet(root: Path) -> AsyncIterator[tuple[Fleet, httpx.AsyncClient]]:
    cluster = Fleet(root)
    async with AsyncExitStack() as stack:
        for node in cluster.nodes:
            node.url = await stack.enter_async_context(serve(node.app()))
        client = await stack.enter_async_context(httpx.AsyncClient(timeout=60))
        await cluster.announce()
        try:
            yield cluster, client
        finally:
            for node in cluster.nodes:
                await node.host.stop()


async def library(client: httpx.AsyncClient, node: Node) -> PreservationPage:
    reply = await client.get(node.url + "/preservation/library")
    assert reply.status_code == 200, reply.text
    return PreservationPage.model_validate_json(reply.content)


async def where(client: httpx.AsyncClient, node: Node) -> LibraryHostView:
    reply = await client.get(node.url + "/store/sovereign/host")
    return LibraryHostView.model_validate_json(reply.content)


async def find(
    client: httpx.AsyncClient, node: Node, action: str, **body: object
) -> httpx.Response:
    return await client.post(
        node.url + "/preservation/find",
        json={
            "schema_version": "sovereign.find.v1",
            "owner_id": OWNER,
            "action": action,
            "input": body,
        },
    )


async def create(
    client: httpx.AsyncClient, asked: Node, target: Node, **extra: object
) -> httpx.Response:
    root = asked.url + "/store/sovereign/host"
    install_id = str(target.install_id)
    drives = await client.get(root + "/drives", params={"install_id": install_id})
    assert drives.status_code == 200, drives.text
    assert "path" not in drives.text
    review = await client.post(
        root + "/review",
        json={
            "install_id": install_id,
            "drive_id": drives.json()["drives"][0]["drive_id"],
        },
    )
    assert review.status_code == 200, review.text
    assert review.json()["computer"] == target.name
    revision = (await where(client, asked)).revision
    return await client.post(
        root + "/create",
        json={
            "install_id": install_id,
            "review_id": review.json()["review_id"],
            "expected_revision": revision,
            **extra,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["linux", "windows"])
async def test_choices_made_in_find_carry_to_the_computer_picked_later(
    tmp_path: Path, asked: str
) -> None:
    async with fleet(tmp_path) as (cluster, client):
        mac, linux, windows = cluster.nodes
        used = linux if asked == "linux" else windows
        page = await library(client, used)
        assert page.library_state == "unconfigured" and not page.locations
        first = await find(client, used, "find-page")
        assert first.status_code == 200, first.text
        assert first.json()["source_choice_pending"] is True
        assert (await find(client, used, "browse-sources", choice="all")).is_success
        selection = {"kind": "receive", "catalog_id": "b" * 64, "card_id": "c" * 64}
        refused = await find(client, used, "plan", **selection)
        assert refused.status_code == 409
        assert refused.json()["detail"] == "library_not_configured"
        # Browsing alone never creates a Library, and only here.
        assert not any(node.host.root.exists() for node in cluster.nodes)
        assert not mac.host.root.with_name("library-browse").exists()

        # A signed catalog keeps its current root as a link into its history.
        home = used.host.root.with_name("library-browse") / "sovereign-find"
        history = home / "registry" / "metadata" / "root_history"
        history.mkdir(parents=True, exist_ok=True)
        (history / "1.root.json").write_text('{"signed":{"version":1}}')
        (history.parent / "root.json").symlink_to("root_history/1.root.json")
        (home / "secret.pem").write_text("never sent")

        made = await create(client, used, mac)
        assert made.status_code == 200, made.text
        assert made.json()["state"] == "ready"
        assert made.json()["host"]["name"] == "mac"
        await cluster.announce()
        for node in cluster.nodes:
            page = await library(client, node)
            assert page.library_state == "ready", (node.name, page)
            assert [item.label for item in page.locations] == ["Travel SSD"]
            assert page.model_store == "not_configured"
            found = cast(
                "dict[str, JsonValue]", (await find(client, node, "find-page")).json()
            )
            assert found["source_choice_pending"] is False
            assert found["openface_swarm"] is True
            assert not node.host.root.with_name("library-browse").exists()
        received = mac.host.root / "sovereign-find"
        current = received / "registry" / "metadata" / "root.json"
        assert current.is_symlink() and current.read_text() == (
            '{"signed":{"version":1}}'
        )
        assert not (received / "secret.pem").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["mac", "linux"])
async def test_a_failed_copy_of_find_choices_never_stops_the_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    async with fleet(tmp_path) as (cluster, client):
        mac, linux, _ = cluster.nodes
        assert (await find(client, linux, "find-page")).is_success

        def full(self: LibraryBrowse, target: Path) -> dict[str, Path]:
            raise OSError("no space left on this computer")

        monkeypatch.setattr(LibraryBrowse, "_copy", full)
        made = await create(client, linux, mac if target == "mac" else linux)
        assert made.status_code == 200, made.text
        assert made.json()["state"] == "ready"


@pytest.mark.asyncio
async def test_a_computer_leaving_during_create_is_named_as_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with fleet(tmp_path) as (cluster, client):
        mac, linux, _ = cluster.nodes
        find_target = linux.cluster._target  # pyright: ignore[reportPrivateUsage]

        async def leaves(install_id: str, forwarded: bool) -> str | None:
            address = await find_target(install_id, forwarded)
            if sys._getframe(1).f_code.co_name == "create":  # pyright: ignore[reportPrivateUsage]
                monkeypatch.setattr(linux.cluster, "_peers", dict)
            return address

        monkeypatch.setattr(linux.cluster, "_target", leaves)
        refused = await create(client, linux, mac)
        assert refused.json()["detail"] == "library_host_unreachable"
        assert not mac.host.root.exists()


@pytest.mark.asyncio
async def test_a_second_choice_is_deliberate_and_an_offline_library_is_named(
    tmp_path: Path,
) -> None:
    async with fleet(tmp_path) as (cluster, client):
        mac, linux, windows = cluster.nodes
        assert (await create(client, windows, mac)).status_code == 200
        await cluster.announce()
        # Adding a drive on the Library's own computer works from anywhere.
        assert (await create(client, windows, mac)).status_code == 200
        refused = await create(client, windows, linux)
        assert refused.status_code == 409
        assert refused.json()["detail"] == "library_already_configured"
        stale = await client.post(
            windows.url + "/store/sovereign/host/create",
            json={
                "install_id": str(linux.install_id),
                "review_id": "d" * 64,
                "expected_revision": 0,
                "replace": True,
            },
        )
        assert stale.status_code == 409
        assert stale.json()["detail"] == "library_host_changed"

        cluster.off.add("mac")
        view = await where(client, windows)
        assert view.state == "unreachable"
        assert view.host is not None and not view.host.online
        with pytest.raises(LibraryUnreachableError):
            _ = await windows.cluster.forward_url()
        page = await client.get(windows.url + "/preservation/library")
        assert page.status_code == 503
        assert page.json()["detail"] == "library_host_unreachable"
        search = await find(client, windows, "find-page")
        assert search.status_code == 503

        moved = await create(client, windows, linux, replace=True)
        assert moved.status_code == 200, moved.text
        cluster.off.clear()
        await cluster.announce()
        for node in cluster.nodes:
            view = await where(client, node)
            assert view.state == "ready"
            assert view.host is not None and view.host.name == "linux"
            assert [item.name for item in view.other_libraries] == ["mac"]
        with pytest.raises(PreservationHostError, match="library_host_unreachable"):
            _ = await mac.cluster.owner()


@pytest.mark.asyncio
@pytest.mark.parametrize("contested", [False, True])
async def test_sharing_resumes_at_start_only_when_it_can_be_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contested: bool
) -> None:
    async with fleet(tmp_path) as (cluster, client):
        mac, linux, _ = cluster.nodes
        assert (await create(client, mac, mac)).status_code == 200
        if contested:
            other = LibraryRecord(
                library_id="e" * 32,
                install_id=str(linux.install_id),
                name="linux",
                revision=1,
            )
            mac.view.node_libraries[linux.node_id] = NodeLibrary(
                owned=other, known=other, can_hold=True
            )
        resumed = asyncio.Event()
        published = asyncio.Event()

        async def resume() -> None:
            resumed.set()

        async def publish(_reading: NodeLibrary) -> None:
            published.set()

        monkeypatch.setattr(mac.host, "resume", resume)
        monkeypatch.setattr(mac.cluster, "_publish", publish)
        running = asyncio.create_task(mac.cluster.run())
        try:
            await asyncio.wait_for(published.wait(), 10)
            await asyncio.sleep(0.05)
            assert resumed.is_set() is not contested
        finally:
            _ = running.cancel()
            _ = await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_windows_can_use_but_not_hold_the_library(tmp_path: Path) -> None:
    async with fleet(tmp_path) as (cluster, client):
        mac, _, windows = cluster.nodes
        view = await where(client, mac)
        row = next(item for item in view.computers if item.name == "windows")
        assert not row.can_hold and row.reason == "unsupported_system"
        refused = await client.post(
            mac.url + "/store/sovereign/host/review",
            json={"install_id": str(windows.install_id), "drive_id": "1" * 32},
        )
        assert refused.status_code == 409
        assert refused.json()["detail"] == "library_host_unsupported"
        path = await client.post(
            mac.url + "/store/sovereign/host/review",
            json={"install_id": str(windows.install_id), "path": "/tmp"},
        )
        assert path.status_code == 409
        assert path.json()["detail"] == "invalid_storage_selection"


@pytest.mark.asyncio
async def test_a_browser_cannot_supply_a_search_handoff(tmp_path: Path) -> None:
    async with fleet(tmp_path) as (cluster, client):
        mac, linux, _ = cluster.nodes
        made = await create(
            client,
            mac,
            mac,
            browse={
                "source_node_id": str(linux.node_id),
                "capability_token": "x",
                "files": [{"path": "registry/a.json", "size_bytes": 1}],
            },
        )
        assert made.status_code == 200, made.text
        assert not (mac.host.root / "sovereign-find" / "registry" / "a.json").exists()
