"""Managed OpenFace controls with signed synthetic backups and no public peers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from foxlight_model_preservation.mirror_native import configure
from foxlight_model_preservation.mirror_state import (
    MirrorLedger,
    grant_restart,
    policy_id,
)
from foxlight_model_preservation.models import PreservationError
from foxlight_model_preservation.openface import OpenFaceSelection
from foxlight_model_preservation.openface_sharing import (
    OpenFaceSharingPlan,
    approve,
    prepare,
)
from foxlight_model_preservation.openface_sharing_models import OpenFaceShare
from foxlight_model_preservation.operations import OperationControl
from foxlight_model_preservation.signing import digest
from foxlight_model_preservation.storage import writer_lock
from foxlight_model_preservation.torrent_binding import torrent_engine

from skulk.api.main import API
from skulk.api.preservation import create_preservation_router
from skulk.store import mirror_openface
from skulk.store.mirror_contracts import MirrorRequest
from skulk.store.mirror_openface import (
    OpenFaceObservation,
    OpenFaceReply,
    OpenFaceRequest,
    choices,
)
from skulk.store.model_store import ModelStore
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError
from skulk.store.tests.test_mirror_sharing import (
    configured,
    decide,
    grant,
    public_copy,
    resume,
)
from skulk.store.tests.test_mirror_worker import configuration
from skulk.store.tests.test_preservation_sharing import empty_host

ROUTE = "/preservation/mirror/openface"
ENVELOPE = {"schema_version": "sovereign.openface-sharing.v1", "owner_id": "1" * 64}


def listing(root: Path, name: str) -> tuple[OpenFaceSelection, bytes, bytes]:
    """Create an offline approval for one member of the actual retained closure."""
    payload = (root / "kept" / name / "payload.bin").read_bytes()
    revision = "a" * 40
    repository = "fixture/" + name
    piece = 262144
    info: dict[bytes, object] = {
        b"name": f"fixture--{name}@{revision[:12]}".encode(),
        b"files": [{b"length": len(payload), b"path": [b"payload.bin"]}],
        b"file tree": {
            b"payload.bin": {
                b"": {
                    b"length": len(payload),
                    b"pieces root": hashlib.sha256(payload).digest(),
                }
            }
        },
        b"piece length": piece,
        b"pieces": hashlib.sha1(payload, usedforsecurity=False).digest(),
        b"meta version": 2,
    }
    encode = torrent_engine().bencode
    raw = encode(info)
    selection = OpenFaceSelection(
        repository=repository,
        revision=revision,
        infohash_v1=hashlib.sha1(raw, usedforsecurity=False).hexdigest(),
        infohash_v2=digest(raw),
    )
    model = {
        "schema_version": "openface.manifest.v1",
        "repo_type": "model",
        "repo_id": repository,
        "revision": revision,
        "created_at": "2026-12-12T00:00:00Z",
        "security": {"status": "unknown", "has_pickle_files": False},
        "files": [
            {
                "path": "payload.bin",
                "size_bytes": len(payload),
                "sha256": digest(payload),
                "pieces_root": digest(payload),
            }
        ],
        "total_size_bytes": len(payload),
        "piece_length": piece,
        "infohash_v1": selection.infohash_v1,
        "infohash_v2": selection.infohash_v2,
    }
    return (
        selection,
        json.dumps({"manifest": model}).encode(),
        encode({b"info": info, b"piece layers": {}}),
    )


def offer(ledger: MirrorLedger, manifest: str, root: Path, name: str) -> str:
    """Seed a previously reviewed offer for the withdrawal-only fixtures."""
    selection, entry, metainfo = listing(root, name)
    plan = prepare(
        ledger,
        manifest,
        selection,
        entry=entry,
        metainfo=metainfo,
        source="https://catalog.example",
    )
    return approve(ledger, plan, acknowledge_public_peers=True).key


async def retained_offers(
    host: PreservationHost, tmp_path: Path, *, archive_torrent: bool
) -> tuple[MirrorLedger, str, str]:
    """Enroll signed synthetic content and exact offline approvals only."""
    pytest.importorskip("libtorrent")
    policy = await configured(host)
    copy, manifest = await public_copy(host, tmp_path, "kept")
    job = await decide(
        host,
        MirrorRequest(
            owner_id="library",
            operation_id="retain",
            kind="retain",
            policy_id=policy,
            copy_id=copy.copy_id,
            manifest_id=manifest,
            confirm_redistribution=True,
        ),
    )
    assert job.state == "succeeded", job
    ledger = MirrorLedger(host.mirrors.path)
    configure(ledger, torrent=archive_torrent, openface=True)
    first = offer(ledger, manifest, tmp_path, "model")
    second = offer(ledger, manifest, tmp_path, "tokenizer")
    return ledger, first, second


@pytest.mark.asyncio
async def test_operator_openface(tmp_path: Path) -> None:
    host = empty_host(tmp_path)
    app = FastAPI()

    async def provider() -> PreservationHost:
        return host

    app.include_router(
        create_preservation_router(provider, API.require_preservation_operator)
    )
    try:
        ledger, first, second = await retained_offers(
            host, tmp_path, archive_torrent=True
        )
        grant_restart(ledger, int(time.time()) + 3600)
        original = ledger.read()
        assert original.restart is not None
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1000)),
            base_url="http://localhost",
        ) as client:

            async def send(action: str, **fields: object) -> httpx.Response:
                return await client.post(
                    ROUTE, json={**ENVELOPE, "action": action, "input": fields}
                )

            assert (await client.get("/preservation/mirror")).json()[
                "openface_sharing"
            ] == ENVELOPE["schema_version"]
            read = await send("read")
            assert read.status_code == 200, read.text
            assert str(tmp_path) not in read.text
            view = OpenFaceReply.model_validate_json(read.text).result
            assert view["available"] and not view["can_add"]
            rows = view["choices"]
            assert isinstance(rows, list) and len(rows) == 2
            assert {
                str(row["binding_id"]) for row in rows if isinstance(row, dict)
            } == {
                first,
                second,
            }
            assert all(
                isinstance(row, dict) and row["status"] == "paused" for row in rows
            )
            page = await send("files", binding_id=first)
            assert page.status_code == 200, page.text
            assert page.json()["result"] == {
                "binding_id": first,
                "files": [
                    {
                        "path": "payload.bin",
                        "size_bytes": (tmp_path / "kept/model/payload.bin")
                        .stat()
                        .st_size,
                    }
                ],
                "next_offset": None,
            }
            assert (await send("files", binding_id=first, offset=1)).json()["result"][
                "files"
            ] == []
            assert (await send("stop-all", binding_id=first)).status_code == 422
            assert (await send("stop", binding_id="0" * 64)).status_code == 409
            assert (await send("stop")).status_code == 422
            assert (await send("approve")).status_code == 422
            assert (
                await send("read", source="https://other.example")
            ).status_code == 422
            assert ledger.read() == original
            stopped = await send("stop", binding_id=first)
            assert stopped.json() == {
                **ENVELOPE,
                "action": "stop",
                "result": {"binding_id": first, "withdrawn": True},
            }
            changed = ledger.read()
            assert not changed.openface[first].enabled
            assert changed.openface[second] == original.openface[second]
            assert (await send("files", binding_id=first)).status_code == 409
            assert (await send("stop-all")).json()["result"] == {"withdrawn": True}
            assert (await send("read")).json()["result"]["choices"] == []
            final = ledger.read()
            assert final.models == original.models
            assert final.native_policy == original.native_policy
            assert final.restart == original.restart
            assert not ledger.running()

        verified = original.openface[first].model_copy(update={"verified": True})
        state = original.model_copy(update={"openface": {first: verified}})
        now = time.monotonic_ns()
        sample = OpenFaceObservation(
            ready=(first,), paused=False, previous_ns=now - 1, observed_ns=now
        )
        assert '"sharing"' in json.dumps(choices(state, sample))
        assert '"sharing"' not in json.dumps(choices(state, None))
        assert '"sharing"' not in json.dumps(choices(original, sample))
        assert '"sharing"' not in json.dumps(
            choices(state, sample.model_copy(update={"observed_ns": 0}))
        )
    finally:
        await host.close()


def test_stop_requires_an_entire_fresh_tick_after_commit() -> None:
    key = "1" * 64
    now = time.monotonic_ns()
    sample = OpenFaceObservation(
        ready=("2" * 64,), paused=False, previous_ns=now - 1, observed_ns=now
    )
    assert sample.confirms(key, now - 2)
    assert not sample.confirms(key, now - 1)
    assert not sample.confirms(None, now - 2)
    assert not sample.confirms("2" * 64, now - 2)


@pytest.mark.asyncio
async def test_openface_operator_required_before_owner_access() -> None:
    async def provider() -> PreservationHost:
        raise AssertionError("no host access")

    app = FastAPI()
    app.include_router(
        create_preservation_router(provider, API.require_preservation_operator)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("8.8.8.8", 1000)),
        base_url="http://localhost",
    ) as client:
        response = await client.post(
            ROUTE, json={**ENVELOPE, "action": "stop-all", "input": {}}
        )
        assert response.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("all_offers", [False, True])
async def test_stop_retries_a_busy_ledger_without_widening_withdrawal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_offers: bool
) -> None:
    host = empty_host(tmp_path)
    try:
        ledger, first, second = await retained_offers(
            host, tmp_path, archive_torrent=False
        )
        before = ledger.read()
        original = mirror_openface.revoke
        attempts = 0

        def contend(target: MirrorLedger, binding: str | None) -> int:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                with ledger.root() as root, writer_lock(root):
                    return original(target, binding)
            return original(target, binding)

        monkeypatch.setattr(mirror_openface, "revoke", contend)
        stop = OpenFaceRequest.model_validate(
            {
                **ENVELOPE,
                "action": "stop-all" if all_offers else "stop",
                "input": {} if all_offers else {"binding_id": first},
            }
        )
        reply = await host.mirrors.openface(stop)
        assert attempts == 2
        assert reply.result["withdrawn"] is True
        after = ledger.read()
        assert not after.openface[first].enabled
        if all_offers:
            assert not after.openface[second].enabled
        else:
            assert after.openface[second] == before.openface[second]
        assert after.models == before.models
        assert after.native_policy == before.native_policy
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_stop_reports_incomplete_when_the_writer_stays_busy(
    tmp_path: Path,
) -> None:
    host = empty_host(tmp_path)
    try:
        ledger, _, _ = await retained_offers(host, tmp_path, archive_torrent=False)
        before = ledger.read()
        stop = OpenFaceRequest.model_validate(
            {**ENVELOPE, "action": "stop-all", "input": {}}
        )
        with (
            ledger.root() as root,
            writer_lock(root),
            pytest.raises(PreservationHostError, match="mirror_stop_incomplete"),
        ):
            await asyncio.wait_for(host.mirrors.openface(stop), timeout=10)
        assert ledger.read() == before
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_real_controller_confirms_stop_and_keeps_http_running(
    tmp_path: Path,
) -> None:
    """Use a loopback-only controller and require a new observation before success."""
    host = empty_host(tmp_path)
    try:
        policy = await configured(host)
        await grant(host, policy)
        job = await resume(host, policy)
        ledger = MirrorLedger(host.mirrors.path)
        stop = OpenFaceRequest.model_validate(
            {**ENVELOPE, "action": "stop-all", "input": {}}
        )
        assert ledger.running()
        result = await host.mirrors.openface(stop)
        assert result.result == {"withdrawn": True}
        current = host.mirrors.job(job.job_id)
        assert (
            current.activity and current.activity.running and current.activity.http_port
        )
        assert ledger.running()
        await host.mirrors.cancel(job.job_id)
        with (
            ledger.service_lock(),
            pytest.raises(PreservationHostError, match="mirror_stop_incomplete"),
        ):
            await host.mirrors.openface(stop)
    finally:
        await host.close()


def loopback(host: PreservationHost, tmp_path: Path) -> None:
    """Restrict both archive and repository torrent sessions to loopback."""
    # Keep the production worker protocol. Only this test process substitutes
    # loopback settings for libtorrent and disables discovery and dialout.
    entry = tmp_path / "loopback_worker.py"
    entry.write_text(
        """from foxlight_model_preservation import mirror_native, sovereign_torrents
from skulk.store.preservation_worker import main


class LoopbackSharer(sovereign_torrents.FileSharer):
    def __init__(self, home, **kwargs):
        kwargs["settings"] = {
            "listen_interfaces": "127.0.0.1:0", "outgoing_interfaces": "127.0.0.1",
            "enable_dht": False, "enable_lsd": False, "enable_upnp": False,
            "enable_natpmp": False, "enable_incoming_utp": False,
            "enable_outgoing_utp": False, "dht_bootstrap_nodes": "",
            "enable_outgoing_tcp": False,
        }
        super().__init__(home, **kwargs)


original_policy = mirror_native.TorrentSeedPolicy

def local_policy(**fields):
    return original_policy(**{**fields, "public_swarm": False, "listen_host": "127.0.0.1"})

mirror_native.TorrentSeedPolicy = local_policy
sovereign_torrents.FileSharer = LoopbackSharer
main()
"""
    )

    def loopback_worker(request: Path) -> tuple[str, ...]:
        return (sys.executable, str(entry), str(request.absolute()))

    host.mirrors.command = loopback_worker


@pytest.mark.asyncio
async def test_native_openface_one_then_all(tmp_path: Path) -> None:
    """Exercise real native checks and receipts without public peer discovery."""
    host = empty_host(tmp_path)
    try:
        ledger, first, second = await retained_offers(
            host, tmp_path, archive_torrent=False
        )
        loopback(host, tmp_path)
        grant_restart(ledger, int(time.time()) + 7200)
        await grant(host, policy_id(ledger.read()))
        job = await host.mirrors.start(
            MirrorRequest(
                owner_id="library",
                operation_id="loopback",
                kind="run",
                public_participation=True,
                mode="resume",
                policy_id=policy_id(ledger.read()),
            )
        )

        async def control(action: str, **fields: str) -> OpenFaceReply:
            return await host.mirrors.openface(
                OpenFaceRequest.model_validate(
                    {**ENVELOPE, "action": action, "input": fields}
                )
            )

        async def sharing() -> set[str]:
            rows = (await control("read")).result["choices"]
            assert isinstance(rows, list)
            return {
                str(row["binding_id"])
                for row in rows
                if isinstance(row, dict) and row["status"] == "sharing"
            }

        async with asyncio.timeout(45):
            while await sharing() != {first, second}:
                current = host.mirrors.job(job.job_id)
                assert current.state in {"running", "queued"}, current
                await asyncio.sleep(0.2)
        assert (await control("stop", binding_id=first)).result["withdrawn"]
        assert await sharing() == {second}
        assert (await control("stop-all")).result["withdrawn"]
        assert (await control("read")).result["choices"] == []
        assert ledger.running()
        await host.mirrors.cancel(job.job_id)
    finally:
        await host.close()


async def managed(host: PreservationHost, root: Path) -> tuple[MirrorLedger, str, str]:
    """Start ordinary archive sharing with no prior OpenFace choice."""
    pytest.importorskip("libtorrent")
    loopback(host, root)
    policy = await configured(
        host, configuration().model_copy(update={"torrent": True})
    )
    copy, manifest = await public_copy(host, root, "kept")
    job = await decide(
        host,
        MirrorRequest(
            owner_id="library",
            operation_id="keep",
            kind="retain",
            policy_id=policy,
            copy_id=copy.copy_id,
            manifest_id=manifest,
            confirm_redistribution=True,
        ),
    )
    assert job.state == "succeeded", job
    ledger = MirrorLedger(host.mirrors.path)
    policy = policy_id(ledger.read())
    await grant(host, policy)
    controller = await resume(host, policy)
    return ledger, manifest, controller.job_id


def metadata(root: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Supply catalog bytes at the network boundary, preserving parser and cache checks."""
    paths: list[str] = []
    records = [listing(root, name) for name in ("model", "tokenizer")]

    def read(_reader: object, path: str, _bound: int) -> bytes:
        paths.append(path)
        for selected, entry, torrent in records:
            if (
                path
                == "api/v1/repos?type=model&slim=1&limit=24&offset=0&q="
                + selected.repository.replace("/", "%2F")
            ):
                return json.dumps(
                    {
                        "items": [json.loads(entry)],
                        "limit": 24,
                        "offset": 0,
                        "count": 1,
                        "total": 1,
                    }
                ).encode()
            if path == "api/v1/repos/model/" + selected.repository + "?subset=":
                return entry
            if path == "api/v1/torrents/" + selected.infohash_v2 + ".torrent":
                return torrent
        raise AssertionError(path)

    monkeypatch.setattr("foxlight_model_preservation.openface_find._Reader.read", read)
    return paths


@pytest.mark.asyncio
async def test_managed_match_review_approval_and_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a fresh explicit review can add to the standing controller."""
    host = empty_host(tmp_path)
    try:
        ledger, manifest, controller = await managed(host, tmp_path)
        original = ledger.read()
        assert (
            original.restart
            and original.native_policy
            and not original.native_policy.openface
        )
        paths = metadata(tmp_path, monkeypatch)

        async def call(action: str, **fields: object) -> OpenFaceReply:
            return await host.mirrors.openface(
                OpenFaceRequest.model_validate(
                    {**ENVELOPE, "action": action, "input": fields}
                )
            )

        assert (await call("read")).result["can_add"]
        models = (await call("models", offset=0)).result
        assert models["models"] == [
            {
                "manifest": manifest,
                "repository": "fixture/" + name,
                "revision": "a" * 40,
            }
            for name in ("model", "tokenizer")
        ]
        assert models["openface_search"] is True and not paths
        discovery = {
            "manifest": manifest,
            "expected_source": models["openface_source"],
            "request_id": "test",
            "offline": False,
        }
        search = {**discovery, "query": "fixture/model", "revision": "a" * 40}
        for override in (
            {"revision": "f" * 40},
            {"query": "unheld/private"},
            {"expected_source": "https://elsewhere.example"},
            {"manifest": "0" * 64},
        ):
            with pytest.raises(PreservationHostError):
                await call("search", **{**search, **override})
        assert not paths
        selection = listing(tmp_path, "model")[0].key
        rows = (await call("search", **search)).result["results"]
        assert (
            isinstance(rows, list)
            and len(rows) == 1
            and isinstance(rows[0], dict)
            and rows[0]["selection_id"] == selection
        )
        assert (await call("lookup", **discovery, selection_id=selection)).result[
            "selection_id"
        ] == selection
        assert len(paths) == 3
        await call("search", **{**search, "offline": True})
        await call("lookup", **{**discovery, "offline": True}, selection_id=selection)
        exact = {"manifest": manifest, "selection_id": selection}
        view = (await call("review", **exact)).result
        assert view["consent_expires"] == original.restart.expires
        assert view["daily_upload_bytes"] == original.egress_daily
        assert view["monthly_upload_bytes"] == original.egress_monthly
        assert view["files"] == [
            {
                "path": "payload.bin",
                "size_bytes": (tmp_path / "kept/model/payload.bin").stat().st_size,
            }
        ]
        assert not ledger.read().openface and len(paths) == 3
        approval = {**exact, "plan_id": view["plan_id"], "public_peers": True}
        for invalid in ({"public_peers": False}, {"plan_id": "0" * 64}):
            with pytest.raises(PreservationHostError):
                await call("approve", **{**approval, **invalid})
        await call("stop-all")
        with pytest.raises(PreservationHostError, match="plan_changed"):
            await call("approve", **approval)
        assert (
            host.mirrors.job(controller).state == "running"
            and not ledger.read().openface
        )
        approval["plan_id"] = (await call("review", **exact)).result["plan_id"]
        receipt = await call("approve", **approval)
        assert receipt.result["plan_id"] == approval["plan_id"]
        binding = str(receipt.result["binding_id"])
        async with asyncio.timeout(30):
            while '"sharing"' not in json.dumps((await call("read")).result["choices"]):
                await asyncio.sleep(0.2)
        assert (await call("review", **exact)).result["already_shared"]
        with pytest.raises(PreservationHostError, match="plan_changed"):
            await call("approve", **approval)
        after = ledger.read()
        assert after.restart and after.restart.expires == original.restart.expires
        assert after.native_policy == original.native_policy.model_copy(
            update={"openface": True}
        )
        assert after.openface[binding].verified
        await host.close()
        host = PreservationHost(ModelStore(tmp_path / "models"), tmp_path / "private")
        loopback(host, tmp_path)
        resumed = await host.mirrors.resume_at_startup()
        assert resumed is not None
        async with asyncio.timeout(30):
            while '"sharing"' not in json.dumps((await call("read")).result["choices"]):
                await asyncio.sleep(0.2)
        assert (await call("stop", binding_id=binding)).result["withdrawn"]
        assert not ledger.read().openface[binding].enabled and ledger.running()
        assert len(paths) == 3
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_openface_cancel_is_targeted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Cancel for another owner or request must not terminate metadata work."""
    host = empty_host(tmp_path)
    controls: list[OperationControl] = []
    entered = threading.Event()
    release = threading.Event()

    def stalled(_query: str, *, control: OperationControl, **_kwargs: object) -> None:
        controls.append(control)
        entered.set()
        assert release.wait(15)
        control.checkpoint()
        raise AssertionError("expected a cancelled search")

    try:
        _, manifest, _ = await managed(host, tmp_path)
        monkeypatch.setattr("foxlight_model_preservation.openface_find.search", stalled)

        async def cancel(owner: str, request: str) -> None:
            await host.mirrors.openface(
                OpenFaceRequest.model_validate(
                    {
                        **ENVELOPE,
                        "owner_id": owner,
                        "action": "cancel",
                        "input": {"request_id": request},
                    }
                )
            )

        search = OpenFaceRequest.model_validate(
            {
                **ENVELOPE,
                "action": "search",
                "input": {
                    "request_id": "mine",
                    "query": "fixture/model",
                    "revision": "a" * 40,
                    "manifest": manifest,
                    "expected_source": "https://openface.co",
                    "offline": False,
                },
            }
        )
        task = asyncio.create_task(host.mirrors.openface(search))
        assert await asyncio.to_thread(entered.wait, 10)
        await cancel("2" * 64, "mine")
        await cancel(ENVELOPE["owner_id"], "other")
        controls[0].checkpoint()
        assert not task.done()
        await cancel(ENVELOPE["owner_id"], "mine")
        release.set()
        with pytest.raises(PreservationHostError, match="openface_cancelled"):
            await task
    finally:
        release.set()
        await host.close()


@pytest.mark.parametrize("operator_stop", [False, True])
@pytest.mark.asyncio
async def test_openface_interrupted_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_stop: bool
) -> None:
    """A failed write restores the prior mirror. A concurrent global Stop wins."""
    host = empty_host(tmp_path)
    entered = threading.Event()
    release = threading.Event()

    def delayed(
        ledger: MirrorLedger,
        plan: OpenFaceSharingPlan,
        *,
        acknowledge_public_peers: bool,
    ) -> OpenFaceShare:
        entered.set()
        assert release.wait(15)
        if operator_stop:
            return approve(
                ledger, plan, acknowledge_public_peers=acknowledge_public_peers
            )
        raise PreservationError("openface_sharing_disk_full")

    try:
        ledger, manifest, controller = await managed(host, tmp_path)
        original = ledger.read()
        metadata(tmp_path, monkeypatch)

        async def call(action: str, **fields: object) -> OpenFaceReply:
            return await host.mirrors.openface(
                OpenFaceRequest.model_validate(
                    {**ENVELOPE, "action": action, "input": fields}
                )
            )

        discovery = {
            "expected_source": "https://openface.co",
            "request_id": "catalog",
            "offline": False,
        }
        exact = {
            "manifest": manifest,
            "selection_id": listing(tmp_path, "model")[0].key,
        }
        await call(
            "search",
            manifest=manifest,
            query="fixture/model",
            revision="a" * 40,
            **discovery,
        )
        await call("lookup", **exact, **discovery)
        plan_id = (await call("review", **exact)).result["plan_id"]
        monkeypatch.setattr("skulk.store.mirror_openface_catalog.approve", delayed)
        task = asyncio.create_task(
            call("approve", **exact, plan_id=plan_id, public_peers=True)
        )
        assert await asyncio.to_thread(entered.wait, 10)
        if operator_stop:
            await host.mirrors.cancel(controller)
        release.set()
        with pytest.raises(
            PreservationHostError,
            match="plan_changed" if operator_stop else "disk_full",
        ):
            await task
        restored = ledger.read()
        assert not restored.openface
        assert restored.native_policy == original.native_policy
        assert restored.restart == original.restart
        assert ledger.running() == (not operator_stop)
        assert restored.paused == operator_stop
        if operator_stop:
            assert await host.mirrors.resume_at_startup() is None
    finally:
        release.set()
        await host.close()


@pytest.mark.asyncio
async def test_general_grant_cannot_extend_openface(tmp_path: Path) -> None:
    """A longer standing archive grant cannot renew a past OpenFace choice."""
    host = empty_host(tmp_path)
    try:
        ledger, first, second = await retained_offers(
            host, tmp_path, archive_torrent=True
        )
        grant_restart(ledger, int(time.time()) + 60)
        rejected = await decide(
            host,
            MirrorRequest(
                owner_id="library",
                operation_id="bad-expiry",
                kind="grant_resume",
                policy_id=policy_id(ledger.read()),
                confirm_resume=True,
                resume_expires=1,
            ),
        )
        assert rejected.state == "failed" and ledger.read().openface[first].enabled
        expires = await grant(host, policy_id(ledger.read()))
        state = ledger.read()
        assert state.restart and state.restart.expires == expires
        assert not state.openface[first].enabled and not state.openface[second].enabled
        assert state.native_policy and state.native_policy.torrent
    finally:
        await host.close()
