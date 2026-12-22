"""Keep a copy uses the enrolled private Library, even on existing hosts."""

import os
from pathlib import Path

import pytest
from foxlight_model_preservation import safefs
from foxlight_model_preservation.local_host.library import Library
from foxlight_model_preservation.local_host.owner import LocalOwner
from pydantic import JsonValue

from skulk.store.model_store import ModelStore
from skulk.store.preservation_contracts import FolderConfirmation, FolderReviewRequest
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError
from skulk.store.sovereign_find import FindRequest
from skulk.store.tests.test_preservation_sharing import empty_host


async def enroll(host: PreservationHost, folder: Path) -> str:
    """Confirm the same folder a user selects under Storage."""
    review = await host.review_folder(
        FolderReviewRequest(path=str(folder), label="External Library")
    )
    location = await host.setup_folder(
        FolderConfirmation(review_id=review.review_id, confirmed=True)
    )
    return location.location_id


def request(action: str, **values: JsonValue) -> FindRequest:
    """Build the exact managed control using its public schema."""
    return FindRequest.model_validate(
        dict(
            schema_version="sovereign.find.v1",
            owner_id="a" * 64,
            action=action,
            input=values,
        )
    )


async def test_keep_on_configured_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline stand-in for the catalog. The writer, folder and journal are real."""
    host = empty_host(tmp_path)
    folder = tmp_path / "external"
    try:
        selected = await enroll(host, folder)
    finally:
        await host.close()
    host = PreservationHost(ModelStore(tmp_path / "models"), tmp_path / "private")
    home = host.root / "sovereign-find"
    home.mkdir(mode=0o700)
    old = home / "copies" / "existing"
    old.mkdir(mode=0o700, parents=True)
    (old / "original").write_bytes(b"previous")
    store = host.store.store_path
    installed = store / "installed-model.gguf"
    installed.write_bytes(b"existing model")
    original_entries = set(store.iterdir())
    roots: list[Path] = []
    original = LocalOwner.control
    busy = False
    read = LocalOwner.read

    def observe(owner: LocalOwner, offset: int = 0) -> dict[str, JsonValue]:
        if busy:
            return {"active_count": 1}
        return read(owner, offset)

    def control(
        owner: LocalOwner, action: str, body: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        if action in {"plan", "start"}:
            roots.append(owner.library.root())
            if action == "start":
                (owner.library.root() / "saved-model.gguf").write_bytes(b"new copy")
                return {"state": "queued"}
            return {
                "plan_id": f"{len(roots):064x}",
                "kind": "receive",
                "free_bytes": owner.library.free_bytes(),
            }
        return original(owner, action, body)

    # The private archive is verified by the host. A mounted filesystem may
    # not support Sovereign's extra owner-only permissions on its child.
    path_private = safefs.path_private

    def non_private(path: Path) -> bool:
        return path != folder / "Saved models" and path_private(path)

    monkeypatch.setattr(safefs, "path_private", non_private)
    monkeypatch.setattr(LocalOwner, "control", control)
    monkeypatch.setattr(LocalOwner, "read", observe)
    plan = request("plan", kind="receive", catalog_id="c" * 64, card_id="d" * 64)
    try:
        reviewed = await host.find.request(plan)
        assert reviewed["location_id"] == selected
        assert str(folder) not in str(reviewed)
        assert roots == [folder / "Saved models"]
        assert reviewed["free_bytes"]
        start = request(
            "start", plan_id=reviewed["plan_id"], operation_id="e" * 32, confirmed=True
        )
        await host.find.request(start)
        assert roots == [folder / "Saved models"] * 2
        assert not (home / "saved-model.gguf").exists()
        current = Library(home).settings().current
        assert current is not None and not current.private
        assert Library(home).find("copies/existing") == old
        assert (old / "original").read_bytes() == b"previous"
        assert (
            folder / "Saved models" / "saved-model.gguf"
        ).read_bytes() == b"new copy"
        assert host.store.store_path == store == tmp_path / "models"
        assert set(store.iterdir()) == original_entries
        assert installed.read_bytes() == b"existing model"
        await host.default_location("device")
        with pytest.raises(PreservationHostError, match="storage_review_changed"):
            await host.find.request(start)
        busy = True
        with pytest.raises(PreservationHostError, match="store_busy_try_again"):
            await host.find.request(plan)
        busy = False
        local = await host.find.request(plan)
        assert local["location_id"] == "device"
        assert roots[-1] == host.root / "sovereign-find"
        await host.default_location(selected)
        await host.find.request(request("plan", resume_job_id="b" * 64))
        assert roots[-1] == folder / "Saved models"
        assert len(roots) == 4
        os.rename(folder, tmp_path / "offline")
        with pytest.raises(PreservationHostError, match="archive_unavailable"):
            await host.find.request(start)
        with pytest.raises(PreservationHostError, match="archive_unavailable"):
            await host.find.request(plan)
        assert not folder.exists()
        folder.mkdir(mode=0o700)
        with pytest.raises(PreservationHostError, match="archive_identity_changed"):
            await host.find.request(start)
        assert not list(folder.iterdir())
        assert len(roots) == 4
    finally:
        await host.close()
