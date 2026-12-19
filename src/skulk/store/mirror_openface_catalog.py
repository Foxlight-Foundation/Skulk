"""Host-owned metadata and exact managed OpenFace reviews. No model download."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import cast

from foxlight_model_preservation import openface_find
from foxlight_model_preservation.hub import repository_id
from foxlight_model_preservation.mirror_holdings import held_manifest
from foxlight_model_preservation.mirror_models import MirrorState
from foxlight_model_preservation.mirror_state import (
    MirrorLedger,
    grant_restart,
    policy_id,
    restart_allowed,
    withdrawal_withholds,
)
from foxlight_model_preservation.models import PreservationError
from foxlight_model_preservation.openface_cache import OpenFaceCache
from foxlight_model_preservation.openface_sharing import (
    OpenFaceSharingPlan,
    approve,
    member_origin,
    prepare,
)
from foxlight_model_preservation.operations import OperationControl
from foxlight_model_preservation.pirateface_find import parse_torrent
from foxlight_model_preservation.signing import canonical_bytes, digest
from pydantic import JsonValue

from skulk.store.mirror_openface import (
    OpenFaceLookup,
    OpenFaceSearch,
    OpenFaceSelectionInput,
    file_page,
)
from skulk.store.preservation_journal import PreservationHostError


@dataclass(frozen=True)
class Permission:
    """One live Core resume decision, invalidated on stop or controller replacement."""

    controller: str
    owner: str
    policy: str
    expires: int
    epoch: int

    def check(self, state: MirrorState, *, drained: bool = False) -> None:
        """Recheck the existing grant, allowing only our own temporary pause."""
        current = state.model_copy(update={"paused": False}) if drained else state
        if (
            not current.restart
            or current.restart.expires != self.expires
            or current.restart.policy_id != self.policy
            or not restart_allowed(current)
            or not current.native_policy
            or not current.native_policy.torrent
        ):
            raise PreservationHostError("openface_sharing_plan_changed")

    def plan_id(self, plan: OpenFaceSharingPlan) -> str:
        """Bind original metadata, file coverage, limits, observer and expiry."""
        return digest(
            canonical_bytes(
                {
                    "domain": "skulk.managed.openface.v1",
                    "review": plan.review_id,
                    "controller": self.controller,
                    "owner": self.owner,
                    "expires": self.expires,
                    "epoch": self.epoch,
                }
            )
        )


def eligible(state: MirrorState, manifest: str) -> bool:
    """Only exact retained members currently allowed to serve may be disclosed."""
    held = state.models.get(manifest)
    native = state.native_models.get(manifest)
    return bool(
        held
        and held.state == "retained"
        and not held.blocked
        and not held.error
        and not (native and native.error)
        and not withdrawal_withholds(state, held)
        and not (state.intake and manifest in state.intake.withheld)
    )


def origins(
    ledger: MirrorLedger, state: MirrorState, manifest: str
) -> set[tuple[str, str]]:
    """Derive canonical names and complete revisions from the enrolled archive."""
    if not eligible(state, manifest):
        return set()
    document = held_manifest(ledger.path / "store", manifest)
    result: set[tuple[str, str]] = set()
    if document:
        for member in document.members:
            name, revision = member_origin(member)
            if not name or not revision or not re.fullmatch("[0-9a-f]{40}", revision):
                continue
            try:
                result.add((repository_id(name), revision))
            except PreservationError:
                continue
    return result


def models(
    ledger: MirrorLedger, permission: Permission, offset: int
) -> dict[str, JsonValue]:
    """Return up to 32 eligible members without contacting a provider."""
    state = ledger.read()
    permission.check(state)
    rows: list[JsonValue] = []
    skipped = 0
    for manifest in sorted(state.models):
        for name, revision in sorted(origins(ledger, state, manifest)):
            if skipped < offset:
                skipped += 1
                continue
            rows.append(
                {"manifest": manifest, "repository": name, "revision": revision}
            )
            if len(rows) > 32:
                break
        if len(rows) > 32:
            break
    return {
        "models": rows[:32],
        "next_offset": offset + 32 if len(rows) > 32 else None,
        "openface_source": openface_find.DEFAULT_SOURCE,
        # Managed Sharing has no background search. Only Check for a match
        # sends this one public repository to the built-in HTTPS catalog.
        "openface_search": True,
    }


def discover(
    ledger: MirrorLedger,
    permission: Permission,
    cache: OpenFaceCache,
    request: OpenFaceSearch | OpenFaceLookup,
    control: OperationControl,
) -> dict[str, JsonValue]:
    """Contact only the built-in catalog for a member of this exact public copy."""
    source = openface_find.DEFAULT_SOURCE
    if request.expected_source != source:
        raise PreservationHostError("openface_source_changed")
    state = ledger.read()
    permission.check(state)
    members = origins(ledger, state, request.manifest)
    if not members:
        raise PreservationHostError("openface_sharing_copy_unavailable")
    if isinstance(request, OpenFaceLookup):
        selection = openface_find.cached_selection(
            cache, request.selection_id, source=source
        )
        if (selection.repository, selection.revision) not in members:
            raise PreservationHostError("openface_sharing_revision_differs")
        control.checkpoint()
        candidate = openface_find.lookup(
            selection,
            source=source,
            offline=request.offline,
            cache=cache,
            control=control,
        )
        return {"selection_id": candidate.selection.key}

    origin = next(
        (item for item in members if item == (request.query, request.revision)), None
    )
    if origin is None:
        raise PreservationHostError("openface_sharing_revision_differs")
    control.checkpoint()
    page = openface_find.search(
        origin[0],
        source=source,
        offset=request.offset,
        cache=cache,
        offline=request.offline,
        control=control,
    )
    matches: list[JsonValue] = []
    for row in cast(list[dict[str, JsonValue]], page["results"]):
        scope = cast(dict[str, JsonValue], row["selection"])
        if (scope["repository"], scope["revision"]) == origin:
            matches.append(
                {
                    **{
                        key: scope[key]
                        for key in (
                            "repository",
                            "revision",
                            "subset",
                            "part_index",
                            "part_total",
                        )
                    },
                    "selection_id": row["selection_id"],
                    "size_bytes": row["size_bytes"],
                }
            )
    return {"results": matches, "next_offset": page["next_offset"]}


@dataclass(frozen=True)
class Review:
    """Exact, offline, reproducible plan for one enabled mirror controller."""

    plan: OpenFaceSharingPlan
    permission: Permission
    state: MirrorState

    def already_shared(self) -> bool:
        """Catalog health changes must not produce a duplicate offer."""
        share = self.plan.share
        return any(
            row.enabled
            and row.manifest == share.manifest
            and row.selection == share.selection
            for row in self.state.openface.values()
        )

    def view(self, offset: int) -> dict[str, JsonValue]:
        """Show the files, common upload budget and unchanged consent expiry."""
        share = self.plan.share
        swarm = parse_torrent(
            self.plan.metainfo, share.selection.infohash_v1, share.selection.repository
        )
        return {
            **self.plan.view(),
            **file_page(swarm, share, offset),
            "selection_id": share.selection.key,
            "plan_id": self.permission.plan_id(self.plan),
            "already_shared": self.already_shared(),
            "consent_expires": self.permission.expires,
            "daily_upload_bytes": self.state.egress_daily,
            "monthly_upload_bytes": self.state.egress_monthly,
        }


def review(
    ledger: MirrorLedger,
    permission: Permission,
    cache: OpenFaceCache,
    request: OpenFaceSelectionInput,
) -> Review:
    """Recheck original cached documents against the exact local signed manifest."""
    state = ledger.read()
    permission.check(state)
    if not eligible(state, request.manifest):
        raise PreservationHostError("openface_sharing_copy_unavailable")
    selection = openface_find.cached_selection(cache, request.selection_id)
    candidate = openface_find.lookup(selection, offline=True, cache=cache)
    plan = prepare(
        ledger,
        request.manifest,
        selection,
        entry=candidate.entry,
        metainfo=candidate.metainfo,
        source=candidate.source,
    )
    if plan.policy != permission.policy:
        raise PreservationHostError("openface_sharing_plan_changed")
    return Review(plan, permission, state)


def restore(ledger: MirrorLedger, before: MirrorState, after: MirrorState) -> None:
    """Undo only our exact paused change, without overwriting a concurrent decision."""
    with ledger.service_lock():
        if ledger.read() == after:
            ledger.update(lambda current: before if current == after else current)


def commit(ledger: MirrorLedger, reviewed: Review) -> tuple[MirrorState, MirrorState]:
    """Add only the reviewed binding to the stopped mirror's existing grant.

    The preservation library permits its desktop shortcut only for per-file
    torrents. A managed mirror serves whole archives. Stage just the separately
    consented OpenFace transport while paused, with no restart authority, and
    let the library recheck and write the original mapping under its own lock.
    """
    plan = reviewed.plan
    permission = reviewed.permission
    original = ledger.read()
    permission.check(original, drained=True)
    native = original.native_policy
    if (
        not original.paused
        or native is None
        or not eligible(original, plan.share.manifest)
        or {k: (r.generation, r.enabled) for k, r in original.openface.items()}
        != {k: (r.generation, r.enabled) for k, r in reviewed.state.openface.items()}
        or (
            not native.openface
            and any(item.enabled for item in original.openface.values())
        )
    ):
        raise PreservationHostError("openface_sharing_plan_changed")

    def stage(current: MirrorState) -> MirrorState:
        if current != original:
            raise PreservationHostError("openface_sharing_plan_changed")
        return current.model_copy(
            update={
                "native_policy": native.model_copy(update={"openface": True}),
                "restart": None,
            }
        )

    with ledger.service_lock():
        staged = ledger.update(stage)
    expected = staged
    try:
        approved = approve(
            ledger,
            replace(plan, policy=policy_id(staged)),
            acknowledge_public_peers=True,
        )
        expected = staged.model_copy(
            update={
                "openface": {**staged.openface, approved.key: approved},
            }
        )
        with ledger.service_lock():
            if ledger.read() != expected:
                raise PreservationHostError("openface_sharing_plan_changed")
            granted = grant_restart(ledger, permission.expires)
        return original, granted
    except (OSError, ValueError):
        # A rejected metadata write must not strand unrelated sharing. Restore
        # only our unchanged, paused staging state, never overwrite a new choice.
        restore(ledger, original, expected)
        raise
