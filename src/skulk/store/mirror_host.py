"""One managed public mirror under the actual preservation owner's lifetime."""

from __future__ import annotations

import asyncio
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import subprocess
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast, final
from urllib.parse import urlsplit

from foxlight_model_preservation.licences import licence_status
from foxlight_model_preservation.mirror_announce import KEY_FILE, dht_port
from foxlight_model_preservation.mirror_cards import (
    MAX_PEERS_BYTES,
    PEERS_PATH,
    PeersDocument,
    verify_card,
)
from foxlight_model_preservation.mirror_models import HeldModel, MirrorState
from foxlight_model_preservation.mirror_native import sharing_available
from foxlight_model_preservation.mirror_recovery import (
    inspect_selection,
    selection_status,
)
from foxlight_model_preservation.mirror_rendezvous import rendezvous_available
from foxlight_model_preservation.mirror_state import (
    MirrorLedger,
    policy_id,
    restart_allowed,
    withdrawal_withholds,
)
from foxlight_model_preservation.models import Manifest, PreservationError
from foxlight_model_preservation.openface_cache import OpenFaceCache
from foxlight_model_preservation.operations import (
    BudgetExceeded,
    DeadlineExceeded,
    OperationCancelled,
    OperationControl,
    failure_code,
)
from foxlight_model_preservation.signing import encode_record, load_key, public_record
from foxlight_model_preservation.storage import WriterBusy, atomic_bytes, directory
from foxlight_model_preservation.transfer import (
    MirrorHTTPError,
    PinnedConnection,
    TransferPolicy,
)
from pydantic import BaseModel, ConfigDict, JsonValue

from skulk.store import mirror_openface
from skulk.store import mirror_openface_catalog as catalog
from skulk.store.mirror_contracts import (
    AddressOutcome,
    MirrorAddressCheck,
    MirrorConfiguration,
    MirrorIntake,
    MirrorJob,
    MirrorModel,
    MirrorPage,
    MirrorRequest,
    MirrorReview,
    MirrorSelection,
    MirrorUsage,
    MirrorWithdrawalAdvisory,
)
from skulk.store.mirror_kits import KitSeal, MirrorKitStore, kit_fingerprint
from skulk.store.mirror_process import MirrorProcess, remove_mirror_request
from skulk.store.mirror_worker import (
    MirrorKitTarget,
    MirrorNativeRuntime,
    MirrorRetainSource,
    MirrorWorkerEvent,
    MirrorWorkerRequest,
)
from skulk.store.preservation_delivery import publication_members
from skulk.store.preservation_io import PreservationIO
from skulk.store.preservation_journal import (
    PreservationHostError,
    PreservationJournal,
    safe_json,
    secure_directory,
)

SourceProvider = Callable[[str, str], AbstractAsyncContextManager[MirrorRetainSource]]
RuntimeProvider = Callable[[str], Awaitable[MirrorNativeRuntime]]

# Same bounds as the desktop community "Check address": plain HTTP allowed,
# ten-second reads and a thirty-second whole-check deadline, no redirects.
ADDRESS_CHECK_POLICY = TransferPolicy(allow_http=True, timeout=10, deadline_seconds=30)
WITHDRAWAL_ADVICE = (
    "A publisher withdrew this listing; you decide. Catalogs are discovery, not "
    "authority: this verified copy, its signed manifest, licence and notices are "
    "unchanged. To stop serving it (for example after a legal notice), block it."
)


@dataclass
class _Admission:
    """One Core-started standing-intake admission; see ``offer_public_copy``.

    ``current`` is the job that stands in for the controller while no
    controller runs, so the page can name it. ``aborted`` is set by any
    operator Stop while the admission exists and is never cleared.
    """

    current: str | None = None
    aborted: bool = False
    openface: bool = False


class _Enrollment(BaseModel):
    """Protected filesystem identity, never an operator path or network grant."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    identity: tuple[int, int]


@final
class MirrorHost:
    """Persistent controller and bounded byte jobs; construction starts no sharing."""

    def __init__(
        self,
        root: Path,
        journal: PreservationJournal,
        storage: PreservationIO,
        command: Callable[[Path], tuple[str, ...]],
        source: SourceProvider,
        runtime: RuntimeProvider,
    ) -> None:
        self.root, self.journal, self.storage = root, journal, storage
        self.command, self.source, self.runtime = command, source, runtime
        self.path = root / "managed-mirror"
        self.requests = root / "mirror-requests"
        secure_directory(self.requests)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._processes: dict[str, MirrorProcess] = {}
        self._openface_cache = OpenFaceCache(root / "managed-openface-cache")
        self._openface_epoch = 0
        self._openface_changes = asyncio.Lock()
        self._openface_requests: dict[tuple[str, str], OperationControl] = {}
        self._openface_approvals: set[asyncio.Task[dict[str, JsonValue]]] = set()
        self._openface: dict[str, mirror_openface.OpenFaceObservation] = {}
        self._cancellations: dict[str, asyncio.Task[MirrorJob]] = {}
        self._closing: asyncio.Task[None] | None = None
        self._closed = False
        self._restored = False
        self.kits = MirrorKitStore(root, journal)
        self._downloads: set[asyncio.Task[object]] = set()
        self._kit_removals: dict[str, asyncio.Task[MirrorJob]] = {}
        self._labels: dict[str, tuple[str, int, int]] = {}
        self._label_lock = threading.RLock()
        self._admission: _Admission | None = None
        self._admission_lock = asyncio.Lock()
        self._offers: set[asyncio.Task[None]] = set()
        self._address_lock = asyncio.Lock()
        self._address_work: asyncio.Future[MirrorAddressCheck] | None = None
        journal.interrupt_mirror_jobs()

    def _enrollment(self) -> _Enrollment | None:
        value = self.journal.setting("mirror-root")
        return (
            _Enrollment.model_validate_json(safe_json(value))
            if value is not None
            else None
        )

    def _ledger(self) -> MirrorLedger:
        selected = self._enrollment()
        if selected is None:
            raise PreservationHostError("mirror_not_configured")
        ledger = MirrorLedger(self.path)
        if ledger.read().identity["."] != selected.identity:
            raise PreservationHostError("mirror_directory_changed")
        return ledger

    def _live_openface(self) -> mirror_openface.OpenFaceObservation | None:
        for job_id, receipt in self._openface.items():
            worker = self._processes.get(job_id)
            if worker is not None and worker.alive():
                return receipt
        return None

    def _openface_permission(
        self, state: MirrorState, owner: str
    ) -> catalog.Permission | None:
        """Only a live, standing BitTorrent grant can accept a new offer."""
        intent = self.journal.setting("mirror-running-intent")
        if not isinstance(intent, dict) or not state.restart:
            return None
        controller = cast(dict[str, JsonValue], intent).get("job_id")
        if (
            not isinstance(controller, str)
            or self._admission is not None
            or not self._sharing(_Admission(), controller)
            or (activity := self.job(controller).activity) is None
            or not activity.running
            or not state.native_policy
            or not state.native_policy.torrent
            or not restart_allowed(state)
            or self.journal.setting("mirror-approved-resume")
            != {"policy_id": state.restart.policy_id, "expires": state.restart.expires}
        ):
            return None
        return catalog.Permission(
            controller,
            owner,
            state.restart.policy_id,
            state.restart.expires,
            self._openface_epoch,
        )

    async def openface(
        self, request: mirror_openface.OpenFaceRequest
    ) -> mirror_openface.OpenFaceReply:
        """Control this owner's mirror. Never accept paths, peers or target URLs."""
        if self._closed:
            raise PreservationHostError("core_stopped")
        try:
            return await self._openface_action(request)
        except OperationCancelled as error:
            raise PreservationHostError("openface_cancelled") from error
        except DeadlineExceeded as error:
            raise PreservationHostError("openface_deadline_exceeded") from error
        except BudgetExceeded as error:
            raise PreservationHostError("openface_metadata_budget_exceeded") from error
        except PreservationError as error:
            code = str(error)
            if not re.fullmatch("openface_[a-z_]{1,64}", code):
                code = "openface_unavailable"
            raise PreservationHostError(code) from error

    async def _openface_action(
        self, request: mirror_openface.OpenFaceRequest
    ) -> mirror_openface.OpenFaceReply:
        data = request.input
        if request.action == "cancel" and isinstance(
            data, mirror_openface.OpenFaceCancel
        ):
            active = self._openface_requests.get((request.owner_id, data.request_id))
            if active:
                active.cancel()
            return request.reply({})
        if request.action in {"stop", "stop-all"}:
            binding = (
                data.binding_id
                if isinstance(data, mirror_openface.OpenFaceBinding)
                else None
            )
            self._openface_epoch += 1
            async with self._openface_changes:
                return await self._withdraw_openface(request, binding)
        if isinstance(data, mirror_openface.OpenFaceBinding):
            return request.reply(
                await self.storage.run(
                    lambda: mirror_openface.files(
                        self._ledger(), data.binding_id, data.offset
                    )
                )
            )
        if request.action == "read":
            if self._enrollment() is None:
                return request.reply(
                    {"available": False, "can_add": False, "choices": []}
                )
            state = await self.storage.run(lambda: self._ledger().read())
            permission = self._openface_permission(state, request.owner_id)
            return request.reply(
                mirror_openface.choices(
                    state, self._live_openface(), can_add=permission is not None
                )
            )
        if isinstance(
            data, mirror_openface.OpenFaceSearch | mirror_openface.OpenFaceLookup
        ):
            key = (request.owner_id, data.request_id)
            # Reserve before the first await so Cancel can reach a pending read.
            # Leave the other storage effect slot free for Stop.
            if self._openface_requests:
                raise PreservationHostError("openface_busy_try_again")
            control = OperationControl()
            self._openface_requests[key] = control
            try:
                permission = await self._require_openface(request.owner_id)
                result = await self.storage.run(
                    lambda: catalog.discover(
                        self._ledger(), permission, self._openface_cache, data, control
                    )
                )
                control.checkpoint()
                return request.reply(result)
            finally:
                self._openface_requests.pop(key, None)

        permission = await self._require_openface(request.owner_id)
        if isinstance(data, mirror_openface.OpenFacePage):
            return request.reply(
                await self.storage.run(
                    lambda: catalog.models(self._ledger(), permission, data.offset)
                )
            )
        if isinstance(data, mirror_openface.OpenFaceReview):
            return request.reply(
                await self.storage.run(
                    lambda: catalog.review(
                        self._ledger(), permission, self._openface_cache, data
                    ).view(data.offset)
                )
            )
        if isinstance(data, mirror_openface.OpenFaceApproval):
            if not data.public_peers:
                raise PreservationHostError("openface_sharing_consent_required")
            if self._openface_changes.locked() or self._admission_lock.locked():
                raise PreservationHostError("sharing_busy_try_again")
            operation = asyncio.create_task(self._approve_openface(permission, data))
            self._openface_approvals.add(operation)
            try:
                return request.reply(await self._await_control(operation))
            finally:
                self._openface_approvals.discard(operation)
        raise PreservationHostError("invalid_control")

    async def _require_openface(self, owner: str) -> catalog.Permission:
        state = await self.storage.run(lambda: self._ledger().read())
        permission = self._openface_permission(state, owner)
        if permission is None:
            raise PreservationHostError("community_consent_required")
        return permission

    async def _approve_openface(
        self, permission: catalog.Permission, data: mirror_openface.OpenFaceApproval
    ) -> dict[str, JsonValue]:
        """Review before draining, then use the same admission and stop fences as intake."""
        async with self._openface_changes, self._admission_lock:
            reviewed = await self.storage.run(
                lambda: catalog.review(
                    self._ledger(), permission, self._openface_cache, data
                )
            )
            if (
                reviewed.already_shared()
                or data.plan_id != permission.plan_id(reviewed.plan)
                or permission != await self._require_openface(permission.owner)
                or set(self._tasks) != {permission.controller}
            ):
                raise PreservationHostError("openface_sharing_plan_changed")
            admission = _Admission(current=permission.controller, openface=True)
            self._admission = admission
            try:
                await self._stop(permission.controller, operator=False)
                if self._halted(admission):
                    raise PreservationHostError("openface_sharing_plan_changed")
                try:
                    if permission.epoch != self._openface_epoch:
                        raise PreservationHostError("openface_sharing_plan_changed")
                    before, granted = await self.storage.run(
                        lambda: catalog.commit(self._ledger(), reviewed)
                    )
                    if (
                        self._halted(admission)
                        or permission.epoch != self._openface_epoch
                    ):
                        await self.storage.run(
                            lambda: catalog.restore(self._ledger(), before, granted)
                        )
                        raise PreservationHostError("openface_sharing_plan_changed")
                    policy = policy_id(granted)
                    self.journal.set_setting(
                        "mirror-approved-resume",
                        {
                            "policy_id": policy,
                            "expires": permission.expires,
                        },
                    )
                finally:
                    if not self._halted(admission):
                        await self._resume_admission(admission, "core-openface")
                if (
                    self._halted(admission)
                    or admission.current is None
                    or not self._sharing(admission, admission.current)
                ):
                    raise PreservationHostError("openface_sharing_not_enabled")
                return {"binding_id": reviewed.plan.share.key, "plan_id": data.plan_id}
            finally:
                self._admission = None

    async def _withdraw_openface(
        self, request: mirror_openface.OpenFaceRequest, binding: str | None
    ) -> mirror_openface.OpenFaceReply:
        # A controller tick can hold the ledger writer lock. WriterBusy means
        # the transaction never started. Keep the original scope and deadline
        # and recheck the enrolled ledger on every attempt.
        deadline = time.monotonic() + 5
        while True:
            try:
                committed = await self.storage.run(
                    lambda: mirror_openface.revoke(self._ledger(), binding)
                )
                break
            except WriterBusy as error:
                if time.monotonic() >= deadline:
                    raise PreservationHostError("mirror_stop_incomplete") from error
                await asyncio.sleep(0.05)
        # The lock also covers a controller we cannot observe. Never announce
        # success on a timeout or rely on a sample queued before withdrawal.
        while await self.storage.run(lambda: self._ledger().running()):
            receipt = self._live_openface()
            if receipt is not None and receipt.confirms(binding, committed):
                break
            if time.monotonic() >= deadline:
                raise PreservationHostError("mirror_stop_incomplete")
            await asyncio.sleep(0.2)
        result: dict[str, JsonValue] = {"withdrawn": True}
        if binding is not None:
            result["binding_id"] = binding
        return request.reply(result)

    def _configuration(self, state: MirrorState) -> MirrorConfiguration | None:
        value = self.journal.setting("mirror-configuration")
        old = (
            MirrorConfiguration.model_validate_json(safe_json(value))
            if value is not None
            else None
        )
        native = state.native_policy
        ipfs = bool(native and native.ipfs_binary)
        if ipfs and (old is None or old.peer_setup_id is None):
            return None
        # The ledger holds an announcement only once its disclosure was
        # recorded; an address saved without one stays in Core's settings.
        announce = state.announce
        saved_url = old.public_url if old is not None else None
        return MirrorConfiguration(
            name=state.name,
            disk_bytes=state.disk_bytes,
            ingress_daily=state.ingress_daily,
            egress_daily=state.egress_daily,
            egress_monthly=state.egress_monthly,
            http=state.http_enabled,
            exposure="network" if state.bind == "0.0.0.0" else "loopback",
            port=state.port,
            ipfs=ipfs,
            torrent=native.torrent if native else False,
            peer_setup_id=old.peer_setup_id if old and ipfs else None,
            max_active=native.max_active if native else 2,
            session_seconds=native.session_seconds if native else 3600,
            session_bytes=native.session_bytes if native else 64 * 1024**2,
            upload_rate=native.upload_rate if native else 1024**2,
            public_url=announce.public_url if announce is not None else saved_url,
            announce_dht=announce.dht
            if announce is not None
            else bool(old and saved_url and old.announce_dht),
            publish_nostr=announce.nostr
            if announce is not None
            else bool(old and saved_url and old.publish_nostr),
            follow_withdrawals=state.follow_withdrawals,
            announce_disclosure=old.announce_disclosure
            if old is not None and (announce is not None or saved_url is not None)
            else None,
        )

    def _view(self, state: MirrorState, offset: int) -> MirrorPage:
        selections = sorted(state.models.items())
        models = tuple(
            self._model(identity, held, state)
            for identity, held in selections[offset : offset + 20]
        )
        advisories = [
            MirrorWithdrawalAdvisory(
                manifest_id=identity,
                source_id=held.withdrawal.source_id,
                catalog_id=held.withdrawal.catalog_id,
                observed_at=held.withdrawal.observed_at,
                acknowledged=held.withdrawal.acknowledged,
                serving_withheld=withdrawal_withholds(state, held),
                blocked=held.blocked,
                advice=WITHDRAWAL_ADVICE,
            )
            for identity, held in selections
            if held.withdrawal is not None and held.state != "removed"
        ]
        return MirrorPage(
            configured=True,
            available=True,
            openface_sharing="sovereign.openface-sharing.v1"
            if offset == 0 and (state.openface or sharing_available())
            else None,
            policy_id=policy_id(state),
            configuration=self._configuration(state),
            paused=state.paused or self.journal.setting("mirror-stopped") is True,
            restart_expires=state.restart.expires if state.restart else None,
            restart_allowed=restart_allowed(state),
            models=models,
            model_count=len(selections),
            next_offset=offset + 20 if offset + 20 < len(selections) else None,
            intake=MirrorIntake.observed(state.intake) if state.intake else None,
            usage=_usage(state),
            follow_withdrawals=state.follow_withdrawals,
            withdrawal_advisories=tuple(advisories[:100]),
            withdrawal_advisory_count=len(advisories),
        )

    def _announcement(
        self, state: MirrorState | None, live: bool
    ) -> tuple[bool, bool, tuple[str, ...]]:
        """What the owned controller announces now, and why anything is off."""
        value = self.journal.setting("mirror-configuration")
        saved = (
            MirrorConfiguration.model_validate_json(safe_json(value))
            if value is not None
            else None
        )
        if state is None:
            return False, False, ("mirror_unavailable",)
        announce = state.announce
        reasons: list[str] = []
        if announce is None:
            if saved is not None and saved.public_url is not None:
                reasons.append("announce_disclosure_required")
            else:
                reasons.append("no_public_url")
            return False, False, tuple(reasons)
        # The core announces only beside its HTTP server: a native-only mirror
        # (HTTP off) publishes no card, DHT announcement or relay copy.
        if not live or not state.http_enabled:
            reasons.append("not_serving")
        if state.paused or state.left:
            reasons.append("paused")
        # The core joins the DHT only where its rendezvous runtime exists.
        dht = dht_port(announce) is not None and rendezvous_available()
        if not announce.dht:
            reasons.append("dht_not_selected")
        elif dht_port(announce) is None:
            reasons.append("dht_needs_plain_http_root_url")
        elif not rendezvous_available():
            reasons.append("dht_unavailable")
        if not announce.nostr:
            reasons.append("nostr_not_selected")
        serving = live and state.http_enabled and not state.paused and not state.left
        return (
            serving and dht,
            serving and announce.nostr,
            tuple(reasons),
        )

    def _model(self, identity: str, held: HeldModel, state: MirrorState) -> MirrorModel:
        with self._label_lock:
            if held.state == "removed":
                self._labels.pop(identity, None)
            metadata = self._labels.get(identity)
        return MirrorModel(
            manifest_id=identity,
            state=held.state,
            pinned=held.pinned,
            blocked=held.blocked,
            error_code=held.error
            if held.error is None or re.fullmatch(r"[a-z_]{1,80}", held.error)
            else "invalid_or_unsafe",
            name=metadata[0] if metadata is not None else None,
            member_count=metadata[1] if metadata is not None else None,
            size_bytes=metadata[2] if metadata is not None else None,
            # Same projection everywhere a selection is reported: the page and
            # the exact lookup agree on what the owner keeps back.
            withheld=state.intake is not None and identity in state.intake.withheld,
        )

    def _load_labels(self, state: MirrorState, offset: int) -> None:
        ledger = self._ledger()
        for identity, held in sorted(state.models.items())[offset : offset + 20]:
            with self._label_lock:
                if held.state == "removed":
                    self._labels.pop(identity, None)
                if held.state == "removed" or identity in self._labels:
                    continue
            try:
                metadata = inspect_selection(ledger, identity)
            except (OSError, ValueError):
                continue
            with self._label_lock:
                if len(self._labels) < 1000:
                    self._labels[identity] = (
                        metadata.name,
                        len(metadata.members),
                        metadata.total_bytes,
                    )

    async def selection(self, manifest_id: str) -> MirrorSelection:
        """Observe an exact selection without pagination, IO replay or authority changes."""
        configured = self._enrollment() is not None
        fallback = MirrorSelection(
            manifest_id=manifest_id, configured=configured, available=not configured
        )
        if not configured:
            return fallback

        def observe() -> MirrorSelection:
            ledger = self._ledger()
            held = selection_status(ledger, manifest_id)
            state = ledger.read()
            return MirrorSelection(
                manifest_id=manifest_id,
                configured=True,
                available=True,
                policy_id=policy_id(state),
                model=self._model(manifest_id, held, state)
                if held is not None
                else None,
            )

        try:
            return await self.storage.probe(
                "mirror-selection:" + manifest_id, observe, fallback
            )
        except (OSError, ValueError):
            return fallback

    async def review(self, manifest_id: str) -> MirrorReview:
        """Authenticate complete bounded terms locally without tensor reads or signing."""

        def inspect() -> MirrorReview:
            ledger = self._ledger()
            manifest = inspect_selection(ledger, manifest_id)
            if not isinstance(manifest, Manifest):
                raise PreservationHostError("public_mirror_pmf_transport_unavailable")
            held = selection_status(ledger, manifest_id)
            if held is None or held.state == "removed":
                raise PreservationHostError("mirror_selection_changed")
            trust = held.grant.trust
            result = MirrorReview(
                manifest_id=manifest_id,
                name=manifest.name,
                size_bytes=manifest.total_bytes,
                workloads=manifest.workloads,
                runtime_requirements=manifest.runtime_requirements,
                members=publication_members(manifest, private_capture=False),
                capture_key_ids=tuple(
                    key.key_id
                    for key in trust.keys
                    if key.key_id not in trust.revoked_keys
                ),
                capture_threshold=trust.threshold,
            )
            if (
                len(
                    json.dumps(
                        result.model_dump(mode="json"), ensure_ascii=True
                    ).encode()
                )
                > 48000
            ):
                raise PreservationHostError("metadata_preview_too_large")
            with self._label_lock:
                if len(self._labels) < 1000:
                    self._labels[manifest_id] = (
                        manifest.name,
                        len(manifest.members),
                        manifest.total_bytes,
                    )
            return result

        return await self.storage.run(inspect)

    async def page(self, offset: int = 0) -> MirrorPage:
        """Read bounded local metadata and owned activity without starting work."""
        if not 0 <= offset <= 1000:
            raise PreservationHostError("invalid_offset")
        selected = self._enrollment() is not None
        fallback = MirrorPage(configured=selected, available=not selected)
        state: MirrorState | None = None
        try:

            def snapshot() -> MirrorState | None:
                return self._ledger().read()

            state = (
                await self.storage.probe("mirror-state", snapshot, None)
                if selected
                else None
            )
            if state is not None:
                observed = state
                # Labels contain only previously authenticated immutable payload
                # facts. A bounded/coalesced probe fills the small cache even if
                # this request times out; a slow large card cannot hide custody
                # state forever or enqueue repeated unbounded metadata reads.
                await self.storage.probe(
                    "mirror-labels", lambda: self._load_labels(observed, offset), None
                )
            page = self._view(state, offset) if state is not None else fallback
        except (ValueError, OSError):
            page = fallback
            state = None
        controller: str | None = None
        activity = None
        for job_id in self._tasks.keys() | self._processes.keys():
            job, _ = self.journal.mirror_job(job_id)
            if job.kind != "run":
                continue
            owned = self._processes.get(job_id)
            controller = job_id
            activity = job.activity if owned is not None and owned.alive() else None
            break
        admission = self._admission
        if controller is None and admission is not None and not admission.aborted:
            # Between a standing-intake admission's steps no controller runs,
            # yet sharing is meant to continue. Report the step in flight so a
            # Stop on it aborts the admission instead of missing it.
            controller = admission.current
        if page.configured and page.available:
            dht, nostr, reasons = self._announcement(
                state, activity is not None and activity.running
            )
            page = page.model_copy(
                update={
                    "dht_announcing": dht,
                    "nostr_publishing": nostr,
                    "announce_reasons": reasons,
                }
            )
        if controller is None:
            return page
        return page.model_copy(
            update={"controller_job_id": controller, "activity": activity}
        )

    def job(self, job_id: str) -> MirrorJob:
        """Observe one durable receipt; historical ports never become live again."""
        job, _ = self.journal.mirror_job(job_id)
        process = self._processes.get(job_id)
        if (
            job.activity is not None
            and job.activity.running
            and (process is None or not process.alive())
        ):
            return job.model_copy(update={"activity": None})
        return job

    @asynccontextmanager
    async def kit_file(self, job_id: str) -> AsyncIterator[tuple[int, KitSeal]]:
        """Lease an unchanged prepared file until response/disconnect cleanup finishes."""
        if self._closed:
            raise PreservationHostError("preservation_host_closed")
        job = self.job(job_id)
        if (
            job.kind != "prepare_kit"
            or job.state != "succeeded"
            or job.kit is None
            or job.kit_removed
        ):
            raise PreservationHostError("mirror_kit_not_ready")

        sealed: list[KitSeal] = []

        def open_prepared() -> int:
            descriptor, seal = self.kits.open(job_id)
            if seal.public() != job.kit:
                os.close(descriptor)
                raise PreservationHostError("mirror_kit_generation_changed")
            sealed.append(seal)
            return descriptor

        owner = asyncio.current_task()
        if owner is None:
            raise PreservationHostError("mirror_kit_owner_unavailable")
        self._downloads.add(owner)
        try:
            async with self.storage.directory(open_prepared) as descriptor:
                yield descriptor, sealed[0]
        finally:
            self._downloads.discard(owner)

    async def kit_chunk(
        self, descriptor: int, seal: KitSeal, offset: int, size: int
    ) -> bytes:
        """Read one bounded unchanged range from an already leased descriptor."""
        if (
            offset < 0
            or not 1 <= size <= 1024**2
            or offset + size > seal.fingerprint.size_bytes
        ):
            raise PreservationHostError("invalid_kit_range")

        def read() -> bytes:
            if kit_fingerprint(descriptor) != seal.fingerprint:
                raise PreservationHostError("mirror_kit_file_changed")
            result = os.pread(descriptor, size, offset)
            if len(result) != size or kit_fingerprint(descriptor) != seal.fingerprint:
                raise PreservationHostError("mirror_kit_file_changed")
            return result

        return await self.storage.run(read)

    async def remove_kit(self, job_id: str, confirmation: str) -> MirrorJob:
        """Own explicit generation removal through actual IO completion, never model deletion."""
        if confirmation != job_id:
            raise PreservationHostError("mirror_kit_confirmation_required")
        if self._closed:
            raise PreservationHostError("preservation_host_closed")
        job = self.job(job_id)
        if (
            job.kind != "prepare_kit"
            or job_id in self._tasks
            or job_id in self._processes
            or job_id in self._cancellations
        ):
            raise PreservationHostError("mirror_kit_busy_or_unknown")
        existing = self._kit_removals.get(job_id)
        if existing is None:
            existing = asyncio.create_task(self._remove_kit(job_id, confirmation))
            self._kit_removals[job_id] = existing
            existing.add_done_callback(self._observe_task)
        return await self._await_control(existing)

    async def _remove_kit(self, job_id: str, confirmation: str) -> MirrorJob:
        try:
            artifact = await self.storage.run(
                lambda: self.kits.remove(job_id, confirmation)
            )
            job, _ = self.journal.mirror_job(job_id)
            result = job.model_copy(
                update={
                    "kit": artifact,
                    "kit_removed": True,
                    "updated_at": int(time.time()),
                }
            )
            self.journal.update_mirror_job(result)
            return result
        finally:
            self._kit_removals.pop(job_id, None)

    async def start(self, decision: MirrorRequest) -> MirrorJob:
        """Reserve once and own the known operation independently of its client."""
        return await self._start(decision)

    async def _start(
        self, decision: MirrorRequest, *, internal: bool = False, intake: bool = False
    ) -> MirrorJob:
        if self._closed:
            raise PreservationHostError("preservation_host_closed")
        job, created = self.journal.reserve_mirror(decision)
        if not created:
            return self.job(job.job_id)
        if intake:
            job = job.model_copy(update={"admitted_by": "intake"})
            self.journal.update_mirror_job(job)
        active = [self.journal.mirror_job(identity)[0] for identity in self._tasks]
        compatible: set[str] = (
            {"run", "prepare_kit"}
            if decision.kind == "model"
            else {"run"}
            if decision.kind == "prepare_kit"
            else {"prepare_kit"}
            if decision.kind == "run"
            else set()
        )
        # A standing-intake admission owns the controller between its steps;
        # other decisions wait for it rather than interleave (model controls
        # such as block stay available, as beside a running controller).
        admitting = (
            self._admission is not None
            # Only once it has begun stopping the controller: while an offer
            # is merely evaluated, the running controller already refuses
            # conflicting decisions, and nothing else needs to wait.
            and self._admission.current is not None
            and not internal
            and (
                self._admission.openface
                or decision.kind not in {"model", "prepare_kit"}
            )
        )
        if (
            admitting
            or self._cancellations
            or any(other.kind not in compatible for other in active)
        ):
            failed = job.model_copy(
                update={
                    "state": "failed",
                    "error_code": "mirror_busy_stop_first",
                    "updated_at": int(time.time()),
                }
            )
            self.journal.update_mirror_job(failed)
            return failed
        self._tasks[job.job_id] = asyncio.create_task(self._execute(job.job_id))
        self._tasks[job.job_id].add_done_callback(self._observe_task)
        return job

    @staticmethod
    def _observe_task[T](task: asyncio.Task[T]) -> None:
        if not task.cancelled():
            task.exception()

    def _checkpoint(self, job_id: str) -> None:
        if self._closed or self.journal.mirror_job(job_id)[0].state == "cancelling":
            raise asyncio.CancelledError

    async def _execute(self, job_id: str) -> None:
        job, decision = self.journal.mirror_job(job_id)
        error: str | None = "mirror_worker_failed"
        result: MirrorWorkerEvent | None = None
        completed = False
        prior_approval: object = None
        try:
            if job.state == "cancelling" or self._closed:
                raise asyncio.CancelledError
            selected = self._enrollment()
            if selected is not None:
                current = await self.storage.run(lambda: self._ledger().read())
                if policy_id(current) != decision.policy_id:
                    raise PreservationHostError("mirror_policy_changed")
            self._checkpoint(job_id)
            if decision.kind == "configure":
                if selected is not None and decision.policy_id is None:
                    raise PreservationHostError("mirror_policy_review_required")
                self.journal.set_setting("mirror-approved-resume", None)
                self.journal.set_setting("mirror-running-intent", None)
                self.journal.set_setting("mirror-stopped", True)
            elif selected is None:
                raise PreservationHostError("mirror_not_configured")
            runtime = None
            if decision.configuration is not None and decision.configuration.ipfs:
                setup = decision.configuration.peer_setup_id
                if setup is None:
                    raise PreservationHostError("peer_setup_required")
                runtime = await self.runtime(setup)
            self._checkpoint(job_id)
            if decision.kind == "run":
                await self._run_intent(job_id, decision)
            elif decision.kind == "recover":
                # An explicit offline check is never a standing sharing grant.
                # Clear host restart intent before byte work, including when an
                # interrupted worker's final commit observation is lost.
                self.journal.set_setting("mirror-approved-resume", None)
                self.journal.set_setting("mirror-running-intent", None)
                self.journal.set_setting("mirror-stopped", True)
            self.journal.update_mirror_job(
                job.model_copy(
                    update={"state": "running", "updated_at": int(time.time())}
                )
            )
            worker = MirrorWorkerRequest(
                mirror_path=self.path,
                mirror_identity=selected.identity if selected else None,
                decision=decision,
                runtime=runtime,
            )
            if decision.kind == "retain":
                if decision.copy_id is None or decision.manifest_id is None:
                    raise PreservationHostError("public_copy_required")
                # Clear first so an interrupted intake can never leave stale
                # permission behind; a covered copy restores it below.
                prior_approval = self.journal.setting("mirror-approved-resume")
                self.journal.set_setting("mirror-approved-resume", None)
                async with self.source(
                    decision.copy_id, decision.manifest_id
                ) as source:
                    result, error = await self._worker(
                        job_id, worker.model_copy(update={"source": source})
                    )
            elif decision.kind == "prepare_kit":
                if decision.manifest_id is None:
                    raise PreservationHostError("mirror_selection_required")
                manifest_id = decision.manifest_id
                await self.storage.run(lambda: self.kits.prepare(job_id, manifest_id))
                async with self.storage.directory(
                    lambda: self.kits.target(job_id)
                ) as target:
                    info = os.fstat(target)
                    result, error = await self._worker(
                        job_id,
                        worker.model_copy(
                            update={
                                "kit_target": MirrorKitTarget(
                                    descriptor=target,
                                    device=info.st_dev,
                                    inode=info.st_ino,
                                )
                            }
                        ),
                    )
            else:
                result, error = await self._worker(job_id, worker)
            if result is None:
                error = error or "mirror_worker_failed"
            elif decision.kind == "recover" and error is None:
                if result.manifest_id != decision.manifest_id:
                    raise PreservationHostError("mirror_worker_protocol")
            elif decision.kind == "configure":
                if result.mirror_identity is None:
                    raise PreservationHostError("mirror_worker_protocol")
                self.journal.set_setting(
                    "mirror-root",
                    _Enrollment(identity=result.mirror_identity).model_dump(
                        mode="json"
                    ),
                )
                if decision.configuration is not None:
                    self.journal.set_setting(
                        "mirror-configuration",
                        decision.configuration.model_dump(mode="json"),
                    )
            elif decision.kind == "retain" and error is None:
                await self._keep_covered_approval(decision, prior_approval)
            elif decision.kind == "intake" and error is None:
                if result.policy_id != decision.policy_id:
                    # Exactly as the core: a changed policy clears restart
                    # permission. A withheld-list change alone keeps it.
                    self.journal.set_setting("mirror-approved-resume", None)
                    self.journal.set_setting("mirror-running-intent", None)
            elif decision.kind == "grant_resume":
                self.journal.set_setting(
                    "mirror-approved-resume",
                    {
                        "policy_id": decision.policy_id,
                        "expires": decision.resume_expires,
                    },
                )
            elif decision.kind == "revoke_resume":
                self.journal.set_setting("mirror-approved-resume", None)
                self.journal.set_setting("mirror-running-intent", None)
            elif decision.kind == "prepare_kit" and error is None:
                if (
                    result.kit_seal is None
                    or result.manifest_id != decision.manifest_id
                ):
                    raise PreservationHostError("mirror_worker_protocol")
                sealed = result.kit_seal
                artifact = await self.storage.run(
                    lambda: self.kits.record(job_id, sealed)
                )
                current, _ = self.journal.mirror_job(job_id)
                self.journal.update_mirror_job(
                    current.model_copy(update={"kit": artifact})
                )
            completed = result is not None and error is None
        except asyncio.CancelledError:
            error = "core_stopped" if self._closed else "cancelled"
        except (ValueError, OSError) as failure:
            error = (
                failure.code
                if isinstance(failure, PreservationHostError)
                else failure_code(failure)
            )
        finally:
            if not completed and error is None:
                error = "mirror_worker_failed"
            current, _ = self.journal.mirror_job(job_id)
            if job_id not in self._processes:
                state = (
                    "interrupted"
                    if self._closed
                    else "cancelled"
                    if current.state == "cancelling" or error == "cancelled"
                    else "failed"
                    if error
                    else "succeeded"
                )
                if decision.kind == "retain" and state == "failed":
                    # A failed retain changed nothing the grant covers when the
                    # ledger still holds the exact original grant: restore
                    # Core's approval before the receipt is terminal, so the
                    # sharing it was cleared for can resume. A cancelled
                    # retain stays cleared, and a changed policy refuses.
                    with suppress(ValueError, OSError):
                        await self._keep_covered_approval(decision, prior_approval)
                self.journal.update_mirror_job(
                    current.model_copy(
                        update={
                            "state": state,
                            "activity": None,
                            "error_code": error,
                            "updated_at": int(time.time()),
                            "kit": current.kit if state == "succeeded" else None,
                        }
                    )
                )
                self._tasks.pop(job_id, None)
                if decision.kind == "run" and not self._closed:
                    self.journal.set_setting("mirror-running-intent", None)
                    self.journal.set_setting("mirror-stopped", True)
            else:
                # A real group-drain failure retains ownership and blocks new
                # control. Never convert it into a successful stopped receipt.
                self.journal.update_mirror_job(
                    current.model_copy(
                        update={
                            "state": "cancelling",
                            "error_code": "mirror_stop_incomplete",
                            "updated_at": int(time.time()),
                        }
                    )
                )

    async def _keep_covered_approval(
        self,
        decision: MirrorRequest,
        prior: object,
    ) -> None:
        """Restore Core's standing permission when the core kept the grant.

        The core keeps the restart grant only for a copy its standing intake
        policy already covers, with the policy identity unchanged. Core's own
        approval is restored only for exactly that grant, never widened.
        """
        if not isinstance(prior, dict):
            return
        approval = cast(dict[str, JsonValue], prior)
        if approval.get("policy_id") != decision.policy_id:
            return
        state = await self.storage.run(lambda: self._ledger().read())
        if (
            state.restart is not None
            and state.restart.policy_id == policy_id(state) == decision.policy_id
            and state.restart.expires == approval.get("expires")
        ):
            self.journal.set_setting(
                "mirror-approved-resume",
                {"policy_id": decision.policy_id, "expires": state.restart.expires},
            )

    async def _run_intent(self, job_id: str, decision: MirrorRequest) -> None:
        state = await self.storage.run(lambda: self._ledger().read())
        self._checkpoint(job_id)
        if policy_id(state) != decision.policy_id:
            raise PreservationHostError("mirror_policy_changed")
        if decision.mode == "resume":
            approved = self.journal.setting("mirror-approved-resume")
            if approved != {
                "policy_id": decision.policy_id,
                "expires": state.restart.expires if state.restart else None,
            }:
                raise PreservationHostError("mirror_resume_permission_required")
            if not restart_allowed(state.model_copy(update={"paused": False})):
                raise PreservationHostError("mirror_resume_permission_required")
            self.journal.set_setting(
                "mirror-running-intent",
                {
                    "job_id": job_id,
                    "policy_id": decision.policy_id,
                    "expires": state.restart.expires if state.restart else None,
                },
            )
        else:
            self.journal.set_setting("mirror-running-intent", None)
        self.journal.set_setting("mirror-stopped", False)

    async def _worker(
        self, job_id: str, request: MirrorWorkerRequest
    ) -> tuple[MirrorWorkerEvent | None, str | None]:
        path = self.requests / (job_id + ".json")

        def save() -> None:
            with directory(self.requests) as parent:
                atomic_bytes(parent, path.name, request.model_dump_json().encode())

        await self.storage.run(save)
        process = await MirrorProcess.start(
            self.command(path),
            request.source.descriptor
            if request.source
            else request.kit_target.descriptor
            if request.kit_target
            else None,
            self.storage,
        )
        self._processes[job_id] = process
        result: MirrorWorkerEvent | None = None
        error: str | None = None

        def receive(event: MirrorWorkerEvent) -> None:
            nonlocal result, error
            job, _ = self.journal.mirror_job(job_id)
            if event.event == "error":
                error = event.error_code or "mirror_worker_failed"
            elif event.event == "result":
                if result is not None:
                    raise PreservationHostError("mirror_worker_protocol")
                result = event
            elif event.event in {"ready", "activity"}:
                if request.decision.kind != "run" or event.activity is None:
                    raise PreservationHostError("mirror_worker_protocol")
                if (
                    event.event == "activity"
                    and event.activity.running
                    and event.openface
                ):
                    self._openface[job_id] = event.openface
                else:
                    self._openface.pop(job_id, None)
                self.journal.update_mirror_job(
                    job.model_copy(
                        update={
                            "activity": event.activity,
                            "updated_at": int(time.time()),
                        }
                    )
                )
            else:
                self.journal.update_mirror_job(
                    job.model_copy(
                        update={
                            "bytes_hashed": max(job.bytes_hashed, event.bytes_hashed),
                            "bytes_copied": max(job.bytes_copied, event.bytes_copied),
                            "bytes_received": max(
                                job.bytes_received, event.bytes_received
                            ),
                            "updated_at": int(time.time()),
                        }
                    )
                )

        try:
            await process.observations(receive)
        finally:
            self._openface.pop(job_id, None)
            try:
                await process.stop()
            finally:
                await self._release_process(job_id, process)
        if process.process.returncode != 0:
            error = error or "mirror_worker_failed"
        return result, error

    async def _release_process(self, job_id: str, process: MirrorProcess) -> None:
        """Release only this drained owner, after private request cleanup ends."""
        if (
            process.process.returncode is None
            or self._processes.get(job_id) is not process
        ):
            return
        await remove_mirror_request(self.requests / (job_id + ".json"), self.storage)
        if self._processes.get(job_id) is process:
            self._processes.pop(job_id, None)

    async def cancel(self, job_id: str) -> MirrorJob:
        """Record Stop before signalling; return only after actual worker drain."""
        return await self._stop(job_id, operator=True)

    async def _stop(self, job_id: str, *, operator: bool) -> MirrorJob:
        admission = self._admission
        if operator and admission is not None:
            # An operator Stop on any step of a standing-intake admission ends
            # it: the controller it stopped is not resumed afterwards.
            admission.aborted = True
        job, _ = self.journal.mirror_job(job_id)
        if job.state not in {"queued", "running", "cancelling"}:
            return self.job(job_id)
        operation = self._cancellations.get(job_id)
        if operation is None:
            self.journal.update_mirror_job(
                job.model_copy(
                    update={"state": "cancelling", "updated_at": int(time.time())}
                )
            )
            if job.kind == "run":
                self.journal.set_setting("mirror-running-intent", None)
                self.journal.set_setting("mirror-stopped", True)
                for control in self._openface_requests.values():
                    control.cancel()
            operation = asyncio.create_task(self._cancel(job_id))
            self._cancellations[job_id] = operation
            operation.add_done_callback(lambda _: self._cancellations.pop(job_id, None))
        return await self._await_control(operation)

    @staticmethod
    async def _await_control[T](operation: asyncio.Task[T]) -> T:
        interrupted = False
        while not operation.done():
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                interrupted = True
        result = operation.result()
        if interrupted:
            raise asyncio.CancelledError
        return result

    async def _cancel(self, job_id: str) -> MirrorJob:
        job, _ = self.journal.mirror_job(job_id)
        if job.state in {"queued", "running", "cancelling"}:
            self.journal.update_mirror_job(
                job.model_copy(
                    update={"state": "cancelling", "updated_at": int(time.time())}
                )
            )
            task = self._tasks.get(job_id)
            process = self._processes.get(job_id)
            if process is not None:
                await process.stop()
            elif task is not None:
                task.cancel()
            if task is not None:
                with suppress(asyncio.CancelledError):
                    try:
                        await asyncio.shield(task)
                    except subprocess.TimeoutExpired:
                        # A retained task can have failed an earlier drain.
                        # Its historical timeout is resolved only after this
                        # exact owned process has now successfully drained.
                        if process is None or process.process.returncode is None:
                            raise
                if task.done() and process is not None:
                    await self._release_process(job_id, process)
                if task.done() and job_id not in self._processes:
                    current, _ = self.journal.mirror_job(job_id)
                    if current.state == "cancelling":
                        self.journal.update_mirror_job(
                            current.model_copy(
                                update={
                                    "state": "cancelled",
                                    "activity": None,
                                    "error_code": None
                                    if current.error_code == "mirror_stop_incomplete"
                                    else current.error_code,
                                    "updated_at": int(time.time()),
                                }
                            )
                        )
                    self._tasks.pop(job_id, None)
        if job.kind == "run":
            # Signal/drain the role before disk work that can stall. The private
            # Core stop fence was committed before any signal and still blocks
            # restart when an unavailable disk cannot record its own pause.
            with suppress(ValueError, OSError):
                await self.storage.run(
                    lambda: self._ledger().update(
                        lambda state: state.model_copy(update={"paused": True})
                    )
                )
        return self.job(job_id)

    def offer_public_copy(self, copy_id: str, manifest_id: str) -> None:
        """Consider one newly kept public copy for standing intake, in the background.

        Called when a publish, receive or import completes. Nothing happens
        unless the saved policy shares every eligible copy, a resume controller
        runs under a valid grant, and the copy's signed terms are covered.

        Admission invariants (the persistent mirror's Stop rule from #134):

        1. Stop is a durable fence. Any operator Stop while an admission
           exists aborts it, and nothing the admission does afterwards starts
           sharing again: the abort, close and durable-Stop checks run after
           every await, and immediately before the resumed controller is
           submitted.
        2. The admission is registered before its first await, so a Stop that
           lands while the copy's terms are being read is seen.
        3. It never consents. It runs only under the existing exact grant and
           Core's matching approval, and the core keeps that grant only for a
           covered new selection with the policy unchanged. Nothing is retained
           or resumed while paused, left or stopped, or for a private, PMF,
           withheld, already selected or removed copy.
        4. Ownership lasts until the resumed controller is ready (it has
           restored running intent and unpaused the ledger) or has ended, so a
           queued offer is evaluated against active sharing, never against
           this admission's own transition.
        5. A failed automatic retain leaves the ledger's grant unchanged, and
           Core restores its unchanged approval, so the earlier sharing
           resumes. If the policy did change, the resume is refused and the
           mirror stays visibly stopped (paused, no restart permission) with
           the retain's error in history.
        6. Nothing replays: an admission interrupted by Core stopping leaves
           sharing stopped until the owner turns it on again.
        """
        if self._closed:
            return
        task = asyncio.create_task(self._offer(copy_id, manifest_id))
        self._offers.add(task)
        task.add_done_callback(self._offers.discard)
        task.add_done_callback(self._observe_task)

    async def _offer(self, copy_id: str, manifest_id: str) -> None:
        async with self._admission_lock:
            if self._closed:
                return
            admission = _Admission()
            self._admission = admission
            try:
                controller = await self._admissible(copy_id, manifest_id, admission)
                if controller is not None:
                    await self._admit(controller, copy_id, manifest_id, admission)
            except (ValueError, OSError):
                # An unavailable mirror or copy is left for the owner's own
                # "Change what's shared"; standing intake never retries alone.
                return
            finally:
                self._admission = None

    def _halted(self, admission: _Admission) -> bool:
        """Whether an operator Stop or Core close ended this admission."""
        return admission.aborted or self._closed

    def _sharing(self, admission: _Admission, controller: str) -> bool:
        """Whether the exact resume controller still shares, by the durable fence."""
        if self._halted(admission) or self.journal.setting("mirror-stopped") is True:
            return False
        intent = self.journal.setting("mirror-running-intent")
        if (
            not isinstance(intent, dict)
            or cast(dict[str, JsonValue], intent).get("job_id") != controller
            or controller not in self._tasks
            or controller in self._cancellations
        ):
            return False
        job, decision = self.journal.mirror_job(controller)
        return (
            job.kind == "run"
            and decision.mode == "resume"
            and job.state in {"queued", "running"}
        )

    async def _admissible(
        self, copy_id: str, manifest_id: str, admission: _Admission
    ) -> str | None:
        """The running resume controller to admit beside, or None to leave it."""
        if self._enrollment() is None:
            return None
        state = await self.storage.run(lambda: self._ledger().read())
        intake = state.intake
        approved = self.journal.setting("mirror-approved-resume")
        intent = self.journal.setting("mirror-running-intent")
        if (
            intake is None
            or intake.share != "eligible"
            or manifest_id in intake.withheld
            # Already selected, including a removed copy: returning a removed
            # copy is a separate explicit re-intake, never automatic.
            or manifest_id in state.models
            or state.paused
            or state.left
            or not restart_allowed(state)
            or state.restart is None
            or approved
            != {"policy_id": policy_id(state), "expires": state.restart.expires}
            or not isinstance(intent, dict)
        ):
            return None
        controller = cast(dict[str, JsonValue], intent).get("job_id")
        if not isinstance(controller, str) or not self._sharing(admission, controller):
            return None
        # Review the copy's own signed terms under its accepted keys. A private
        # copy, a PMF copy or a changed archive refuses here and is left alone.
        async with self.source(copy_id, manifest_id) as source:
            licences = [terms.license_id for terms in source.terms]
        if licence_status(licences, intake.licenses) != "eligible":
            return None
        # A Stop during the review is a durable fence: never act past it.
        return controller if self._sharing(admission, controller) else None

    async def _admit(
        self,
        controller: str,
        copy_id: str,
        manifest_id: str,
        admission: _Admission,
    ) -> None:
        """Stop the controller, retain the covered copy, resume with no new grant."""
        admission.current = controller
        await self._stop(controller, operator=False)
        if self._halted(admission):
            return
        current = await self.storage.run(lambda: self._ledger().read())
        if self._halted(admission):
            return
        retain = await self._start(
            MirrorRequest(
                owner_id="core-intake",
                operation_id=uuid.uuid4().hex,
                kind="retain",
                policy_id=policy_id(current),
                copy_id=copy_id,
                manifest_id=manifest_id,
                confirm_redistribution=True,
            ),
            internal=True,
            intake=True,
        )
        admission.current = retain.job_id
        await self._settled(retain.job_id)
        # Resume even when the retain failed: the controller was stopped only
        # to admit, and a failed retain restores Core's unchanged approval.
        # A policy the retain changed refuses the resume (fail closed).
        await self._resume_admission(admission, "core-intake")

    async def _resume_admission(self, admission: _Admission, owner: str) -> None:
        """Resume only with the exact approved policy and before any operator Stop."""
        if self._halted(admission):
            return
        current = await self.storage.run(lambda: self._ledger().read())
        if self._halted(admission):
            return
        # No await from here until the controller is submitted.
        resumed = await self._start(
            MirrorRequest(
                owner_id=owner,
                operation_id=uuid.uuid4().hex,
                kind="run",
                policy_id=policy_id(current),
                mode="resume",
                public_participation=True,
            ),
            internal=True,
        )
        admission.current = resumed.job_id
        await self._ready(resumed.job_id, admission)

    async def _ready(self, job_id: str, admission: _Admission) -> None:
        """Hold the admission until the resumed controller shares or has ended."""
        while not self._halted(admission):
            job = self.job(job_id)
            if job.state not in {"queued", "running"} or (
                job.activity is not None and job.activity.running
            ):
                return
            await asyncio.sleep(0.05)

    async def _settled(self, job_id: str) -> MirrorJob:
        while True:
            job = self.job(job_id)
            if job.state not in {"queued", "running", "cancelling"}:
                return job
            await asyncio.sleep(0.05)

    async def check_address(self) -> MirrorAddressCheck:
        """Best effort: fetch the configured public address's peers document.

        The request goes from this host to the owner's own address and to no
        other service. Success shows the address answers from here; it cannot
        prove people outside this network can reach it. Nothing is announced,
        saved or started.
        """
        value = self.journal.setting("mirror-configuration")
        saved = (
            MirrorConfiguration.model_validate_json(safe_json(value))
            if value is not None
            else None
        )
        url = saved.public_url if saved is not None else None
        if url is None:
            raise PreservationHostError("mirror_address_required")
        key = self.path / KEY_FILE
        async with self._address_lock:
            previous = self._address_work
            if previous is not None and not previous.done():
                # An earlier check still owns a resolver call past its deadline.
                raise PreservationHostError("address_check_busy")
            deadline = time.monotonic() + ADDRESS_CHECK_POLICY.deadline_seconds
            work = asyncio.ensure_future(
                asyncio.to_thread(check_address, url, key, deadline)
            )
            self._address_work = work
            try:
                # The worker bounds every connect and read by the remaining
                # time; this bounds name resolution too. A resolver still
                # running afterwards stays owned until it returns.
                return await asyncio.wait_for(
                    asyncio.shield(work),
                    timeout=ADDRESS_CHECK_POLICY.deadline_seconds + 1,
                )
            except TimeoutError:
                return MirrorAddressCheck(address=url, outcome="too_slow")

    async def resume_at_startup(self) -> MirrorJob | None:
        """Called only by explicit store startup; never from construction or GET."""
        if self._restored or self._closed:
            return None
        self._restored = True
        intent = self.journal.setting("mirror-running-intent")
        if (
            not isinstance(intent, dict)
            or self.journal.setting("mirror-stopped") is True
        ):
            return None
        state = await self.storage.run(lambda: self._ledger().read())
        if (
            not restart_allowed(state)
            or intent.get("policy_id") != policy_id(state)
            or state.restart is None
            or intent.get("expires") != state.restart.expires
        ):
            return None
        # A prior EOF-fenced worker may still be draining after its parent died.
        # Bound the handover and never run beside an unowned controller.
        deadline = time.monotonic() + 20
        while await self.storage.run(lambda: self._ledger().running()):
            if time.monotonic() >= deadline:
                raise PreservationHostError("previous_mirror_still_draining")
            await asyncio.sleep(0.1)
        return await self.start(
            MirrorRequest(
                owner_id="core-restart",
                operation_id=uuid.uuid4().hex,
                kind="run",
                policy_id=policy_id(state),
                mode="resume",
                public_participation=True,
            )
        )

    async def close(self) -> None:
        """Drain owned work while preserving only previously approved restart intent."""
        self._closed = True
        for control in self._openface_requests.values():
            control.cancel()
        if self._closing is None or (
            self._closing.done()
            and (self._closing.cancelled() or self._closing.exception() is not None)
        ):
            self._closing = asyncio.create_task(self._close())
        await self._await_control(self._closing)

    async def _close(self) -> None:
        downloads = tuple(self._downloads)
        for task in downloads:
            task.cancel()
        # A pending standing-intake offer never outlives Core. Signal it now
        # but await it only after every worker withdrawal has started: an
        # offer stalled in filesystem work must not keep public sharing up.
        offers = tuple(self._offers)
        for offer in offers:
            offer.cancel()
        tasks = tuple(self._tasks.values())

        async def withdraw(job_id: str, task: asyncio.Task[None]) -> None:
            job, _ = self.journal.mirror_job(job_id)
            if job.state in {"queued", "running"}:
                self.journal.update_mirror_job(
                    job.model_copy(
                        update={"state": "cancelling", "updated_at": int(time.time())}
                    )
                )
            process = self._processes.get(job_id)
            if process is not None:
                await process.stop()
            else:
                task.cancel()

        # A preparation may precede its controller. Start every withdrawal
        # before awaiting any drain, and do not cancel siblings on failure.
        withdrawals = asyncio.gather(
            *(withdraw(job_id, task) for job_id, task in tuple(self._tasks.items())),
            return_exceptions=True,
        )
        results = await withdrawals
        if self._openface_approvals:
            await asyncio.gather(
                *tuple(self._openface_approvals), return_exceptions=True
            )
        if offers:
            await asyncio.gather(*offers, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        # Unrelated cancelled model work can still own stalled filesystem
        # cleanup. Stop actual public controllers before waiting for that work.
        if self._cancellations:
            await asyncio.gather(*tuple(self._cancellations.values()))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if downloads:
            await asyncio.gather(*downloads, return_exceptions=True)
        if self._address_work is not None:
            # A best-effort check's resolver call is bounded by the OS; it is
            # drained, never abandoned, before Core reports closed.
            await asyncio.gather(self._address_work, return_exceptions=True)
        if self._kit_removals:
            await asyncio.gather(
                *tuple(self._kit_removals.values()), return_exceptions=True
            )
        for job_id, task in tuple(self._tasks.items()):
            if task.done() and (process := self._processes.get(job_id)) is not None:
                await self._release_process(job_id, process)
            if task.done() and job_id not in self._processes:
                current, _ = self.journal.mirror_job(job_id)
                if current.state in {"queued", "running", "cancelling"}:
                    self.journal.update_mirror_job(
                        current.model_copy(
                            update={
                                "state": "interrupted",
                                "activity": None,
                                "error_code": "core_stopped",
                                "updated_at": int(time.time()),
                            }
                        )
                    )
                self._tasks.pop(job_id, None)
        if self._processes:
            raise PreservationHostError("mirror_stop_incomplete")


def peers_outcome(data: bytes, key: Path) -> AddressOutcome:
    """Whether a fetched peers document carries this mirror's own signed card."""
    if len(data) > MAX_PEERS_BYTES:
        return "not_a_mirror"
    try:
        document = PeersDocument.model_validate_json(data)
    except ValueError:
        return "not_a_mirror"
    if document.self_card is None:
        return "no_card"
    try:
        card = verify_card(encode_record(document.self_card))
    except ValueError:
        return "no_card"
    try:
        # Read only; a check never creates this mirror's card key.
        own = public_record(load_key(key, None))
    except (OSError, ValueError):
        return "other_mirror"
    return "this_mirror" if card.mirror_key == own else "other_mirror"


def _usage(state: MirrorState, now: datetime | None = None) -> MirrorUsage:
    """Counted volume for the current UTC day and month, from one clock reading.

    The ledger rolls its counters over only when it next reserves a transfer,
    so a stopped mirror still holds an earlier period's totals. A read projects
    zero for an expired period and never writes the ledger.
    """
    moment = now or datetime.now(UTC)
    today = moment.strftime("%Y-%m-%d") == state.day
    month = moment.strftime("%Y-%m") == state.month
    return MirrorUsage(
        uploaded_today_bytes=state.egress_day_used if today else 0,
        uploaded_month_bytes=state.egress_month_used if month else 0,
        received_today_bytes=state.ingress_used if today else 0,
    )


class _DeadlineConnection(PinnedConnection):
    """The core's pinned connection, with every attempt inside one deadline."""

    def __init__(self, host: str, port: int, *, tls: bool, deadline: float) -> None:
        super().__init__(host, port, ADDRESS_CHECK_POLICY, tls=tls)
        self._deadline = deadline
        self.transport: socket.socket | None = None
        self._lock = threading.Lock()
        self._expired = False

    def expire(self) -> None:
        """At the deadline: interrupt any blocked read so the worker returns."""
        with self._lock:
            self._expired = True
            transport = self.transport
        if transport is not None:
            with suppress(OSError):
                transport.shutdown(socket.SHUT_RDWR)

    def expired(self) -> bool:
        """Whether the deadline interrupted this check."""
        with self._lock:
            return self._expired

    def remaining(self) -> float:
        """Seconds left for the whole check; refuse once none remain."""
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("address check deadline exceeded")
        return min(ADDRESS_CHECK_POLICY.timeout, left)

    def connect(self) -> None:
        """Resolve once and try permitted addresses, each within the time left."""
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        last_error: OSError | None = None
        for family, kind, protocol, _name, address in addresses:
            host = str(address[0]).split("%", 1)[0]
            ip = ipaddress.ip_address(host)
            if ip.is_multicast or ip.is_unspecified or ip.is_reserved:
                continue
            if not ip.is_global:
                continue
            connection = socket.socket(family, kind, protocol)
            connection.settimeout(self.remaining())
            try:
                connection.connect(address)
                if self._tls:
                    context = ssl.create_default_context()
                    context.minimum_version = ssl.TLSVersion.TLSv1_2
                    self.sock = context.wrap_socket(
                        connection, server_hostname=self.host
                    )
                else:
                    self.sock = connection
                # Kept after http.client detaches ``sock`` for a
                # close-delimited response, so the deadline still applies.
                with self._lock:
                    self.transport = self.sock
                    expired = self._expired
                if expired:
                    raise TimeoutError("address check deadline exceeded")
                return
            except OSError as error:
                connection.close()
                if (
                    isinstance(error, TimeoutError)
                    and self._deadline <= time.monotonic()
                ):
                    raise
                last_error = error
        raise PreservationError("no permitted reachable address for mirror") from (
            last_error
        )


def check_address(url: str, key: Path, deadline: float) -> MirrorAddressCheck:
    """Fetch one address's peers document within ``deadline`` (monotonic seconds).

    Same outcomes and limits as the desktop community "Check address": plain
    HTTP allowed, no redirects, proxies or credentials, private addresses never
    contacted. Every connect and read uses only the time that remains, and a
    timer interrupts the owned socket at the deadline, so a response that
    trickles its headers or body, or detaches from the connection when it is
    close-delimited, still ends on time.
    """
    outcome: AddressOutcome
    status: int | None = None
    parsed = urlsplit(url)
    connection: _DeadlineConnection | None = None
    timer: threading.Timer | None = None
    try:
        if parsed.hostname is None or parsed.hostname.rstrip(".").lower().endswith(
            (".i2p", ".i2p.alt", ".onion")
        ):
            raise PreservationError("private-network names need their own transport")
        connection = _DeadlineConnection(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            tls=parsed.scheme == "https",
            deadline=deadline,
        )
        timer = threading.Timer(
            max(0.0, deadline - time.monotonic()), connection.expire
        )
        timer.daemon = True
        timer.start()
        connection.request(
            "GET",
            parsed.path.rstrip("/") + "/" + PEERS_PATH,
            headers={"Accept-Encoding": "identity", "User-Agent": "skulk-core"},
        )
        if connection.transport is not None:
            connection.transport.settimeout(connection.remaining())
        received = connection.getresponse()
        if received.status != 200:
            raise MirrorHTTPError(received.status)
        data = b""
        while len(data) <= MAX_PEERS_BYTES:
            if connection.transport is not None:
                connection.transport.settimeout(connection.remaining())
            chunk = received.read1(min(65536, MAX_PEERS_BYTES + 1 - len(data)))
            if not chunk:
                break
            data += chunk
    except TimeoutError:
        outcome = "too_slow"
    except MirrorHTTPError as failure:
        outcome, status = "http_error", failure.status_code
    except PreservationError as failure:
        # Every resolved address was private, so none was even tried.
        private = (
            "no permitted reachable address" in str(failure)
            and failure.__cause__ is None
        )
        outcome = "private_address" if private else "unreachable"
    except (OSError, http.client.HTTPException):
        outcome = "unreachable"
    else:
        outcome = peers_outcome(data, key)
    finally:
        if timer is not None:
            timer.cancel()
        if connection is not None:
            connection.close()
            if connection.transport is not None:
                connection.transport.close()
    if connection is not None and connection.expired() and outcome != "this_mirror":
        # Interrupted at the deadline: whatever the read raised, it was slow.
        outcome, status = "too_slow", None
    return MirrorAddressCheck(address=url, outcome=outcome, http_status=status)
