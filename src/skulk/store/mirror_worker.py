"""Fixed persistent-mirror worker; parent EOF drains owned sharing and byte work."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Literal, final

from foxlight_model_preservation.mirror import (
    configure_intake,
    model_action,
    run_mirror,
    withhold,
)
from foxlight_model_preservation.mirror_announce import remove_peers
from foxlight_model_preservation.mirror_intake import retain_local
from foxlight_model_preservation.mirror_models import (
    AnnouncePolicy,
    MirrorObservation,
    SourceGrant,
    Terms,
    at_least,
)
from foxlight_model_preservation.mirror_native import configure
from foxlight_model_preservation.mirror_prune import prune
from foxlight_model_preservation.mirror_recovery import (
    export_selection_kit,
    recover_selection,
)
from foxlight_model_preservation.mirror_state import (
    MirrorLedger,
    grant_restart,
    policy_id,
)
from foxlight_model_preservation.models import TrustProfile
from foxlight_model_preservation.openface_sharing import withdraw_all
from foxlight_model_preservation.operations import (
    OperationControl,
    Progress,
    failure_code,
)
from foxlight_model_preservation.peer_runtime import serve_peer
from pydantic import BaseModel, ConfigDict, Field

from skulk.store.mirror_contracts import MirrorActivity, MirrorRequest
from skulk.store.mirror_kits import KIT_FILENAME, KitSeal, seal_kit
from skulk.store.mirror_openface import OpenFaceObservation
from skulk.store.preservation_journal import PreservationHostError


@final
class MirrorRetainSource(BaseModel):
    """Core-authored accepted public source, pinned before spawning this worker."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    descriptor: int = Field(
        ge=0, description="Inherited public archive directory descriptor."
    )
    device: int = Field(ge=0, description="Expected source filesystem device.")
    inode: int = Field(ge=0, description="Expected source directory inode.")
    trust: TrustProfile = Field(
        description="Previously accepted copy verification keys, not registry authority."
    )
    terms: tuple[Terms, ...] = Field(
        min_length=1,
        max_length=100,
        description="Exact every-member terms reviewed by the operator.",
    )


@final
class MirrorNativeRuntime(BaseModel):
    """Selected Core runtime and routing policy; no browser chooses executable code."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    binary: str = Field(description="Core-selected qualified Kubo executable.")
    sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
        description="Pinned actual runtime bytes, rechecked before use.",
    )
    bootstrap: tuple[str, ...] = Field(
        max_length=8, description="Separately reviewed numeric bootstrap contacts."
    )
    allow_private: bool = Field(description="Separate private peer address permission.")


@final
class MirrorKitTarget(BaseModel):
    """Known private output descriptor inherited only for kit preparation."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    descriptor: int = Field(
        ge=0, description="Inherited enrolled private job directory."
    )
    device: int = Field(ge=0, description="Expected output filesystem device.")
    inode: int = Field(ge=0, description="Expected output directory inode.")


@final
class MirrorWorkerRequest(BaseModel):
    """Protected known-worker request; paths/descriptors never enter browser controls."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    worker_family: Literal["preservation-mirror"] = "preservation-mirror"
    mirror_path: Path = Field(description="Fixed Core-owned mirror directory.")
    mirror_identity: tuple[int, int] | None = Field(
        default=None,
        description="Enrolled root identity, absent only during initial offline setup.",
    )
    decision: MirrorRequest = Field(description="Immutable original operator decision.")
    source: MirrorRetainSource | None = Field(
        default=None, description="Accepted pinned source for one retain operation."
    )
    runtime: MirrorNativeRuntime | None = Field(
        default=None,
        description="Explicitly selected native runtime for configuration only.",
    )
    kit_target: MirrorKitTarget | None = Field(
        default=None,
        description="Core-enrolled kit output; no caller path or filename.",
    )


@final
class MirrorWorkerEvent(BaseModel):
    """Bounded owned observations; internal root identities are not public responses."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    event: Literal["ready", "activity", "progress", "result", "error"]
    activity: MirrorActivity | None = None
    openface: OpenFaceObservation | None = None
    policy_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    mirror_identity: tuple[int, int] | None = None
    manifest_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    error_code: str | None = Field(default=None, max_length=80)
    bytes_hashed: int = Field(default=0, ge=0)
    bytes_copied: int = Field(default=0, ge=0)
    bytes_received: int = Field(default=0, ge=0)
    kit_seal: KitSeal | None = Field(
        default=None,
        description="Internal complete-byte artifact seal, never a model trust grant.",
    )


def _emit(event: MirrorWorkerEvent) -> None:
    encoded = event.model_dump_json(exclude_none=True)
    if len(encoded.encode()) > 16384:
        raise ValueError("mirror observation exceeds bound")
    print(encoded, flush=True)


class _ExpectedMirrorLedger(MirrorLedger):
    """Check the reviewed policy inside the standalone controller's owner lock."""

    def __init__(self, path: Path, expected_policy: str | None):
        super().__init__(path)
        self._expected_policy = expected_policy

    @contextmanager
    def service_lock(self) -> Generator[None]:
        with super().service_lock():
            if (
                self._expected_policy is not None
                and policy_id(self.read()) != self._expected_policy
            ):
                raise ValueError("mirror policy changed")
            yield


def _ledger(request: MirrorWorkerRequest) -> MirrorLedger:
    decision = request.decision
    configuration = decision.configuration
    if request.mirror_identity is None and decision.kind != "configure":
        raise ValueError("mirror enrollment required")
    if request.mirror_identity is not None and decision.policy_id is None:
        raise ValueError("review current mirror policy before changes")
    if not request.mirror_path.exists():
        if configuration is None or request.mirror_identity is not None:
            raise ValueError("mirror directory unavailable")
        MirrorLedger.initialize(
            request.mirror_path,
            name=configuration.name,
            disk_bytes=configuration.disk_bytes,
            ingress_daily=configuration.ingress_daily,
            egress_daily=configuration.egress_daily,
            egress_monthly=configuration.egress_monthly,
            port=configuration.port,
        )
    ledger = _ExpectedMirrorLedger(request.mirror_path, decision.policy_id)
    state = ledger.read()
    if decision.policy_id is not None and policy_id(state) != decision.policy_id:
        raise ValueError("mirror policy changed")
    if request.mirror_identity is not None:
        if state.identity["."] != request.mirror_identity:
            raise ValueError("mirror directory identity changed")
    elif state.models or state.sources or state.restart is not None:
        # A crash before initial enrollment may leave only offline configuration.
        # Never adopt unknown model/source authority or standing grants.
        raise ValueError("unselected mirror contains authority")
    return ledger


def _configure(request: MirrorWorkerRequest, ledger: MirrorLedger) -> None:
    configuration = request.decision.configuration
    if configuration is None:
        raise ValueError("configuration required")
    if configuration.ipfs and request.runtime is None:
        raise ValueError("qualified peer runtime required")
    # The ledger announces only a configuration whose disclosure was recorded
    # with it. Without one the address is saved in Core's configuration but no
    # card, DHT announcement or relay publication happens.
    announce = (
        AnnouncePolicy(
            public_url=configuration.public_url,
            dht=configuration.announce_dht,
            nostr=configuration.publish_nostr,
        )
        if configuration.public_url is not None and configuration.announces()
        else None
    )
    with ledger.service_lock():
        # Reconfiguration replaces the reviewed resource and transport policy.
        # A future archive grant must never revive a dormant OpenFace offer.
        if ledger.read().openface:
            withdraw_all(ledger)
        ledger.update(
            lambda state: state.model_copy(
                update={
                    # Never lower a newer profile (v5 sources, v6 no-cap or
                    # intake); the ledger raises itself to v6 when needed.
                    "schema_version": at_least(
                        state.schema_version, "foxlight.mirror-state.v4"
                    ),
                    "name": configuration.name,
                    "disk_bytes": configuration.disk_bytes,
                    "ingress_daily": configuration.ingress_daily,
                    "egress_daily": configuration.egress_daily,
                    "egress_monthly": configuration.egress_monthly,
                    "bind": "0.0.0.0"
                    if configuration.exposure == "network"
                    else "127.0.0.1",  # noqa: S104
                    "port": configuration.port,
                    "http_enabled": configuration.http,
                    "announce": announce,
                    "follow_withdrawals": configuration.follow_withdrawals,
                    "paused": True,
                    "restart": None,
                }
            )
        )
    if announce is None:
        # Withdraw any earlier signed card; it lapses rather than lingering.
        remove_peers(MirrorLedger(request.mirror_path))
    # Native configuration retains its independently enrolled caches. Use the
    # normal ledger after our intentional policy change; any partial failure
    # leaves the role paused with no standing grant, never serving old choices.
    runtime = request.runtime if configuration.ipfs else None
    configure(
        MirrorLedger(request.mirror_path),
        ipfs_binary=runtime.binary if runtime else None,
        ipfs_sha256=runtime.sha256 if runtime else None,
        bootstrap=runtime.bootstrap if runtime else (),
        allow_private_peers=runtime.allow_private if runtime else False,
        torrent=configuration.torrent,
        max_active=configuration.max_active,
        session_seconds=configuration.session_seconds,
        session_bytes=configuration.session_bytes,
        upload_rate=configuration.upload_rate,
    )


def run_mirror_worker(request: MirrorWorkerRequest) -> int:
    """Execute one Core decision, preserving evidence and draining on Stop/EOF."""

    def progress(value: Progress) -> None:
        _emit(
            MirrorWorkerEvent(
                event="progress",
                bytes_hashed=value.bytes_hashed,
                bytes_copied=value.bytes_copied,
                bytes_received=value.bytes_received,
            )
        )

    control = OperationControl(progress, interval_seconds=0.25)

    def commands() -> None:
        while line := sys.stdin.readline(1025):
            if line == "cancel\n" or len(line) > 1024:
                break
        control.cancel()

    threading.Thread(target=commands, daemon=True).start()
    try:
        control.checkpoint()
        ledger = _ledger(request)
        decision = request.decision
        kit_seal = None
        if decision.kind == "configure":
            _configure(request, ledger)
        elif decision.kind == "retain":
            source = request.source
            if source is None or decision.manifest_id is None:
                raise ValueError("accepted public source required")
            info = os.fstat(source.descriptor)
            if (info.st_dev, info.st_ino) != (source.device, source.inode):
                raise ValueError("public archive identity changed")
            os.fchdir(source.descriptor)
            retain_local(
                ledger,
                Path("."),
                decision.manifest_id,
                SourceGrant(
                    trust=source.trust, terms=source.terms, max_bytes=2**53 - 1
                ),
                control=control,
                confirm_reintake=decision.confirm_reintake,
            )
        elif decision.kind == "prepare_kit":
            target = request.kit_target
            if target is None or decision.manifest_id is None:
                raise ValueError("enrolled kit target and exact manifest required")
            info = os.fstat(target.descriptor)
            if (info.st_dev, info.st_ino) != (target.device, target.inode):
                raise ValueError("kit directory identity changed")
            os.fchdir(target.descriptor)
            copying = control.fork()
            export_selection_kit(
                ledger, decision.manifest_id, Path(KIT_FILENAME), control=copying
            )
            # Root export has committed only its own child control. The outer
            # preparation remains cancellable until the complete-byte seal is
            # finished; a valid but unsealed kit stays private and unready.
            control.advance(
                hashed=copying.progress.bytes_hashed,
                copied=copying.progress.bytes_copied,
            )
            kit_seal = seal_kit(target.descriptor, decision.manifest_id, control)
            control.checkpoint()
            control.mark_committed()
        elif decision.kind == "recover":
            if decision.manifest_id is None:
                raise ValueError("exact selected manifest required for recovery")
            recover_selection(ledger, decision.manifest_id, control=control)
        elif decision.kind == "run":
            with ledger.service_lock():
                # A manual run has its own lifetime, independent of the
                # standing grant the OpenFace review was bound to.
                if decision.mode == "finite" and ledger.read().openface:
                    withdraw_all(ledger)
                ledger.update(lambda state: state.model_copy(update={"paused": False}))

            def prepared(port: int | None) -> None:
                _emit(
                    MirrorWorkerEvent(
                        event="ready",
                        activity=MirrorActivity(
                            running=True, http_port=port, native_workers=0
                        ),
                    )
                )

            latest: OpenFaceObservation | None = None

            def observe_openface(ready: frozenset[str], paused: bool) -> None:
                nonlocal latest
                latest = OpenFaceObservation(
                    ready=tuple(sorted(ready)),
                    paused=paused,
                    previous_ns=latest.observed_ns if latest else 0,
                    observed_ns=time.monotonic_ns(),
                )

            def observe(value: MirrorObservation) -> None:
                _emit(
                    MirrorWorkerEvent(
                        event="activity",
                        openface=latest if value.running else None,
                        activity=MirrorActivity.model_validate_json(
                            value.model_dump_json()
                        ),
                    )
                )

            run_mirror(
                ledger,
                public=decision.mode == "finite",
                resume=decision.mode == "resume",
                seconds=decision.seconds,
                control=control,
                prepared=prepared,
                observe=observe,
                observe_openface=observe_openface,
                # The fixed outer source/frozen worker already owns a group
                # and an EOF fence. Keep native daemons in that same group;
                # a second Python supervisor would detach and require -m.
                native_peer_runner=serve_peer,
            )
        elif decision.kind == "grant_resume":
            if decision.resume_expires is None:
                raise ValueError("standing expiry required")
            with ledger.service_lock():
                # Reject invalid extensions before narrowing any existing grant.
                now = int(time.time())
                if not now < decision.resume_expires <= now + 366 * 86400:
                    raise ValueError("invalid standing expiry")
                prior = ledger.read()
                if prior.openface and (
                    prior.restart is None
                    or prior.restart.policy_id != policy_id(prior)
                    or decision.resume_expires > prior.restart.expires
                ):
                    withdraw_all(ledger)
                grant_restart(ledger, decision.resume_expires)
        elif decision.kind == "revoke_resume":
            with ledger.service_lock():
                if ledger.read().openface:
                    withdraw_all(ledger)
                ledger.update(lambda state: state.model_copy(update={"restart": None}))
        elif decision.kind == "intake":
            # The core refuses beside a running controller (service lock) and
            # clears the restart grant on any effective change; a change only
            # to the withheld list keeps it and blocks/unblocks those copies.
            configure_intake(
                ledger, decision.intake.core() if decision.intake else None
            )
        elif decision.kind == "model":
            if decision.manifest_id is None or decision.action is None:
                raise ValueError("model action required")
            if decision.action in {"withhold", "release"}:
                # Narrowing only: never changes what the grant covers, and keeps
                # standing intake from re-admitting the copy while withheld.
                withhold(
                    ledger,
                    decision.manifest_id,
                    withheld=decision.action == "withhold",
                )
            else:
                model_action(ledger, decision.manifest_id, decision.action)
        else:
            if decision.manifest_id is None or decision.confirm_delete_manifest is None:
                raise ValueError("exact deletion identity required")
            prune(ledger, decision.manifest_id, decision.confirm_delete_manifest)
        state = ledger.read()
        _emit(
            MirrorWorkerEvent(
                event="result",
                policy_id=policy_id(state),
                mirror_identity=state.identity["."],
                manifest_id=decision.manifest_id,
                kit_seal=kit_seal,
            )
        )
        return 0
    except (OSError, ValueError) as error:
        with suppress(BrokenPipeError, ConnectionResetError):
            _emit(
                MirrorWorkerEvent(
                    event="error",
                    error_code=error.code
                    if isinstance(error, PreservationHostError)
                    else failure_code(error),
                )
            )
        return 1
