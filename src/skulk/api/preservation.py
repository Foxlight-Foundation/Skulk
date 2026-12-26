"""Trusted-operator controls for the local authoritative preservation host."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from foxlight_model_preservation.handoffs import Handoff
from foxlight_model_preservation.invitations import Invitation
from foxlight_model_preservation.models import Manifest, TrustProfile
from pydantic import JsonValue

from skulk.api.discovery import install_discovery_routes
from skulk.api.mirrors import install_mirror_routes
from skulk.store.library_browse import LibraryBrowse
from skulk.store.preservation import RecoveryCompatibilityError
from skulk.store.preservation_contracts import (
    DefaultLocationRequest,
    FolderConfirmation,
    FolderReview,
    FolderReviewRequest,
    Handle,
    HandoffRequest,
    InvitationPreview,
    InvitationRequest,
    KitUploadRequest,
    KitUploadStatus,
    PreservationJob,
    PreservationLocation,
    PreservationPage,
    PreservationPlan,
    PreservationPlanRequest,
    PreservationStart,
    PublicationSource,
    PublicCopyReview,
    RecoveryCleanup,
    TemporaryWork,
)
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError
from skulk.store.preservation_pmf import PMFProfileUnavailableError
from skulk.store.preservation_uploads import KIT_CHUNK_BYTES
from skulk.store.sovereign_find import FindRequest

HostProvider = Callable[[], Awaitable[PreservationHost]]


def library_status_code(code: str, default: int) -> int:
    """Return the HTTP status for a refusal about where the Library lives.

    An operator can settle an unset or conflicting Library, so those are
    refusals. A holder that does not answer is unavailable.
    """
    if code in {"library_not_configured", "library_host_conflict"}:
        return 409
    return 503 if code == "library_host_unreachable" else default


def create_preservation_router(
    provider: HostProvider,
    authorize: Callable[[Request], None],
    browsing: Callable[[], LibraryBrowse | None] = lambda: None,
) -> APIRouter:
    """Mount bounded controls; private reads use the same operator gate as writes.

    Only explicit folder setup accepts a host path; copy controls accept opaque
    enrolled handles, never key paths or arbitrary commands. The provider binds
    the actual owner on the Library's computer; absence is an actionable
    refusal, never a fake empty library. While the cluster has no Library,
    ``browsing`` returns this node's search-only Find. No admin route is added to the unauthenticated store listener.
    """
    router = APIRouter(prefix="/preservation", tags=["Model Preservation"])

    async def host(request: Request) -> PreservationHost:
        authorize(request)
        try:
            return await provider()
        except PreservationHostError as error:
            raise HTTPException(
                status_code=library_status_code(error.code, 503), detail=error.code
            ) from error

    def searching(request: Request) -> LibraryBrowse | None:
        authorize(request)
        return browsing()

    def refusal(error: Exception) -> HTTPException:
        code = (
            error.code
            if isinstance(error, PreservationHostError)
            else "unsupported_pmf_profile"
            if isinstance(error, PMFProfileUnavailableError)
            else "unsupported_model_card"
            if isinstance(error, RecoveryCompatibilityError)
            else "storage_unavailable"
            if isinstance(error, OSError)
            else "invalid_or_unsafe"
        )
        return HTTPException(status_code=409, detail=code)

    @router.post(
        "/find",
        summary="Find and save exact Sovereign copies",
        description="Local operator only. Search permitted sources, review a private download, start that exact selection, or observe and cancel work. Plan returns the selected private Library location_id. Start requires a fresh review from the same owner at that location. Review again on storage_review_changed. Before a Library exists, searching and source choices work and plan answers library_not_configured. No arbitrary host paths, credentials or share controls.",
    )
    async def find(request: Request, control: FindRequest) -> dict[str, JsonValue]:
        browse = searching(request)
        try:
            if browse is not None:
                return await browse.request(control)
            return await (await host(request)).find.request(control)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/library",
        response_model=PreservationPage,
        summary="Read the local preservation library",
        description="Trusted operators receive a bounded page of installed selections, enrolled storage, retained copies and durable jobs. Optional installed-card details and exact-copy keyed copy_details expose bounded descriptive claims only; unavailable excerpts do not block recovery or change signed cards, receipts, registry trust or runtime permission. Reading never queues, replays or starts sharing. Use next_offset for another page; paths and key material are withheld.",
    )
    async def library(request: Request, offset: int = 0) -> PreservationPage:
        if searching(request) is not None:
            return PreservationPage(
                sovereign_find="sovereign.find.v1", library_state="unconfigured"
            )
        owner = await host(request)
        try:
            return await owner.page(offset)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/setup/device",
        response_model=PreservationLocation,
        summary="Enroll this device's private archive",
        description="An explicit operator action creates the built-in private archive and owner-only capture key. Repeated setup returns its enrolled identity without replacing keys or recreating disconnected storage.",
    )
    async def setup_device(request: Request) -> PreservationLocation:
        owner = await host(request)
        try:
            return await owner.setup_device()
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/setup/folder/review",
        response_model=FolderReview,
        summary="Review a dedicated local or mounted private archive",
        description="Trusted operators select an absolute folder on the Core host and a label. Inspect an empty private folder or one missing leaf below an existing mounted parent. Retain an expiring identity-bound review without creating archive bytes or keys. Paths stay in private setup state; missing mounts are never created.",
    )
    async def review_folder(
        request: Request, body: FolderReviewRequest
    ) -> FolderReview:
        owner = await host(request)
        try:
            return await owner.review_folder(body)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/setup/folder",
        response_model=PreservationLocation,
        summary="Confirm the exact private storage review",
        description="Explicitly confirm a live setup review. Recheck parent/root identity, create only its reviewed private leaf if needed, retain capture keys on Core and a public verification-key snapshot on the archive, then choose it for new copies. Known interrupted enrollment can be reviewed again; no model transfer, hosting or runtime admission starts.",
    )
    async def setup_folder(
        request: Request, body: FolderConfirmation
    ) -> PreservationLocation:
        owner = await host(request)
        try:
            return await owner.setup_folder(body)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/setup/default",
        response_model=PreservationLocation,
        summary="Choose private storage for new copies",
        description="Persist an available enrolled private location as the default for future reviews. Existing copies, plans and jobs retain their original location. Disconnected storage never silently falls back to another disk.",
    )
    async def default_location(
        request: Request, body: DefaultLocationRequest
    ) -> PreservationLocation:
        owner = await host(request)
        try:
            return await owner.default_location(body.location_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/setup/publisher",
        response_model=PreservationLocation,
        summary="Set up a separate public publishing identity",
        description="Explicitly create protected local publishing custody, separate from the private capture key and archive. Repeat setup observes the enrolled identity without replacing keys or disconnected storage. No listener, swarm, registry enrollment or model admission starts.",
    )
    async def setup_publisher(request: Request) -> PreservationLocation:
        owner = await host(request)
        try:
            return await owner.setup_publisher()
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/copies/{copy_id}/publication",
        response_model=PublicationSource,
        summary="Inspect public publication terms for a private kept copy",
        description="Authenticate source metadata and return every supported retained member, origin, size and existing terms/notice hints without reading weights or contacting a registry. Private capture bookkeeping is omitted. No redistribution rights, byte-completion or serving claim is made.",
    )
    async def publication_source(
        request: Request, copy_id: Handle
    ) -> PublicationSource:
        owner = await host(request)
        try:
            return await owner.publication_source(copy_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/public-copies/{copy_id}/review",
        response_model=PublicCopyReview,
        summary="Review every accepted public-copy member offline",
        description="Authenticate the exact enrolled public archive and, for supported PMF, its original signed source profile. Return every member's original terms, notice paths, declared file count and size in a bounded all-or-nothing response. No weights, model parsing, registry connection, network, trust enrollment, conversion, sharing or deletion occurs. Metadata review is not a fresh byte-completion check or redistribution permission.",
    )
    async def public_copy_review(
        request: Request, copy_id: Handle, response: Response
    ) -> PublicCopyReview:
        owner = await host(request)
        try:
            response.headers["Cache-Control"] = "no-store"
            return await owner.public_copy_review(copy_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/plans/{plan_id}/public-manifest",
        response_model=Manifest,
        summary="Download the exact proposed public manifest",
        description="Return authenticated-source-derived unsigned publication review JSON through the bounded metadata byte plane. Recheck its exact reviewed identity without reading weights. It includes only the public selection; no private paths, capture bookkeeping or signing key is returned. This is review metadata, not a complete or signed publication.",
    )
    async def public_manifest(request: Request, plan_id: Handle) -> Response:
        owner = await host(request)
        try:
            return Response(
                content=await owner.public_manifest(plan_id),
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{plan_id}.public-manifest.json"'
                },
            )
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/public-copies/{copy_id}/invitation",
        response_model=Invitation,
        summary="Export a portable public-copy invitation",
        description="Create bounded metadata containing the original signed public manifest, candidate public keys and explicitly supplied HTTP(S) mirror hints. Reject credentials, queries, fragments and local sources. No mirror is contacted or asserted reachable, no serving starts, and candidate keys grant no registry authority. The metadata file uses a separate response byte plane, not SDK controls.",
    )
    async def public_invitation(
        request: Request, copy_id: Handle, selection: InvitationRequest
    ) -> Response:
        owner = await host(request)
        try:
            return Response(
                content=await owner.public_invitation(copy_id, selection),
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{copy_id}.invitation.json"'
                },
            )
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/public-copies/{copy_id}/handoff",
        response_model=Handoff,
        summary="Export one portable model handoff file",
        description="Return the original signed public-copy reference with explicit HTTP hints or the exact retained output of its owned peer sharing job. Candidate keys remain candidates; contact hints grant no trust, private-network permission, code execution or serving. Stopped peer sessions remain exportable without restarting them. No network, reachability probe or deletion occurs.",
    )
    async def public_handoff(
        request: Request, copy_id: Handle, selection: HandoffRequest
    ) -> Response:
        owner = await host(request)
        try:
            return Response(
                content=await owner.public_handoff(copy_id, selection),
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{copy_id}.foxhandoff"',
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/kit-uploads/{upload_id}/invitation",
        response_model=InvitationPreview,
        summary="Inspect an uploaded invitation offline",
        description="Read a completed invitation-purpose metadata upload of at most 8 MiB. Verify candidate signatures and the complete declared public closure before any DNS or mirror request. Display candidate fingerprints and threshold without independently authenticating a publisher or granting registry/model/code authority.",
    )
    async def inspect_invitation(
        request: Request, upload_id: Handle
    ) -> InvitationPreview:
        owner = await host(request)
        try:
            return owner.inspect_invitation(upload_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/jobs/{job_id}/invitation",
        response_model=InvitationPreview,
        summary="Inspect a receive job's original invitation",
        description="Read retained bounded signed metadata without the original upload, registry or mirror. No download, key enrollment, restore or sharing starts. This permits explicit fresh review of an interrupted receive under its unchanged original policy and cumulative allowance. The read-only receiving field projects that original local transport/proxy and limits; it is not imported metadata or a renewed network grant.",
    )
    async def receive_invitation(request: Request, job_id: Handle) -> InvitationPreview:
        owner = await host(request)
        try:
            return owner.receive_invitation(job_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/jobs/{job_id}/resume",
        response_model=PreservationJob,
        summary="Explicitly resume a stopped receive under its retained allowance",
        description="Require a fresh resume plan, new idempotency identity, original workflow owner and exact-copy acceptance. Authenticate retained work custody and requeue only the same receive job, stage, trust, sources and finite policy. The original plan/operation identity remains on the returned job. Repeating this resume action only observes it; changed input refuses. Removed work needs a new explicit download. This never restarts serving, recovery or publication.",
    )
    async def resume_receive(
        request: Request, job_id: Handle, submission: PreservationStart
    ) -> PreservationJob:
        owner = await host(request)
        try:
            return await owner.resume_receive(job_id, submission)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/plans",
        response_model=PreservationPlan,
        summary="Review an exact preservation effect",
        description="Bind an expiring review to an installed generation, retained copy or completed kit upload. Supports Preserve, Check, recovery kit export, whole-closure recovery, public-bundle mirror import, bounded HTTP mirrors and opt-in BitTorrent. Public mirroring preserves opaque cards and grants no runtime trust. Serving requires separate public_participation consent; review never starts a listener. Recovery metadata is inspected before start; actual weights are verified by the owned worker before publication. No byte job starts at review.",
    )
    async def plan(
        request: Request, selection: PreservationPlanRequest
    ) -> PreservationPlan:
        owner = await host(request)
        try:
            async with asyncio.timeout(5):
                return await owner.plan(selection)
        except TimeoutError as error:
            raise HTTPException(
                status_code=409, detail="store_busy_try_again"
            ) from error
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/plans/{plan_id}",
        response_model=PreservationPlan,
        summary="Read one retained review plan",
        description="Return only the exact safe review summary. This does not refresh expiry, execute, or expose private paths/keys. A caller can bind its start input to the actual retained selection.",
    )
    async def read_plan(request: Request, plan_id: Handle) -> PreservationPlan:
        owner = await host(request)
        try:
            return owner.journal.plan(plan_id)[0]
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/jobs",
        response_model=PreservationJob,
        status_code=202,
        summary="Start an owned preservation job",
        description="Deliberately start an exact retained plan with a stable caller operation ID and explicit consent. Repeating the same request returns its original durable job; changed input refuses. Closing the page or capability does not cancel Core's owned work.",
    )
    async def start(request: Request, submission: PreservationStart) -> PreservationJob:
        owner = await host(request)
        try:
            return owner.start(submission)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/jobs/{job_id}",
        response_model=PreservationJob,
        summary="Observe one durable preservation job",
        description="Return the retained exact job and bounded receipt. A read never restarts interrupted work; the caller can explicitly review a Check plan for its expected outcome.",
    )
    async def observe(request: Request, job_id: Handle) -> PreservationJob:
        owner = await host(request)
        try:
            return owner.journal.job(job_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/jobs/{job_id}/cancel",
        response_model=PreservationJob,
        summary="Request an owned preservation stop",
        description="Persist cancellation intent and request cooperative stop. After a bounded grace period Core may terminate only its own byte worker. An already committed result can win; cancellation is confirmed only by observed worker completion. Retained verified copies are never deleted.",
    )
    async def cancel(request: Request, job_id: Handle) -> PreservationJob:
        owner = await host(request)
        try:
            return await owner.cancel(job_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/jobs/{job_id}/reclaim",
        response_model=RecoveryCleanup,
        summary="Reclaim stopped recovery temporary files",
        description="Explicitly inspect one stopped recovery job under the live store lease. Authenticate its known generation against the retained signed manifest and require a readable canonical index before removing unreferenced files. Indexed models, saved kits, cards and permissions remain intact. Interrupted cleanup is safely retryable; this never resumes or admits a model.",
    )
    async def reclaim(request: Request, job_id: Handle) -> RecoveryCleanup:
        owner = await host(request)
        try:
            return await owner.reclaim_recovery(job_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/jobs/{job_id}/temporary-files",
        response_model=TemporaryWork,
        summary="Inspect stopped sharing temporary files",
        description="Read bounded logical regular-file counts for one drained public import/HTTP/BitTorrent job. No cleanup or whole-archive scan occurs. Counts exclude retained public copies, model-store files, keys and torrent artifacts; incomplete counts are lower bounds, not guaranteed free space.",
    )
    async def inspect_temporary_files(
        request: Request, job_id: Handle
    ) -> TemporaryWork:
        owner = await host(request)
        try:
            return await owner.temporary_work(job_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/jobs/{job_id}/reclaim-work",
        response_model=TemporaryWork,
        summary="Clear stopped sharing temporary files",
        description="Explicitly remove only the exact stopped job's private temporary directory after inode/custody validation. Quarantine and a durable receipt permit retry after interrupted deletion. Refuses active work or changed identities; no model-store mutation, copy deletion, permission replay or network participation occurs.",
    )
    async def reclaim_temporary_files(
        request: Request, job_id: Handle
    ) -> TemporaryWork:
        owner = await host(request)
        try:
            return await owner.temporary_work(job_id, remove=True)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/kit-uploads",
        response_model=KitUploadStatus,
        summary="Reserve a purpose-bounded preservation upload",
        description="Trusted operators declare exact length and purpose: kit up to 8 TiB, invitation/publication up to 8 MiB, source bootstrap up to 256 KiB. Core checks bounded ingress slots and free space and returns an opaque resumable handle. This grants neither publisher trust nor model admission.",
    )
    async def create_upload(
        request: Request, selection: KitUploadRequest
    ) -> KitUploadStatus:
        owner = await host(request)
        try:
            async with owner.upload_lock:
                value = await asyncio.to_thread(
                    owner.uploads.create, selection.size_bytes, selection.purpose
                )
            return KitUploadStatus.model_validate(value)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/kit-uploads/{upload_id}",
        response_model=KitUploadStatus,
        summary="Observe a kit transfer offset",
        description="Read the flushed byte offset for explicit resume. A complete transfer is not a verified recovery; no byte worker starts.",
    )
    async def upload_status(request: Request, upload_id: Handle) -> KitUploadStatus:
        owner = await host(request)
        try:
            return KitUploadStatus.model_validate(owner.uploads.status(upload_id))
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.put(
        "/kit-uploads/{upload_id}",
        response_model=KitUploadStatus,
        summary="Transfer one recovery kit chunk",
        description="Append at most 4 MiB of application/octet-stream at the exact durable offset. Identical completed-chunk retries are safe. This separate byte plane never places weights in SDK JSON controls; signature/hash verification and consent are required by recovery.",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/octet-stream": {
                        "schema": {
                            "type": "string",
                            "format": "binary",
                            "maxLength": KIT_CHUNK_BYTES,
                        }
                    }
                },
            }
        },
    )
    async def upload_chunk(
        request: Request, upload_id: Handle, offset: int
    ) -> KitUploadStatus:
        owner = await host(request)
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(status_code=415, detail="binary_kit_chunk_required")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > KIT_CHUNK_BYTES:
                raise HTTPException(status_code=413, detail="kit_chunk_too_large")
            data.extend(chunk)
        try:
            async with owner.upload_lock:
                value = await asyncio.to_thread(
                    owner.uploads.append, upload_id, offset, bytes(data)
                )
            return KitUploadStatus.model_validate(value)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.delete(
        "/kit-uploads/{upload_id}",
        status_code=204,
        response_class=Response,
        summary="Remove an unused kit upload",
        description="Release ingress storage only when no queued/running recovery references the handle. Preserved copies and completed recovered models remain intact.",
    )
    async def remove_upload(request: Request, upload_id: Handle) -> Response:
        owner = await host(request)
        try:
            async with owner.upload_lock:
                for offset in range(0, 512, 16):
                    jobs = owner.journal.jobs(offset)
                    if not jobs:
                        break
                    if any(
                        job.state in {"queued", "running", "cancelling"}
                        and owner.journal.plan(job.plan_id)[0].upload_id == upload_id
                        for job in jobs
                    ):
                        raise PreservationHostError("kit_upload_in_use")
                owner.uploads.remove(upload_id)
            return Response(status_code=204)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/kits/{job_id}",
        response_class=FileResponse,
        summary="Download a completed recovery kit",
        description="Stream a completed Core-owned kit as a file, with ordinary HTTP range support. Save it on separate storage so it survives loss of this Core. No keys, arbitrary host paths or incomplete jobs can be selected.",
    )
    async def download_kit(request: Request, job_id: Handle) -> FileResponse:
        owner = await host(request)
        try:
            path = owner.kit_path(job_id)
            return FileResponse(
                path,
                media_type="application/octet-stream",
                filename="recovery-" + job_id + ".foxkit",
                headers={
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/torrents/{job_id}",
        response_class=FileResponse,
        summary="Download standard public torrent metadata",
        description="Trusted operators download the exact hash-checked metainfo from an explicitly started torrent job, including while it is serving. This route joins no swarm and exposes no private key or arbitrary path. It remains available after the session stops.",
    )
    async def download_torrent(request: Request, job_id: Handle) -> FileResponse:
        owner = await host(request)
        try:
            return FileResponse(
                owner.torrent_path(job_id),
                media_type="application/x-bittorrent",
                filename="model-" + job_id + ".torrent",
                headers={
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.get(
        "/public-copies/{copy_id}/trust",
        response_model=TrustProfile,
        summary="Download accepted public-copy verification keys",
        description="Return only the public verification profile accepted for this exact public copy. Recipients must independently authenticate its fingerprints and selected manifest ID. Self-signatures are not registry authority or a new redistribution grant. Reading starts no sharing or model admission.",
    )
    async def download_trust(request: Request, copy_id: Handle) -> TrustProfile:
        owner = await host(request)
        try:
            return owner.public_trust(copy_id)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    # Keep explicit references to the registered handlers for strict static tooling.
    _ = (
        find,
        library,
        setup_device,
        review_folder,
        setup_folder,
        default_location,
        setup_publisher,
        publication_source,
        public_copy_review,
        public_manifest,
        public_invitation,
        public_handoff,
        inspect_invitation,
        receive_invitation,
        resume_receive,
        plan,
        read_plan,
        start,
        observe,
        cancel,
        reclaim,
        inspect_temporary_files,
        reclaim_temporary_files,
        create_upload,
        upload_status,
        upload_chunk,
        remove_upload,
        download_kit,
        download_torrent,
        download_trust,
    )
    install_discovery_routes(router, host, refusal)
    install_mirror_routes(router, host, refusal)
    return router
