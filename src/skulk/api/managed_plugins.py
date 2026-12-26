# pyright: reportUnusedFunction=false
"""Explicitly scoped HTTP access to the independently supervised local manager."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Coroutine
from typing import Literal

import anyio
from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from skulk.api.operator_auth import (
    TailnetPeerVerifier,
    authorize_plugin_owner_request,
    authorize_plugin_request,
)
from skulk.extensions.installed_capabilities import (
    InstalledCapabilities,
    InstalledContract,
    read_installed_capabilities,
    read_installed_contract,
)
from skulk.extensions.loader import LoadedExtensions
from skulk.extensions.managed_services import (
    ManagedInstallation,
    ManagedInventory,
    ManagedServices,
    RuntimeUpdate,
)
from skulk.extensions.runtime_artifacts import (
    ProtocolUnsupportedError,
    protocol_refusal_sentence,
)
from skulk.extensions.runtime_attachment import (
    InstallationIdentifier,
    ProfileIdentifier,
)
from skulk.extensions.runtime_catalog import (
    BuiltinCatalogSelection,
    CatalogRefusedError,
    CatalogReview,
    CatalogSourceStatus,
    CatalogSourceUpdate,
    catalog_refusal_sentence,
)
from skulk.extensions.runtime_controller import LifecycleOperation, LifecycleRequest
from skulk.extensions.runtime_download import (
    InstallOperation,
    InstallRequest,
    ReleaseReview,
    SourceStatus,
    SourceUpdate,
)
from skulk.extensions.runtime_integrity import (
    RuntimePathTooLongError,
    path_refusal_sentence,
)
from skulk.extensions.runtime_manager import (
    CatalogInstall,
    CatalogInstallation,
    CatalogInstallRequest,
    CatalogRead,
    CatalogRegistration,
    CatalogRequest,
    CatalogStoreRequest,
    InstallationRequest,
    InstalledContractRequest,
    InstallRecoveryRequest,
    InstallSubmission,
    OperationRequest,
    ReleaseRequest,
    SourceRegistration,
    SubmitRequest,
)
from skulk.extensions.runtime_selection import RuntimeSelection
from skulk.extensions.service_autosetup import (
    PluginServiceStatus,
    ServiceSetupRunner,
)
from skulk.operator.pairing import OperatorPairingService
from skulk.operator.plugin_scopes import PluginScope

_FIRST_OBSERVATION_SECONDS = 15.0
"""How long the first service status read after a start waits for the manager.

Until the node's first manager observation, a manager still on the previous
Skulk build answers like a ready one; the observation measures this host's
build once (seconds on a large environment) and asks the manager to attach.
Past this, the read answers from what it has."""


class PurgedInstallation(BaseModel):
    """The installation an explicit purge removed from the inventory."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    plugin_id: InstallationIdentifier = Field(
        description="The installation that was removed."
    )
    purged: Literal[True] = Field(description="The retained state is gone.")


class ProtectedManagementRoute(APIRoute):
    """Keep write-only source credentials out of FastAPI validation error responses."""

    def get_route_handler(
        self,
    ) -> Callable[[Request], Coroutine[object, object, Response]]:
        """Preserve typed OpenAPI bodies while returning no rejected input values."""
        handler = super().get_route_handler()

        async def protected(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(
                    status_code=422, detail="invalid plugin management request"
                ) from None

        return protected


class RegistrationRequest(BaseModel):
    """Create only an empty local installation; no executable or service-path choice."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    plugin_id: InstallationIdentifier = Field(
        description="Stable managed plugin installation ID."
    )


class ManagedSelection(BaseModel):
    """Current local installation and desired signed runtime, separate from readiness."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    installation: ManagedInstallation = Field(
        description="Current bounded service observation."
    )
    selection: RuntimeSelection | None = Field(
        description="Desired generation, absent until selected."
    )


class InstallStatus(BaseModel):
    """Server-retained installation progress, separate from local activation."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    operation: InstallOperation | None = Field(
        description="Latest accepted installation, if any."
    )


class InstallRecoveryBody(BaseModel):
    """Review the current source revision without changing the original release intent."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    expected_source_revision: int = Field(
        ge=1, description="Owner-reviewed current release source revision."
    )


def create_managed_plugins_router(
    extensions: LoadedExtensions,
    pairing_service: OperatorPairingService | None,
    tailnet_peer_verifier: TailnetPeerVerifier,
) -> APIRouter:
    """Bind fixed local management verbs to explicit plugin grants and owner origin checks."""
    router = APIRouter(
        prefix="/managed", tags=["Plugins"], route_class=ProtectedManagementRoute
    )
    capacity = anyio.CapacityLimiter(8)

    async def authorized(
        request: Request, response: Response, scope: PluginScope
    ) -> ManagedServices:
        await authorize_plugin_request(
            request, pairing_service, scope, tailnet_peer_verifier
        )
        response.headers["Cache-Control"] = "no-store"
        if extensions.managed_services is None:
            raise HTTPException(
                status_code=503, detail="local plugin service setup is unavailable"
            )
        return extensions.managed_services

    async def invoke[Result](call: Callable[[], Awaitable[Result]]) -> Result:
        try:
            capacity.acquire_nowait()
        except anyio.WouldBlock:
            raise HTTPException(
                status_code=429, detail="plugin management is busy"
            ) from None
        try:
            async with asyncio.timeout(30):
                return await call()
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="local plugin service setup or operation is unavailable",
            ) from None
        except TimeoutError:
            raise HTTPException(
                status_code=504,
                detail="plugin manager response timed out; read the original operation status",
            ) from None
        except (OSError, RuntimeError):
            raise HTTPException(
                status_code=503, detail="local plugin manager is unavailable"
            ) from None
        except ProtocolUnsupportedError as refused:
            raise HTTPException(
                status_code=409,
                detail=protocol_refusal_sentence(
                    refused.kind, refused.offered, refused.accepted
                ),
            ) from None
        except CatalogRefusedError as refused:
            raise HTTPException(
                status_code=409,
                detail=catalog_refusal_sentence(refused.code, refused.status),
            ) from None
        except RuntimePathTooLongError as refused:
            raise HTTPException(
                status_code=409, detail=path_refusal_sentence(refused.excess)
            ) from None
        except ValueError:
            raise HTTPException(
                status_code=409,
                detail="local plugin operation refused; refresh selection and operation status",
            ) from None
        finally:
            capacity.release()

    @router.get(
        "",
        response_model=ManagedInventory,
        summary="Read local managed plugin installations",
        description="Read installed plugin selections and stale/process health independently of child availability. Requires plugins:read or direct owner authority. Local setup supplies the manager connection; no path is accepted.",
    )
    async def inventory(request: Request, response: Response) -> ManagedInventory:
        """Read the live local manager and reconcile cached plugin membership."""
        services = await authorized(request, response, "plugins:read")
        return await invoke(services.refresh)

    setup_runner = ServiceSetupRunner()
    if extensions.managed_services is not None:
        extensions.managed_services.register_again = setup_runner.register_again
        extensions.managed_services.setup_running = setup_runner.running

    @router.get(
        "/capabilities",
        response_model=InstalledCapabilities,
        summary="Read installed capability declarations",
        description="Read selected purposes, versions, operation digests and declared runtime requirements independently of child enablement and readiness. Scope is this API host's local manager. Does not attach, repair setup, enable children or call providers. Requires plugins:read or direct owner authority. Missing metadata remains unknown; retained uninstalled selections do not imply usable capacity.",
    )
    async def installed_capabilities(
        request: Request, response: Response
    ) -> InstalledCapabilities:
        """Authorize a bounded local metadata read without activating an installation."""
        services = await authorized(request, response, "plugins:read")
        return await invoke(lambda: read_installed_capabilities(services))

    @router.get(
        "/{plugin_id}/capabilities/{qualified_id}",
        response_model=InstalledContract,
        summary="Read one installed capability contract",
        description="Read the full selected descriptor and input/output/media schemas for an exact installed id@version and required revision. Reads are bounded to 256 KiB per descriptor and do not require the child to be enabled or reachable. A changed or unavailable declaration is refused. Requires plugins:read or direct owner authority; declaration grants no execution permission.",
    )
    async def installed_contract(
        plugin_id: InstallationIdentifier,
        request: Request,
        response: Response,
        qualified_id: str = Path(
            min_length=1,
            max_length=256,
            description="Exact installed id@version from the inventory.",
        ),
        revision: str = Query(
            pattern=r"^(?:[a-f0-9]{16}|[a-f0-9]{64})$",
            description="Exact legacy (16 hex) or native (64 hex) descriptor digest from the installed inventory.",
        ),
    ) -> InstalledContract:
        """Return the exact selected contract without invoking its operation."""
        services = await authorized(request, response, "plugins:read")
        selected = InstalledContractRequest(
            plugin_id=plugin_id, qualified_id=qualified_id, revision=revision
        )
        return await invoke(lambda: read_installed_contract(services, selected))

    async def runtime_update() -> RuntimeUpdate | None:
        """Where bringing the manager to this host's Skulk build stands, if anywhere."""
        services = extensions.managed_services
        if services is None:
            return None
        await services.first_observed(_FIRST_OBSERVATION_SECONDS)
        return services.runtime_update()

    @router.get(
        "/service",
        response_model=PluginServiceStatus,
        summary="Read this host's plugin service setup",
        description="Whether this host's plugin manager is set up and answering: absent (never set up), setting_up (with the current step), ready, unavailable (set up but not answering), failed (with the reason), or unsupported (this host cannot run it). After a Skulk update, the minutes the host spends bringing the plugin service to the new build (copying a matching runtime, restarting the service on it, or registering it again) also read as setting_up, with purpose update and a progress sentence saying so; if that update fails, the status is failed with purpose update and an error naming the next step. Answers before any setup exists, and never waits on the runtime copy. Requires plugins:read or direct owner authority.",
    )
    async def service_setup_status(
        request: Request, response: Response
    ) -> PluginServiceStatus:
        """Report setup state without requiring a connected manager."""
        await authorize_plugin_request(
            request, pairing_service, "plugins:read", tailnet_peer_verifier
        )
        response.headers["Cache-Control"] = "no-store"
        return await setup_runner.status(await runtime_update())

    @router.post(
        "/service/setup",
        response_model=PluginServiceStatus,
        summary="Set up this host's plugin service",
        description="Direct localhost/Tailscale owner administration only. Starts a one-time setup of the plugin manager as a per-user service (a launchd agent on macOS, a systemd user unit on Linux) with the node's own lifetime: no terminal and no administrator password. It copies the node's environment into a verified manager runtime, so the first setup takes a few minutes. Returns the status at once; poll GET /v1/plugins/managed/service for progress. A running setup is not restarted, and no setup starts beside the first refresh attempt for a new Skulk build, which already is the update; under a background retry after a reported failure the setup waits for that attempt to end and the status reads setting_up; a host that already runs the manager as a system service is not changed and is told to repair it from a terminal.",
    )
    async def service_setup_start(
        request: Request, response: Response
    ) -> PluginServiceStatus:
        """Start node-driven manager setup and report its state."""
        await authorize_plugin_owner_request(request, tailnet_peer_verifier)
        await authorize_plugin_request(
            request, pairing_service, "plugins:manage", tailnet_peer_verifier
        )
        response.headers["Cache-Control"] = "no-store"
        update = await runtime_update()
        services = extensions.managed_services
        if services is None or update is None or not update.refresh_running:
            setup_runner.start()
        elif update.failure is not None:
            # A background retry under a reported failure is staging or
            # restarting the manager. A setup now would contend with it, so
            # the owner's request waits for it to end. A first attempt needs
            # no setup beside it: it already is the update.
            setup_runner.start(after=services.refresh_settled)
        return await setup_runner.status(update)

    @router.post(
        "/installations",
        response_model=ManagedInstallation,
        summary="Register an empty managed plugin installation",
        description="Register one stable managed plugin ID using the locally generated host binding. Requires plugins:manage or direct owner authority. Accepts no artifact, path, command, credential or paid approval; does not enable a runtime.",
    )
    async def register(
        body: RegistrationRequest, request: Request, response: Response
    ) -> ManagedInstallation:
        """Create the manager-owned installation through the same terminal operation."""
        services = await authorized(request, response, "plugins:manage")

        async def action() -> ManagedInstallation:
            result = await services.request(
                InstallationRequest(action="register", plugin_id=body.plugin_id)
            )
            return ManagedInstallation.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.get(
        "/installations/{plugin_id}",
        response_model=ManagedSelection,
        summary="Read a managed plugin's selected runtime",
        description="Read exact desired runtime selection and current local process observation. Requires plugins:read or direct owner authority. Disabled selections retain their state and records.",
    )
    async def selection(
        plugin_id: InstallationIdentifier, request: Request, response: Response
    ) -> ManagedSelection:
        """Inspect one exact registered installation, without activating it."""
        services = await authorized(request, response, "plugins:read")

        async def action() -> ManagedSelection:
            result = await services.request(
                InstallationRequest(action="get", plugin_id=plugin_id)
            )
            return ManagedSelection.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.delete(
        "/installations/{plugin_id}",
        response_model=PurgedInstallation,
        summary="Remove an uninstalled managed plugin installation",
        description="Purge one installation that is uninstalled, or that never selected a release, together with everything it retained: lifecycle records, staged generations, feed credentials and cleanup state. The installation leaves the inventory. A live installation, or one with an operation or a release download under way, is refused with 409 and left unchanged; uninstall it first. Requires plugins:manage or direct owner authority. This never approves spending.",
    )
    async def purge(
        plugin_id: InstallationIdentifier, request: Request, response: Response
    ) -> PurgedInstallation:
        """Remove an uninstalled installation through the same terminal operation."""
        services = await authorized(request, response, "plugins:manage")

        async def action() -> PurgedInstallation:
            result = await services.request(
                InstallationRequest(action="purge", plugin_id=plugin_id)
            )
            return PurgedInstallation.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/installations/{plugin_id}/operations",
        response_model=LifecycleOperation,
        summary="Submit a local plugin lifecycle operation",
        description="Submit revision-fenced activate, select, disable or uninstall with a retained operation_id. Activation and stopped selection require an already staged verified runtime. Select keeps the owner stopped for offline setup or migration until a later explicit activation; explicit rollback and permission acceptance are separate flags. Requires plugins:manage or direct owner authority. Client disconnect does not abandon accepted work. Explicit disable or uninstall may withdraw a stalled activation or selection without executing its release; it preserves the prior operation through withdraws_operation_id and terminal superseded history when publication never happened. Live work and pending withdrawal cannot be superseded. Uninstall retains credentials, records, runtime artifacts and independent cleanup supervision; inventory reports uninstalled until a later verified select or activate. It does not purge data. This never approves spending or replays provider requests.",
    )
    async def submit(
        plugin_id: InstallationIdentifier,
        body: LifecycleRequest,
        request: Request,
        response: Response,
    ) -> LifecycleOperation:
        """Submit exact local lifecycle intent with the caller's durable operation ID."""
        services = await authorized(request, response, "plugins:manage")

        async def action() -> LifecycleOperation:
            result = await services.request(
                SubmitRequest(plugin_id=plugin_id, request=body)
            )
            return LifecycleOperation.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.get(
        "/installations/{plugin_id}/operations/{operation_id}",
        response_model=LifecycleOperation,
        summary="Read a retained local plugin operation",
        description="Read the original accepted local operation after reconnect or manager restart. Requires plugins:read or direct owner authority. Read status before resubmitting any request whose response was lost.",
    )
    async def operation(
        plugin_id: InstallationIdentifier,
        operation_id: ProfileIdentifier,
        request: Request,
        response: Response,
    ) -> LifecycleOperation:
        """Read the original local operation result without repeating its effect."""
        services = await authorized(request, response, "plugins:read")

        async def action() -> LifecycleOperation:
            result = await services.request(
                OperationRequest(plugin_id=plugin_id, operation_id=operation_id)
            )
            return LifecycleOperation.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/installations/{plugin_id}/operations/{operation_id}/recover",
        response_model=LifecycleOperation,
        summary="Recover an interrupted local plugin operation",
        description="Explicitly finish only an existing journaled local selection using the original operation ID. Completed or superseded operations are not reapplied. Requires plugins:manage or direct owner authority. Recovery never recreates a provider resource or grants spending approval.",
    )
    async def recover(
        plugin_id: InstallationIdentifier,
        operation_id: ProfileIdentifier,
        request: Request,
        response: Response,
    ) -> LifecycleOperation:
        """Resume only previously accepted local lifecycle intent."""
        services = await authorized(request, response, "plugins:manage")

        async def action() -> LifecycleOperation:
            result = await services.request(
                OperationRequest(
                    action="recover", plugin_id=plugin_id, operation_id=operation_id
                )
            )
            return LifecycleOperation.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.get(
        "/catalog",
        response_model=CatalogReview,
        summary="Read the host's signed capability catalog",
        description="Fetch the host's signed catalog, from the owner-configured private catalog or the built-in capability store, and verify it against the host's discovery trust before listing its releases: identity, sequence, platforms, size and digests, the signed permissions, capability ids, surfaces, durable operations and steward risk classes, and whether each release matches this host. When the source is the built-in store, its publisher trust is first verified and renewed through the store's TUF repository from the root this build ships (a newer revision is applied as published, never an older one; when the store cannot be reached, the last verified copy is used). Requires plugins:read. Returns no addresses or credentials; selects, stages and installs nothing. A refused read answers 409 with one sentence naming the cause and the next step, such as an unconfigured or unreachable catalog, the HTTP status the catalog server answered, an untrusted publisher, an expired catalog, or built-in store trust that could not be verified.",
    )
    async def catalog(request: Request, response: Response) -> CatalogReview:
        """Read the one host-scoped catalog without touching any installation."""
        services = await authorized(request, response, "plugins:read")

        async def action() -> CatalogReview:
            result = await services.request(CatalogRequest(action="read_catalog"))
            return CatalogRead.from_reply(result).review

        return await invoke(action)

    @router.get(
        "/catalog/source",
        response_model=CatalogSourceStatus,
        summary="Read the host's catalog source readiness",
        description="Report whether a catalog address and discovery trust are configured and whether the catalog credential is readable, without network I/O, addresses, paths or credential values. builtin_store says whether the source is the built-in capability store (configured from the start; its trust_revision is null until the first read verifies it), and builtin_store_available whether this build includes that store. Requires plugins:read.",
    )
    async def catalog_source(
        request: Request, response: Response
    ) -> CatalogSourceStatus:
        """Report catalog source readiness without disclosing where it points."""
        services = await authorized(request, response, "plugins:read")

        async def action() -> CatalogSourceStatus:
            result = await services.request(CatalogRequest(action="catalog_status"))
            return CatalogSourceStatus.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/catalog/source",
        response_model=CatalogSourceStatus,
        summary="Configure the host's catalog source",
        description="Direct localhost/Tailscale owner administration only: set a private catalog's HTTPS directory, document basename and the publishers trusted for discovery at expected_revision, optionally provisioning a write-only bearer. This replaces the built-in capability store as the source. Omitted fields retain configured values; initial setup, and moving from the built-in store, require the directory and trust. The built-in store's own address is refused as a private catalog. A private catalog's existing revocations remain in force across its own trust updates; the built-in store's revocations do not carry to it. Moving the catalog requires supplying its credential again. Nothing is fetched or installed. A refused change answers 409 naming the cause, such as a stale expected_revision or an expired or older trust.",
    )
    async def configure_catalog(
        body: CatalogSourceUpdate, request: Request, response: Response
    ) -> CatalogSourceStatus:
        """Provision the host's discovery address and trust through a fixed operation."""
        await authorize_plugin_owner_request(request, tailnet_peer_verifier)
        services = await authorized(request, response, "plugins:manage")

        async def action() -> CatalogSourceStatus:
            result = await services.request(CatalogRegistration(request=body))
            return CatalogSourceStatus.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/catalog/source/builtin",
        response_model=CatalogSourceStatus,
        summary="Use the built-in capability store as the catalog source",
        description="Direct localhost/Tailscale owner administration only. Body: expected_revision (the current catalog source revision). Replaces a private catalog with the built-in capability store: the source becomes the store's catalog address, read anonymously, and the discovery trust becomes the store's publisher trust, verified through its TUF repository from the root this build ships, exactly as the store published it; the private catalog's revocations do not carry over. A host already on the store is left unchanged. Nothing is fetched from the catalog or installed. A refused change answers 409 naming the cause: this build does not include the store, expected_revision is not the current revision, the store's trust could not be verified and no current verified copy is held, or another catalog operation is in progress.",
    )
    async def use_builtin_catalog(
        body: BuiltinCatalogSelection, request: Request, response: Response
    ) -> CatalogSourceStatus:
        """Return the host to the built-in store through a fixed operation."""
        await authorize_plugin_owner_request(request, tailnet_peer_verifier)
        services = await authorized(request, response, "plugins:manage")

        async def action() -> CatalogSourceStatus:
            result = await services.request(CatalogStoreRequest(request=body))
            return CatalogSourceStatus.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/catalog/install",
        response_model=CatalogInstallation,
        summary="Bind an installation to a listed release from the catalog",
        description="Direct localhost/Tailscale owner administration only. Body: catalog_sha256 (the reviewed catalog's digest), bundle_id, sequence, optional runtime_platform (the listed artifact family) and optional plugin_id (an existing installation to upgrade; omitted registers a new one). The listing is taken from the retained catalog under that digest, verified again against discovery trust, and must still be the newest accepted listing; the installation's source becomes the listed feed with the discovery trust as publisher trust, and the catalog credential is presented only to a feed at the catalog's own origin. The release record is then inspected through the ordinary path and must be the record the listing names. Returns the installation, the listing, source readiness and the release review; nothing is downloaded beyond the record, staged or activated: continue with the install and activate requests.",
    )
    async def install_from_catalog(
        body: CatalogInstall, request: Request, response: Response
    ) -> CatalogInstallation:
        """Bind one installation to a reviewed listing through a fixed operation."""
        await authorize_plugin_owner_request(request, tailnet_peer_verifier)
        services = await authorized(request, response, "plugins:manage")

        async def action() -> CatalogInstallation:
            result = await services.request(CatalogInstallRequest(request=body))
            return CatalogInstallation.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.get(
        "/installations/{plugin_id}/release",
        response_model=ReleaseReview,
        summary="Inspect the configured signed plugin release",
        description="Verify metadata from the owner-configured HTTPS source against current publisher trust and exact host compatibility before artifact download. Requires plugins:read or direct owner authority. Returns immutable digest, version, permissions and size without source paths or credentials; does not stage, activate or approve spending.",
    )
    async def release(
        plugin_id: InstallationIdentifier, request: Request, response: Response
    ) -> ReleaseReview:
        """Review the one configured private source without downloading its artifacts."""
        services = await authorized(request, response, "plugins:read")

        async def action() -> ReleaseReview:
            result = await services.request(
                ReleaseRequest(action="inspect_release", plugin_id=plugin_id)
            )
            return ReleaseReview.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/installations/{plugin_id}/install",
        response_model=InstallOperation,
        summary="Download and stage a reviewed plugin release",
        description="Journal an exact reviewed runtime digest, source revision and operation ID, then download signed artifacts and stage an isolated offline runtime under independent manager ownership. Requires plugins:manage or direct owner authority. Disconnect does not abandon accepted work. This does not activate a runtime or grant spending approval.",
    )
    async def install(
        plugin_id: InstallationIdentifier,
        body: InstallRequest,
        request: Request,
        response: Response,
    ) -> InstallOperation:
        """Accept immutable staging intent without a caller URL or executable path."""
        services = await authorized(request, response, "plugins:manage")

        async def action() -> InstallOperation:
            result = await services.request(
                InstallSubmission(plugin_id=plugin_id, request=body)
            )
            return InstallOperation.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.get(
        "/installations/{plugin_id}/install",
        response_model=InstallStatus,
        summary="Read retained plugin installation progress",
        description="Read the latest original installation after reconnect or manager restart. Requires plugins:read or direct owner authority. Interrupted work reports recovery_required and is never automatically repeated. Staged is separate from activation and capability readiness.",
    )
    async def installation_status(
        plugin_id: InstallationIdentifier, request: Request, response: Response
    ) -> InstallStatus:
        """Restore installation observation from the server without another POST."""
        services = await authorized(request, response, "plugins:read")

        async def action() -> InstallStatus:
            result = await services.request(
                ReleaseRequest(action="install_status", plugin_id=plugin_id)
            )
            return InstallStatus.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.get(
        "/installations/{plugin_id}/source",
        response_model=SourceStatus,
        summary="Read plugin release source readiness",
        description="Read source/trust revisions and write-only credential reference readiness without network access or stored secret values. Requires plugins:read or direct owner authority.",
    )
    async def source_status(
        plugin_id: InstallationIdentifier,
        request: Request,
        response: Response,
    ) -> SourceStatus:
        """Observe readiness without disclosing the stored feed token or local path."""
        services = await authorized(request, response, "plugins:read")

        async def action() -> SourceStatus:
            result = await services.request(
                ReleaseRequest(action="source_status", plugin_id=plugin_id)
            )
            return SourceStatus.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/installations/{plugin_id}/source",
        response_model=SourceStatus,
        summary="Configure an owner-trusted plugin release source",
        description="Direct localhost/Tailscale owner administration only: update the HTTPS directory, metadata basename and publisher trust at expected_revision, optionally provisioning a write-only feed token. Omitted fields retain configured values; initial setup requires missing directory, metadata and trust. Existing revocations remain in force. Paired or relay plugin grants cannot replace trust or credential destinations. Omitted token retains its reference; changing a credential-bearing source requires explicit replacement or clear_token. No download, activation or paid request is made.",
    )
    async def configure_source(
        plugin_id: InstallationIdentifier,
        body: SourceUpdate,
        request: Request,
        response: Response,
    ) -> SourceStatus:
        """Provision explicit owner trust through a fixed operation without root authority."""
        await authorize_plugin_owner_request(request, tailnet_peer_verifier)
        services = await authorized(request, response, "plugins:manage")

        async def action() -> SourceStatus:
            result = await services.request(
                SourceRegistration(plugin_id=plugin_id, request=body)
            )
            return SourceStatus.model_validate_json(json.dumps(result))

        return await invoke(action)

    @router.post(
        "/installations/{plugin_id}/install/{operation_id}/recover",
        response_model=InstallOperation,
        summary="Recover an interrupted plugin installation",
        description="Explicitly resume the original signed release under expected_source_revision. Requires plugins:manage or direct owner authority. Credential rotation may change the source but never the original digest or intent. Retains prior attempts and incomplete runtime evidence; refuses rebuilding a selected or pending generation. Completed work is not repeated. Does not activate or make provider requests.",
    )
    async def recover_installation(
        plugin_id: InstallationIdentifier,
        operation_id: ProfileIdentifier,
        body: InstallRecoveryBody,
        request: Request,
        response: Response,
    ) -> InstallOperation:
        """Retry only the original nonbillable installation after explicit operator action."""
        services = await authorized(request, response, "plugins:manage")

        async def action() -> InstallOperation:
            result = await services.request(
                InstallRecoveryRequest(
                    plugin_id=plugin_id,
                    operation_id=operation_id,
                    expected_source_revision=body.expected_source_revision,
                )
            )
            return InstallOperation.model_validate_json(json.dumps(result))

        return await invoke(action)

    return router
