# pyright: reportUnusedFunction=false
"""Choose and reach the computer that holds the cluster's Sovereign Library.

Every node with an API answers these controls. The one an operator is using
sends drive, review and create requests to the computer they picked, over the
same trusted cluster connection as the other Library controls.
"""

from __future__ import annotations

import asyncio
import platform
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Annotated, Final, Literal, Protocol, final

import anyio
from fastapi import APIRouter, HTTPException, Query, Request
from loguru import logger
from pydantic import Field

from skulk.api.library_store import library_fetch
from skulk.api.preservation import library_status_code
from skulk.api.preservation_forwarding import HOP_HEADER, LibraryUnreachableError
from skulk.api.sovereign import direct_library_request, library_control
from skulk.recovery.recorder import node_install_ids
from skulk.shared.types.common import NodeId
from skulk.shared.types.library_host import (
    LIBRARY_ADVERT_SECONDS,
    MAX_LIBRARY_REVISION,
    NodeLibrary,
)
from skulk.shared.types.telemetry import TelemetryView
from skulk.store.library_browse import BrowseHandoff, LibraryBrowse
from skulk.store.library_choice import LibraryResolution
from skulk.store.library_drives import LibraryDrive
from skulk.store.library_host import LibraryHost, LibraryReview
from skulk.store.library_store import Fetch, PreparedFile, local_fetch
from skulk.store.peer_exports import ArtifactExportManager
from skulk.store.preservation_contracts import PreservationContract
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError

ADDRESS_SECONDS: Final = 30.0
"""How long a found address is reused, so page polling does not probe the fabric."""
SETTLE_SECONDS: Final = 5.0
"""How long Create waits to hear the new choice back before answering anyway."""
HANDOFF_SECONDS: Final = 300.0
"""Lifetime of access to Find choices. It ends with the create request anyway."""

InstallId = Annotated[str, Field(min_length=1, max_length=64)]


class LibraryComputer(PreservationContract):
    """One computer in the cluster, as a place the Library could live."""

    install_id: str = Field(description="Stable installation ID of the computer.")
    name: str = Field(description="Name shown for the computer.")
    this_node: bool = Field(description="Whether it answered this request.")
    online: bool = Field(description="Whether it is connected to the cluster now.")
    can_hold: bool = Field(description="Whether it can hold the Library.")
    reason: Literal["unsupported_system", "offline", "update_required"] | None = Field(
        default=None, description="Why it cannot hold the Library now."
    )
    dashboard_url: str | None = Field(
        default=None, description="Its dashboard address on the cluster network."
    )


class OtherLibrary(PreservationContract):
    """A Library that exists but is not the cluster's current one."""

    install_id: str = Field(description="Computer that holds its files.")
    name: str = Field(description="That computer's name.")


class LibraryHostView(PreservationContract):
    """Where the Library lives, and every computer it could live on."""

    state: Literal["unconfigured", "ready", "unreachable", "conflict"]
    revision: int = Field(
        ge=0, description="Send back with Create, so a newer choice is not replaced."
    )
    host: LibraryComputer | None = Field(
        default=None, description="The Library's computer, absent when unset."
    )
    computers: tuple[LibraryComputer, ...] = ()
    other_libraries: tuple[OtherLibrary, ...] = Field(
        default=(), description="Libraries left on other computers. Files are kept."
    )


class LibraryDrives(PreservationContract):
    """The drives of one computer, without their paths."""

    install_id: str
    drives: tuple[LibraryDrive, ...]


class LibraryReviewRequest(PreservationContract):
    """A drive from the list, or a folder picked on that same computer."""

    install_id: InstallId = Field(description="Computer that would hold the Library.")
    drive_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{32}$",
        description="Drive from the drive list.",
    )
    path: str | None = Field(
        default=None,
        min_length=1,
        max_length=4096,
        description="Folder picked in this computer's own folder window. Accepted only from this computer.",
    )


class LibraryCreateRequest(PreservationContract):
    """Create exactly what was reviewed."""

    install_id: InstallId = Field(description="Computer the review belongs to.")
    review_id: str = Field(pattern=r"^[0-9a-f]{64}$", description="Reviewed location.")
    expected_revision: int = Field(
        ge=0, le=MAX_LIBRARY_REVISION, description="Revision the operator was shown."
    )
    replace: bool = Field(
        default=False,
        description="Required to leave a Library on another computer. The new one starts empty and the old files stay where they are.",
    )
    browse: BrowseHandoff | None = Field(
        default=None,
        description="Added by Skulk when it forwards the request, so source choices made in Find carry over. Ignored from a browser.",
    )


class LibraryAccess(Protocol):
    """What the rest of the API needs to know about the Library."""

    @property
    def holds_library(self) -> bool:
        """Whether this node is the Library's current computer."""
        ...

    async def owner(self) -> PreservationHost:
        """Open the Library here, or refuse with the reason it is not here."""
        ...

    def browsing(self) -> LibraryBrowse | None:
        """Return this node's Find while the cluster has no Library."""
        ...

    async def forward_url(self) -> str | None:
        """Return the holder's API address, or ``None`` to answer locally."""
        ...


@final
class LibraryCluster:
    """Bind this node's Library service to what it knows about the cluster."""

    def __init__(
        self,
        host: LibraryHost,
        node_id: NodeId,
        telemetry: TelemetryView,
        *,
        members: Callable[[], Iterable[NodeId]],
        peer_url: Callable[[NodeId], Awaitable[str | None]],
        publish: Callable[[NodeLibrary], Awaitable[None]],
        exports: ArtifactExportManager,
    ) -> None:
        """Create the binding.

        Args:
            host: This node's Library service.
            node_id: This node's current runtime ID.
            telemetry: Live readings of the cluster.
            members: Returns the nodes connected now. A reading from a node
                that already left must not count as a live claim.
            peer_url: Finds an admitted API address for a node.
            publish: Sends this node's reading to the cluster.
            exports: Issues access to Find choices for a new Library's node.
        """
        self.host = host
        self._node_id = node_id
        self._telemetry = telemetry
        self._members = members
        self._peer_url = peer_url
        self._publish = publish
        self._exports = exports
        self._addresses: dict[NodeId, tuple[str | None, float]] = {}

    @property
    def install_id(self) -> str:
        """This node's stable installation ID."""
        return self.host.choice.install_id

    def _peers(self) -> dict[str, NodeId]:
        """Map connected peers' installation IDs to their current runtime IDs."""
        members = set(self._members())
        return {
            str(install_id): node_id
            for node_id, install_id in node_install_ids(self._telemetry).items()
            if node_id in members
            and node_id != self._node_id
            and str(install_id) != self.install_id
        }

    def _adverts(self) -> dict[str, NodeLibrary]:
        readings = self._telemetry.node_libraries
        return {
            install_id: readings[node_id]
            for install_id, node_id in self._peers().items()
            if node_id in readings
        }

    def resolution(self) -> LibraryResolution:
        """Return where the Library lives, as far as this node can tell now."""
        return self.host.choice.resolve(self._adverts())

    @property
    def holds_library(self) -> bool:
        """Whether this node is the Library's current computer."""
        return self.resolution().held_by(self.install_id)

    async def owner(self) -> PreservationHost:
        """Open the Library here, or refuse with the reason it is not here."""
        resolution = self.resolution()
        if resolution.held_by(self.install_id):
            return await self.host.owner()
        raise PreservationHostError(
            {
                "unconfigured": "library_not_configured",
                "conflict": "library_host_conflict",
            }.get(resolution.state, "library_host_unreachable")
        )

    def browsing(self) -> LibraryBrowse | None:
        """Return this node's Find while the cluster has no Library."""
        return self.host.browse if self.resolution().state == "unconfigured" else None

    async def _address(self, node_id: NodeId) -> str | None:
        cached = self._addresses.get(node_id)
        now = time.monotonic()
        if cached is None or cached[1] <= now:
            cached = (await self._peer_url(node_id), now + ADDRESS_SECONDS)
            if cached[0] is None:
                # An unanswered address is tried again on the next request.
                self._addresses.pop(node_id, None)
                return None
            self._addresses[node_id] = cached
        return cached[0]

    async def forward_url(self) -> str | None:
        """Return the holder's API address, or ``None`` to answer locally.

        An unset Library and a conflict are answered here with the reason.

        Raises:
            LibraryUnreachableError: The holder is known but cannot be reached.
        """
        resolution = self.resolution()
        if resolution.record is None or resolution.held_by(self.install_id):
            return None
        node_id = self._peers().get(resolution.record.install_id)
        address = (
            await self._address(node_id)
            if resolution.state == "ready" and node_id is not None
            else None
        )
        if address is None:
            raise LibraryUnreachableError(resolution.record.install_id)
        return address

    async def holder_url(self, node_id: NodeId) -> str | None:
        """Return a peer's API address only when it holds the cluster's Library."""
        record = self.resolution().record
        if record is None or self._peers().get(record.install_id) != node_id:
            return None
        return await self._address(node_id)

    def _name(self, node_id: NodeId) -> str:
        identity = self._telemetry.node_identities.get(node_id)
        name = identity.friendly_name if identity is not None else ""
        if name and name != "Unknown":
            return name
        return platform.node() if node_id == self._node_id else "Unnamed computer"

    async def view(self) -> LibraryHostView:
        """Describe the Library's computer and every computer it could live on."""
        resolution = self.resolution()
        readings = self._telemetry.node_libraries
        computers = [
            LibraryComputer(
                install_id=self.install_id,
                name=self._name(self._node_id),
                this_node=True,
                online=True,
                can_hold=self.host.can_hold,
                reason=None if self.host.can_hold else "unsupported_system",
            )
        ]
        peers = {
            install_id: node_id
            for install_id, node_id in self._peers().items()
            # A node without an API cannot show drives or hold the Library.
            if (resources := self._telemetry.node_resources.get(node_id)) is None
            or resources.api_available
        }
        addresses = await asyncio.gather(*map(self._address, peers.values()))
        for (install_id, node_id), address in zip(
            peers.items(), addresses, strict=True
        ):
            reading = readings.get(node_id)
            computers.append(
                LibraryComputer(
                    install_id=install_id,
                    name=self._name(node_id),
                    this_node=False,
                    online=True,
                    can_hold=reading is not None and reading.can_hold,
                    reason="update_required"
                    if reading is None
                    else None
                    if reading.can_hold
                    else "unsupported_system",
                    dashboard_url=address,
                )
            )
        record = resolution.record
        if record is not None and all(
            item.install_id != record.install_id for item in computers
        ):
            computers.append(
                LibraryComputer(
                    install_id=record.install_id,
                    name=record.name,
                    this_node=False,
                    online=False,
                    can_hold=False,
                    reason="offline",
                )
            )
        computers.sort(key=lambda item: (item.name.casefold(), item.install_id))
        return LibraryHostView(
            state=resolution.state,
            revision=resolution.revision,
            host=next(
                (
                    item
                    for item in computers
                    if record is not None and item.install_id == record.install_id
                ),
                None,
            ),
            computers=tuple(computers),
            other_libraries=tuple(
                OtherLibrary(install_id=item.install_id, name=item.name)
                for item in resolution.unused
            ),
        )

    async def _target(self, install_id: str, forwarded: bool) -> str | None:
        """Return the picked computer's address, or ``None`` when it is this one."""
        if install_id == self.install_id:
            return None
        node_id = None if forwarded else self._peers().get(install_id)
        address = None if node_id is None else await self._address(node_id)
        if address is None:
            raise PreservationHostError("library_host_unreachable")
        return address

    async def drives(self, install_id: str, *, forwarded: bool) -> LibraryDrives:
        """List one computer's drives."""
        target = await self._target(install_id, forwarded)
        if target is not None:
            return await library_control(
                target,
                "/host/drives",
                LibraryDrives,
                params={"install_id": install_id},
            )
        return LibraryDrives(install_id=install_id, drives=await self.host.drives())

    async def review(
        self, request: LibraryReviewRequest, *, forwarded: bool
    ) -> LibraryReview:
        """Check the picked location without creating anything."""
        target = await self._target(request.install_id, forwarded)
        if target is not None:
            if request.path is not None:
                # A path only means something on the computer that picked it.
                raise PreservationHostError("invalid_storage_selection")
            return await library_control(target, "/host/review", LibraryReview, request)
        return await self.host.review(
            self._name(self._node_id), drive_id=request.drive_id, path=request.path
        )

    async def create(
        self, request: LibraryCreateRequest, *, forwarded: bool
    ) -> LibraryHostView:
        """Create the reviewed Library and make its computer the cluster's choice."""
        resolution = self.resolution()
        # Both computers check, so neither acts on a choice the other already
        # knows was replaced.
        if request.expected_revision != resolution.revision:
            raise PreservationHostError("library_host_changed")
        elsewhere = resolution.state == "conflict" or (
            resolution.record is not None
            and resolution.record.install_id != request.install_id
        )
        if elsewhere and not request.replace:
            raise PreservationHostError("library_already_configured")
        target = await self._target(request.install_id, forwarded)
        if target is not None:
            created = await self._create_there(target, request)
            with anyio.move_on_after(SETTLE_SECONDS):
                while self.resolution().revision < created.revision:
                    await anyio.sleep(0.1)
            await self.host.follow(self._adverts())
            return await self.view()
        name = self._name(self._node_id)
        if forwarded:
            browsed = await self._offered(request.browse)
            await self.host.create(request.review_id, name, resolution, browsed)
        else:
            async with self.host.browse.shared_files() as found:
                await self.host.create(
                    request.review_id,
                    name,
                    resolution,
                    (_described(found), local_fetch(found)),
                )
        await self._publish(self.host.advert())
        return await self.view()

    async def _create_there(
        self, target: str, request: LibraryCreateRequest
    ) -> LibraryHostView:
        """Create on the picked computer, offering what was chosen in Find here."""
        node_id = self._peers().get(request.install_id)
        if node_id is None:
            raise PreservationHostError("library_host_unreachable")
        async with self.host.browse.shared_files() as found:
            files = _described(found)
            active = True
            try:
                grant = await asyncio.to_thread(
                    lambda: self._exports.issue_files(
                        {
                            file.path: (found[file.path], file.size_bytes)
                            for file in files
                        },
                        target_node_id=str(node_id),
                        authorized=lambda: active,
                        lifetime_seconds=HANDOFF_SECONDS,
                    )
                )
                return await library_control(
                    target,
                    "/host/create",
                    LibraryHostView,
                    request.model_copy(
                        update={
                            "browse": BrowseHandoff(
                                source_node_id=str(self._node_id),
                                capability_token=grant.token,
                                files=files,
                            )
                            if files
                            else None
                        }
                    ),
                )
            finally:
                active = False

    async def _offered(
        self, offer: BrowseHandoff | None
    ) -> tuple[tuple[PreparedFile, ...], Fetch] | None:
        """Read an offer only from a node that is in this cluster now."""
        if offer is None:
            return None
        source = NodeId(offer.source_node_id)
        address = (
            await self._address(source) if source in self._peers().values() else None
        )
        if address is None:
            return None
        return offer.files, library_fetch(
            address, self._node_id, offer.capability_token
        )

    async def run(self) -> None:
        """Announce this node's Library and follow the cluster's choice."""
        started = False
        while True:
            try:
                if not started:
                    await asyncio.to_thread(
                        self.host.adopt_existing, self._name(self._node_id)
                    )
                resolution = await self.host.follow(self._adverts())
                await self._publish(self.host.advert())
                if not started:
                    started = True
                    # Sharing that nobody could stop must not start: during a
                    # conflict every control refuses, on both computers.
                    if resolution.held_by(self.install_id):
                        await self.host.resume()
            except (OSError, ValueError) as error:
                logger.warning(f"Sovereign Library update failed; retrying: {error}")
            await anyio.sleep(LIBRARY_ADVERT_SECONDS)


def _described(files: dict[str, Path]) -> tuple[PreparedFile, ...]:
    return tuple(
        PreparedFile(path=name, size_bytes=path.stat().st_size)
        for name, path in files.items()
    )


def create_library_host_router(
    cluster: Callable[[], LibraryCluster | None],
    authorize: Callable[[Request], None],
    authorize_local: Callable[[Request], None],
) -> APIRouter:
    """Mount the controls that choose the Library's computer and drive.

    Args:
        cluster: Returns this node's binding, or ``None`` when it has none.
        authorize: Applies the ordinary operator boundary.
        authorize_local: Admits only an operator on this computer.

    Returns:
        Routes under ``/store/sovereign/host``.
    """
    router = APIRouter(prefix="/store/sovereign/host", tags=["Store"])

    def admit(request: Request) -> LibraryCluster:
        direct_library_request(request)
        authorize(request)
        binding = cluster()
        if binding is None:
            raise HTTPException(503, "library_host_unreachable")
        return binding

    def refusal(error: Exception) -> HTTPException:
        code = (
            error.code
            if isinstance(error, PreservationHostError)
            else "storage_unavailable"
            if isinstance(error, OSError)
            else "invalid_storage_selection"
        )
        return HTTPException(library_status_code(code, 409), code)

    @router.get(
        "",
        summary="Find where the Sovereign Library lives",
        description="Direct operators can ask any node. Returns the Library's computer, whether it is connected, every computer that could hold it, and Libraries left on other computers. Reading changes nothing.",
    )
    async def host_view(request: Request) -> LibraryHostView:
        return await admit(request).view()

    @router.get(
        "/drives",
        summary="List one computer's drives for the Library",
        description="Direct operators can list a connected computer's internal, external and network drives by name, with free space and any reason a drive cannot hold the Library. Paths are never returned.",
    )
    async def drives(
        request: Request,
        install_id: Annotated[str, Query(min_length=1, max_length=64)],
    ) -> LibraryDrives:
        binding = admit(request)
        try:
            return await binding.drives(
                install_id, forwarded=HOP_HEADER in request.headers
            )
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/review",
        summary="Check a place for the Library",
        description="Send a drive from the drive list, or a folder picked in this computer's own folder window, which is accepted only from this computer. Returns what Create would do. Creates no folder, key or Library.",
    )
    async def review(request: Request, body: LibraryReviewRequest) -> LibraryReview:
        binding = admit(request)
        if body.path is not None:
            authorize_local(request)
        try:
            return await binding.review(body, forwarded=HOP_HEADER in request.headers)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    @router.post(
        "/create",
        summary="Create the Library in the reviewed place",
        description="Creates the reviewed folder and makes its computer the cluster's Library. On the computer that already holds the Library this adds the drive for new copies and keeps existing ones. Leaving a Library on another computer needs replace; the new one starts empty and the old files stay. Sharing stays off.",
    )
    async def create(request: Request, body: LibraryCreateRequest) -> LibraryHostView:
        binding = admit(request)
        try:
            return await binding.create(body, forwarded=HOP_HEADER in request.headers)
        except (ValueError, OSError) as error:
            raise refusal(error) from error

    return router
