"""Skulk half of Sovereign's exact-copy protocol, behind local authorization."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Literal, final

from foxlight_model_preservation.local_host.skulk_link import VERSION, Label, Selection
from foxlight_model_preservation.models import Digest, PreservationError, Record
from foxlight_model_preservation.signing import encode_record, strict_json
from pydantic import Field, TypeAdapter

from skulk.shared.load_failure import LoadFailure
from skulk.shared.types.worker.instances import InstanceFailureCode
from skulk.store.sovereign_library import LibraryCopy, LibraryModel, inspect_copy


class Connection(Record):
    """The installation and cluster bound by an owner grant, never by startup."""

    installation: Digest
    cluster_id: Digest
    label: Label


class _Hello(Record):
    version: Literal["sovereign.skulk.v1"]
    action: Literal["hello"]


class _Inspect(Record):
    version: Literal["sovereign.skulk.v1"]
    action: Literal["inspect"]
    operation_id: Digest
    cluster_id: Digest
    selection: Selection


class _Target(Record):
    cluster_id: Digest
    selection: Selection
    card_id: Digest


class _Follow(Record):
    version: Literal["sovereign.skulk.v1"]
    action: Literal["place", "approve", "observe"]
    operation_id: Digest
    target: _Target


class _Greeting(Record):
    version: Literal["sovereign.skulk.v1"] = VERSION
    state: Literal["connected", "running"]
    label: Label | None = None
    cluster_id: Digest | None = None


def _absent(value: object) -> bool:
    return value is None


class Progress(Record):
    """A placement receipt. Only the live runner may substantiate ready."""

    state: Literal["starting", "ready", "failed"]
    instance_id: Digest | None = None
    reason: LoadFailure | InstanceFailureCode | None = Field(
        default=None,
        exclude_if=_absent,
        description="Safe category for a failed placement. Never includes the engine log.",
    )


class _Reply(Record):
    version: Literal["sovereign.skulk.v1"] = VERSION
    operation_id: Digest
    state: Literal[
        "unavailable", "available", "approval_required", "starting", "ready", "failed"
    ]
    target: _Target | None = None
    instance_id: Digest | None = None


class _Diagnose(Record):
    """Optional read of the cached failure after a strict v1 reply."""

    version: Literal["sovereign.skulk.v1"]
    action: Literal["diagnose"]
    operation_id: Digest
    target: _Target
    instance_id: Digest | None


class _Diagnosis(_Diagnose):
    """Echo the exact failed request with only a safe machine-readable cause."""

    reason: LoadFailure | InstanceFailureCode


_REQUEST: TypeAdapter[_Hello | _Inspect | _Follow | _Diagnose] = TypeAdapter(
    Annotated[_Hello | _Inspect | _Follow | _Diagnose, Field(discriminator="action")]
)


@dataclass
class _Review:
    target: _Target
    expires: float
    owner: bool
    progress: Progress | None = None
    submitted: str | None = None


_SUBMITTED_SECONDS = 24 * 3600.0
"""How long a submitted start can still be observed."""


@final
class LibrarySession:
    """Serialize exact reviews and starts for one authenticated connection.

    The transport must supply a fresh owner grant for this installation and
    cluster. Losing it invalidates every outstanding review. A fresh session
    cannot reuse a prior session's operations.
    """

    def __init__(
        self,
        connection: Connection,
        *,
        grant: Callable[[], Connection | None],
        locate: Callable[[Selection], LibraryCopy | None],
        place: Callable[[LibraryModel, str], Awaitable[Progress]],
        observe: Callable[[str], Awaitable[Progress]],
        eligible: Callable[[LibraryModel], bool],
    ) -> None:
        self._connection = connection
        self._grant = grant
        self._locate = locate
        self._eligible = eligible
        self._place = place
        self._observe = observe
        self._reviews: dict[str, _Review] = {}
        self._lock = asyncio.Lock()
        self._revoked = False

    def revoke(self) -> None:
        """Forget pending reviews without stopping an already running model."""
        self._revoked = True
        self._reviews.clear()

    def _connected(self) -> bool:
        if not self._revoked and self._grant() != self._connection:
            self.revoke()
        return not self._revoked

    def _resolve(self, identity: Selection) -> LibraryModel:
        copy = self._locate(identity)
        if copy is None or copy.identity != identity:
            raise PreservationError("selection_changed")
        model = inspect_copy(copy, verify_files=False)
        if not self._eligible(model):
            raise PreservationError("no_exact_match")
        return model

    async def exchange(self, message: bytes) -> bytes:
        """Handle a bounded authenticated v1 message, rejecting unknown fields."""
        request = _REQUEST.validate_python(strict_json(message, maximum_bytes=4096))
        async with self._lock:
            if isinstance(request, _Hello):
                if not await asyncio.to_thread(self._connected):
                    return encode_record(_Greeting(state="running"))
                return encode_record(
                    _Greeting(
                        state="connected",
                        label=self._connection.label,
                        cluster_id=self._connection.cluster_id,
                    )
                )
            op = request.operation_id
            unavailable = encode_record(_Reply(operation_id=op, state="unavailable"))
            if not await asyncio.to_thread(self._connected):
                return unavailable
            self._reviews = {
                key: value
                for key, value in self._reviews.items()
                if value.expires > time.monotonic()
            }
            if isinstance(request, _Diagnose):
                # A diagnostic read must never refresh, approve or retry a start.
                cached = self._reviews.get(op)
                if (
                    cached is None
                    or cached.target != request.target
                    or cached.submitted is None
                    or cached.progress is None
                    or cached.progress.state != "failed"
                    or cached.progress.instance_id != request.instance_id
                    or cached.progress.reason is None
                ):
                    return unavailable
                return encode_record(
                    _Diagnosis(
                        version=VERSION,
                        action="diagnose",
                        operation_id=op,
                        target=request.target,
                        instance_id=request.instance_id,
                        reason=cached.progress.reason,
                    )
                )
            try:
                if isinstance(request, _Inspect):
                    review = await self._inspect(request)
                    if review is not None and review.progress is not None:
                        # Reopening the sheet may reuse a completed operation.
                        review = await self._refresh(review)
                else:
                    review = await self._follow(request)
            except (ValueError, OSError):
                return unavailable
            if review is None or not await asyncio.to_thread(self._connected):
                return unavailable
            progress = review.progress
            if progress and progress.state == "ready" and not progress.instance_id:
                return unavailable
            return encode_record(
                _Reply(
                    operation_id=op,
                    target=review.target,
                    state=progress.state
                    if progress
                    else ("approval_required" if review.owner else "available"),
                    instance_id=progress.instance_id if progress else None,
                )
            )

    async def _inspect(self, request: _Inspect) -> _Review | None:
        if request.cluster_id != self._connection.cluster_id:
            return None
        previous = self._reviews.get(request.operation_id)
        if previous:
            return previous if previous.target.selection == request.selection else None
        if len(self._reviews) >= 64 and not self._forget_view():
            return None
        model = await asyncio.to_thread(self._resolve, request.selection)
        if not await asyncio.to_thread(self._connected):
            return None
        target = _Target(
            cluster_id=request.cluster_id,
            selection=request.selection,
            card_id=model.card_id,
        )
        review = _Review(target, time.monotonic() + 600, model.owner_copy is not None)
        for existing in tuple(self._reviews.values()):
            if existing.target != target or existing.progress is None:
                continue
            live = await self._refresh(existing)
            # A start that failed, or a model stopped since, leaves the copy
            # free to be reviewed and started again.
            if live is not None and live.progress and live.progress.state != "failed":
                review = existing
                break
        self._reviews[request.operation_id] = review
        return review

    def _forget_view(self) -> bool:
        """Drop the oldest extra view of a submitted start to make room."""
        for operation, review in self._reviews.items():
            if review.submitted is not None and review.submitted != operation:
                del self._reviews[operation]
                return True
        return False

    async def _follow(self, request: _Follow) -> _Review | None:
        review = self._reviews.get(request.operation_id)
        if review is None or review.target != request.target:
            return None
        current = review.progress
        if request.action in ("place", "approve") and current is None:
            if (request.action == "approve") != review.owner:
                return None
            # Metadata only: the node that runs the model hashes every byte it
            # stages against this card. Hashing a large copy here as well could
            # outlast the desktop's request on a slow Library drive.
            model = await asyncio.to_thread(self._resolve, request.target.selection)
            if (
                model.card_id != review.target.card_id
                or (model.owner_copy is not None) != review.owner
                or not await asyncio.to_thread(self._connected)
                or review.expires <= time.monotonic()
            ):
                return None
            # Consume all reviews before submission, even if its response is lost.
            for op, other in self._reviews.items():
                if other.target == review.target:
                    self._reviews[op] = review
            review.submitted = request.operation_id
            # Loading a large model can outlast the review it came from.
            review.expires = time.monotonic() + _SUBMITTED_SECONDS
            review.progress = Progress(state="starting")
            review.progress = await self._place(model, request.operation_id)
        elif request.action == "observe":
            return await self._refresh(review)
        return review

    async def _refresh(self, review: _Review) -> _Review | None:
        """Observe the original submission even after the runner first became ready."""
        current = review.progress
        if current is None or review.submitted is None:
            return None
        updated = await self._observe(review.submitted)
        if current.instance_id and current.instance_id != updated.instance_id:
            return None
        review.progress = updated
        return review
