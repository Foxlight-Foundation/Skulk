"""Typed controls, live observations and independent withdrawal for managed OpenFace."""

from __future__ import annotations

import time
from typing import Literal, Self

from foxlight_model_preservation.local_host.openface_sharing import status
from foxlight_model_preservation.mirror_models import MirrorState
from foxlight_model_preservation.mirror_state import MirrorLedger
from foxlight_model_preservation.openface_sharing import (
    read_mapping,
    withdraw,
    withdraw_all,
)
from foxlight_model_preservation.openface_sharing_models import OpenFaceShare
from foxlight_model_preservation.pirateface_find import SwarmTorrent
from pydantic import Field, JsonValue, model_validator

from skulk.store.preservation_contracts import Digest, PreservationContract
from skulk.store.preservation_journal import PreservationHostError


class OpenFacePage(PreservationContract):
    """Local status, eligible holdings or all-offer withdrawal."""

    offset: int = Field(
        default=0,
        ge=0,
        le=100_000,
        description="First eligible public member to return for models.",
    )


class OpenFaceBinding(PreservationContract):
    """One reviewed offer, independent of the source cache."""

    binding_id: Digest = Field(description="Exact offer identity for files or stop.")
    offset: int = Field(
        default=0, ge=0, le=10_000, description="First held file to display for files."
    )


class OpenFaceCancel(PreservationContract):
    """Cancel a single pending metadata operation for this caller."""

    request_id: str = Field(
        pattern=r"^[A-Za-z0-9_-]{1,80}$",
        description="Caller-scoped metadata request identifier.",
    )


class OpenFaceDiscovery(OpenFaceCancel):
    """Compare a local holding and catalog before looking up metadata."""

    manifest: Digest = Field(
        description="Signed public copy already shared by this mirror."
    )
    expected_source: str = Field(
        max_length=2048,
        description="Catalog comparison only. Core selects the destination.",
    )
    offline: bool = Field(description="Use only cached original metadata when true.")


class OpenFaceSearch(OpenFaceDiscovery):
    """Match the exact origin of an eligible retained member."""

    query: str = Field(
        max_length=193, description="Repository to compare with the held member."
    )
    revision: str = Field(
        pattern=r"^[0-9a-f]{40}$", description="Full immutable source revision."
    )
    offset: int = Field(
        default=0, ge=0, le=10_000, description="First catalog listing to consider."
    )


class OpenFaceLookup(OpenFaceDiscovery):
    """Resolve a previously displayed listing under the same source."""

    selection_id: Digest = Field(
        description="Exact cached listing identity including revision and scope."
    )


class OpenFaceSelectionInput(PreservationContract):
    """A public copy and one exact catalog selection."""

    manifest: Digest = Field(description="Signed public copy held by this mirror.")
    selection_id: Digest = Field(
        description="Cached OpenFace selection including both torrent hashes."
    )


class OpenFaceReview(OpenFaceSelectionInput):
    """Review a page of the exact held-file mapping, offline."""

    offset: int = Field(
        default=0, ge=0, le=10_000, description="First mapped file to return."
    )


class OpenFaceApproval(OpenFaceSelectionInput):
    """Approve the specific review including the existing budget and expiry."""

    plan_id: Digest = Field(
        description="Current controller, permission and exact file review digest."
    )
    public_peers: bool = Field(
        description="Explicit acceptance of public peer address and model visibility."
    )


class OpenFaceEnvelope(PreservationContract):
    """Version and correlation fields shared with the Sovereign capability."""

    schema_version: Literal["sovereign.openface-sharing.v1"] = Field(
        description="Version of the Sovereign sharing control."
    )
    owner_id: Digest = Field(
        description="Caller correlation identity. Operator permission is checked separately."
    )
    action: Literal[
        "read",
        "models",
        "search",
        "lookup",
        "cancel",
        "review",
        "approve",
        "files",
        "stop",
        "stop-all",
    ] = Field(
        description="Inspect, match, review, explicitly approve or withdraw managed OpenFace offers."
    )


class OpenFaceRequest(OpenFaceEnvelope):
    """Each operation accepts only its own fields."""

    input: (
        OpenFacePage
        | OpenFaceBinding
        | OpenFaceSearch
        | OpenFaceLookup
        | OpenFaceCancel
        | OpenFaceReview
        | OpenFaceApproval
    ) = Field(
        description="Strict inputs for this operation. Read and stop-all take an empty object."
    )

    @model_validator(mode="after")
    def exact_input(self) -> Self:
        """Never turn a malformed targeted operation into a broader one."""
        expected = {
            "read": OpenFacePage,
            "models": OpenFacePage,
            "search": OpenFaceSearch,
            "lookup": OpenFaceLookup,
            "cancel": OpenFaceCancel,
            "review": OpenFaceReview,
            "approve": OpenFaceApproval,
            "files": OpenFaceBinding,
            "stop": OpenFaceBinding,
            "stop-all": OpenFacePage,
        }
        if type(self.input) is not expected[self.action] or (
            self.action in {"read", "stop", "stop-all"}
            and "offset" in self.input.model_fields_set
        ):
            raise ValueError("input does not match OpenFace action")
        return self

    def reply(self, result: dict[str, JsonValue]) -> OpenFaceReply:
        """Echo the exact operation without accepting any host identity or path."""
        return OpenFaceReply(
            schema_version=self.schema_version,
            owner_id=self.owner_id,
            action=self.action,
            result=result,
        )


class OpenFaceReply(OpenFaceEnvelope):
    """A bounded locally observed result."""

    result: dict[str, JsonValue] = Field(
        description="Bounded choices, listings, review, file page or action receipt."
    )


class OpenFaceObservation(PreservationContract):
    """Process-local receipt from the native worker after its reconciliation tick."""

    ready: tuple[Digest, ...] = Field(max_length=32)
    paused: bool
    observed_ns: int = Field(ge=0)
    previous_ns: int = Field(ge=0)

    def fresh(self) -> bool:
        """Discard stalled worker reports after three missed one-second observations."""
        return 0 <= time.monotonic_ns() - self.observed_ns <= 3_000_000_000

    def confirms(self, binding: str | None, committed_ns: int) -> bool:
        """Require a whole tick after the write, even with buffered worker output."""
        return (
            self.fresh()
            and committed_ns < self.previous_ns < self.observed_ns
            and (binding not in self.ready if binding is not None else not self.ready)
        )


def choices(
    state: MirrorState,
    observation: OpenFaceObservation | None,
    *,
    can_add: bool = False,
) -> dict[str, JsonValue]:
    """Never infer live sharing from durable verification alone."""
    live = observation is not None and observation.fresh()
    return {
        "available": True,
        "can_add": can_add,
        "choices": status(
            state,
            running=live,
            ready=frozenset(observation.ready) if observation else frozenset(),
            paused=observation is None or observation.paused,
        ),
    }


def files(ledger: MirrorLedger, binding: str, offset: int) -> dict[str, JsonValue]:
    """Authenticate the original mapping and expose only held archive paths."""
    record = ledger.read().openface.get(binding)
    if record is None or not record.enabled:
        raise PreservationHostError("openface_sharing_unknown")
    swarm = read_mapping(ledger, record)
    page = file_page(swarm, record, offset)
    return {
        "binding_id": binding,
        "files": page["files"],
        "next_offset": page["next_offset"],
    }


def file_page(
    swarm: SwarmTorrent, record: OpenFaceShare, offset: int
) -> dict[str, JsonValue]:
    """Page only the files actually held, keeping partial coverage explicit."""
    held = [
        item
        for item, obj in zip(swarm.files, record.objects, strict=True)
        if obj is not None
    ]
    page = held[offset : offset + 50]
    end = offset + len(page)
    return {
        "size_bytes": sum(item.size_bytes for item in held),
        "files": [{"path": f.path, "size_bytes": f.size_bytes} for f in page],
        "next_offset": end if end < len(held) else None,
    }


def revoke(ledger: MirrorLedger, binding: str | None) -> int:
    """Narrow authority even while paused or when the original metadata is lost."""
    if binding is None:
        withdraw_all(ledger)
    else:
        if binding not in ledger.read().openface:
            raise PreservationHostError("openface_sharing_unknown")
        withdraw(ledger, binding)
    return time.monotonic_ns()
