"""Operator-only bridge to Sovereign's private search and download owner."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Literal, final

from foxlight_model_preservation.input_resolver import resolve_input
from foxlight_model_preservation.local_host.owner import LocalOwner
from foxlight_model_preservation.models import PreservationError
from pydantic import Field, JsonValue

from skulk.store.preservation_contracts import Digest, PreservationContract
from skulk.store.preservation_io import PreservationIO
from skulk.store.preservation_journal import PreservationHostError


class FindRequest(PreservationContract):
    """An explicit subset of Sovereign controls. No filesystem or publishing authority."""

    schema_version: Literal["sovereign.find.v1"]
    owner_id: Digest
    action: Literal[
        "find-page",
        "search",
        "refresh",
        "copy-search",
        "resolve-input",
        "hub-consent",
        "hub-search",
        "hub-review",
        "pirate-face-consent",
        "pirate-face-search",
        "pirate-face-review",
        "pirate-face-swarm",
        "pirate-face-rescue",
        "sovereign-swarm",
        "held-search",
        "held-refresh",
        "openface-search",
        "openface-review",
        "openface-link",
        "openface-source",
        "openface-swarm",
        "openface-tracker",
        "pirate-face-tracker",
        "browse-sources",
        "openface-cancel",
        "plan",
        "start",
        "cancel",
        "job-read",
    ]
    input: dict[str, JsonValue] = Field(max_length=24)


_PAGE = frozenset(
    {
        "copies",
        "copy_count",
        "jobs",
        "active_count",
        "next_offset",
        "hub_search",
        "pirate_face_search",
        "pirate_face_swarm",
        "sovereign_swarm",
        "openface_swarm",
        "openface_tracker",
        "pirate_face_tracker",
        "source_choice_pending",
        "openface_search",
        "openface_discovery",
        "openface_links",
        "openface_source",
        "openface_source_error",
    }
)


@final
class SovereignFind:
    """Single host-owned writer. Stop and observations have independent capacity."""

    def __init__(self, root: Path) -> None:
        self._home = root / "sovereign-find"
        self._owner: LocalOwner | None = None
        self._gate = asyncio.Lock()
        self._closing = False
        self._work = PreservationIO()
        self._controls = PreservationIO()
        self._reviews: dict[tuple[str, str], float] = {}

    async def close(self) -> None:
        """Drain accepted controls before releasing the owner and its job journal."""
        self._closing = True
        async with self._gate:
            await self._work.close()
            await self._controls.close()
            if self._owner is not None:
                await asyncio.to_thread(self._owner.close)
                self._owner = None

    async def request(self, request: FindRequest) -> dict[str, JsonValue]:
        """Keep reviewed selections local to the calling capability across retries."""
        action, body = request.action, request.input
        if len(request.model_dump_json().encode()) > 70_000:
            raise PreservationHostError("invalid_control")
        if action == "openface-source" and set(body) != {"enabled"}:
            raise PreservationHostError("invalid_control")
        if (
            action == "plan"
            and set(body) != {"resume_job_id"}
            and not (
                body.get("kind") == "receive"
                and (
                    set(body) == {"kind", "catalog_id", "card_id"}
                    or body.get("origin") in ("hub", "mirror", "pirateface", "openface")
                )
            )
        ):
            raise PreservationHostError("invalid_control")
        try:
            async with self._gate:
                if self._closing:
                    raise PreservationHostError("preservation_host_closed")
                if self._owner is None:
                    self._owner = await self._work.run(
                        lambda: LocalOwner(self._home),
                        discard=lambda owner: owner.close(),
                    )
                owner = self._owner
            if (
                action == "start"
                and self._reviews.get((request.owner_id, str(body.get("plan_id"))), 0)
                <= time.monotonic()
            ):
                raise PreservationHostError("plan_changed")
            pool = (
                self._controls
                if action
                in (
                    "find-page",
                    "cancel",
                    "openface-cancel",
                    "job-read",
                    "copy-search",
                    "search",
                )
                else self._work
            )
            result = await pool.run(lambda: self._control(owner, request))
            if len(json.dumps(result, ensure_ascii=False).encode()) > 512 * 1024:
                raise PreservationHostError("host_response_too_large")
            if action == "plan":
                plan = result.get("plan_id")
                if not isinstance(plan, str) or result.get("kind") != "receive":
                    raise PreservationHostError("invalid_control")
                while len(self._reviews) >= 128:
                    del self._reviews[next(iter(self._reviews))]
                self._reviews[request.owner_id, plan] = time.monotonic() + 600
            return result
        except PreservationError as error:
            code = str(error)
            raise PreservationHostError(
                code if re.fullmatch("[a-z_]{1,79}", code) else "invalid_control"
            ) from error

    @staticmethod
    def _control(owner: LocalOwner, request: FindRequest) -> dict[str, JsonValue]:
        action, body = request.action, request.input
        if action == "find-page":
            offset = body.get("offset", 0)
            if set(body) - {"offset"} or type(offset) is not int:
                raise PreservationHostError("invalid_control")
            page = owner.read(offset)
            library = page.get("library")
            return {
                **{key: value for key, value in page.items() if key in _PAGE},
                "library": {
                    "available": isinstance(library, dict)
                    and library.get("available") is True
                },
            }
        if action == "resolve-input":
            query = body.get("query")
            if set(body) != {"query"} or not isinstance(query, str):
                raise PreservationHostError("invalid_control")
            return resolve_input(query, check_filesystem=False).view()
        return owner.control(action, body)
