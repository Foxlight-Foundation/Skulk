"""Operator-only bridge to Sovereign's private search and download owner."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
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

    def __init__(
        self,
        root: Path,
        destination: Callable[[], tuple[str, Path | None]],
        setup_lock: asyncio.Lock,
    ) -> None:
        self._destination = destination
        self._setup_lock = setup_lock
        self._saving = asyncio.Lock()
        self._home = root.absolute() / "sovereign-find"
        self._owner: LocalOwner | None = None
        self._gate = asyncio.Lock()
        self._closing = False
        self._work = PreservationIO()
        self._controls = PreservationIO()
        self._reviews: dict[tuple[str, str], tuple[float, str]] = {}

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
            if action in ("plan", "start"):
                # A folder switch cannot interleave with another review or start.
                # Observation and cancellation stay independent of slow storage.
                async with self._saving:
                    if action == "start":
                        # Hold the storage setting still from the final check
                        # through job admission, never through the download.
                        async with self._setup_lock:
                            return await self._work.run(
                                lambda: self._save(owner, request)
                            )
                    return await self._work.run(lambda: self._save(owner, request))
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
            return self._bounded(result)
        except PreservationError as error:
            code = str(error)
            raise PreservationHostError(
                code if re.fullmatch("[a-z_]{1,79}", code) else "invalid_control"
            ) from error

    @staticmethod
    def _bounded(result: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if len(json.dumps(result, ensure_ascii=False).encode()) > 512 * 1024:
            raise PreservationHostError("host_response_too_large")
        return result

    def _select_library(self, owner: LocalOwner, folder: Path | None) -> None:
        """Bind the existing writer to enrolled storage, keeping prior copies readable."""
        library = owner.library
        settings = library.settings()
        current = Path(settings.current.path) if settings.current else None
        if folder == current:
            return
        if owner.read()["active_count"]:
            raise PreservationHostError("store_busy_try_again")
        if folder is None:
            library.use_home()
            return
        previous = next(
            (item for item in settings.previous if Path(item.path) == folder), None
        )
        review = library.review(str(folder))
        if (
            self._destination()[1] != folder
            or review["path"] != str(folder)
            or (
                previous is not None
                and (
                    review["identity"] != list(previous.identity)
                    or not review["reattach"]
                )
            )
        ):
            raise PreservationHostError("archive_identity_changed")
        library.setup(str(review["review_id"]))

    def _save(self, owner: LocalOwner, request: FindRequest) -> dict[str, JsonValue]:
        """Bind each review to its actual destination without exposing host paths."""
        if request.action == "start":
            key = request.owner_id, str(request.input.get("plan_id"))
            review = self._reviews.get(key)
            if review is None or review[0] <= time.monotonic():
                raise PreservationHostError("plan_changed")
            identity, folder = self._destination()
            if review[1] != identity or owner.library.root() != (folder or self._home):
                raise PreservationHostError("storage_review_changed")
            return self._bounded(owner.control("start", request.input))

        identity, folder = self._destination()
        self._select_library(owner, folder)
        if owner.library.root() != (folder or self._home):
            raise PreservationHostError("storage_review_changed")
        result = owner.control("plan", request.input)
        if self._destination() != (identity, folder):
            raise PreservationHostError("storage_review_changed")
        plan = result.get("plan_id")
        if not isinstance(plan, str) or result.get("kind") != "receive":
            raise PreservationHostError("invalid_control")
        result["location_id"] = identity
        self._bounded(result)
        key = request.owner_id, plan
        previous = self._reviews.get(key)
        if previous and previous[1] != identity and previous[0] > time.monotonic():
            raise PreservationHostError("storage_review_changed")
        while len(self._reviews) >= 128:
            del self._reviews[next(iter(self._reviews))]
        self._reviews[key] = time.monotonic() + 600, identity
        return result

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
