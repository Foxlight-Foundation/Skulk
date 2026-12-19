"""Process-local, election-scoped evidence for the opt-in compatibility reader.

Registration rides the existing opaque capability set so a mixed reader can
still decode telemetry. Local receipt and retirement state never go on wire.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from uuid import UUID, uuid4

from skulk.shared.types.common import NodeId, SessionId
from skulk.shared.types.engine_pins import EnginePackagePinMap
from skulk.shared.version import get_skulk_version

if TYPE_CHECKING:
    from skulk.shared.types.profiling import NodeResources

PROFILE_READER: Final = "host:compatibility-v1"
_PREFIX = PROFILE_READER + ":"
_VERSION = re.compile(
    r"(0|[1-9][0-9]{0,5})[.](0|[1-9][0-9]{0,5})[.](0|[1-9][0-9]{0,5})"
)
_TOKEN = re.compile(r"([0-9a-f]{32}):([0-9a-f]{32}):([0-9a-f]{32}):([0-9]{1,20})")
_TTL = 60


def enabled_version() -> str | None:
    """Require a deliberate opt-in to this exact, final installed release."""
    value = os.environ.get("SKULK_ENGINE_PROFILE_VERSION", "")
    if not _VERSION.fullmatch(value) or value != get_skulk_version():
        return None
    if not (2, 6, 1) <= tuple(map(int, value.split("."))) < (3, 0, 0):
        return None
    return value


def _fingerprint(*fields: str) -> str:
    return hashlib.sha256("\0".join(fields).encode()).hexdigest()[:32]


def stable_class(value: str) -> str:
    """Only the heartbeat counter changes across refresh of the same reader."""
    return value.rsplit(":", 1)[0] if value.startswith(_PREFIX) else value


@dataclass(frozen=True, slots=True)
class Registration:
    """A single installation and process boot bound to one node and election session."""

    installation: str
    boot: str
    session: str


class ReaderRoster:
    """Local evidence shared with copied placement snapshots for invalidation."""

    def __init__(self) -> None:
        self.session: SessionId | None = None
        self.installation: UUID | None = None
        self.boot = uuid4().hex
        self._advertiser: NodeId | None = None
        self.current: dict[NodeId, Registration] = {}
        self.retired: set[tuple[NodeId, str]] = set()
        self.last: dict[NodeId, int] = {}
        self.received: dict[NodeId, int] = {}
        self.members: set[NodeId] = set()
        self.installations: dict[NodeId, str] = {}
        self.identity: dict[NodeId, tuple[str, str, int]] = {}
        self.memory: dict[NodeId, int] = {}
        self.conflicts: set[NodeId] = set()
        self._bindings: dict[NodeId, tuple[str, str]] = {}

    def elect(self, session: SessionId) -> None:
        """Invalidate the prior session’s live evidence when the elected session changes."""
        if self.session == session:
            return
        self.session = session
        self.current.clear()
        # Registration tokens already bind the election. Keep installation
        # history for pin recovery, but re-establish boots in the new session.
        self._bindings.clear()
        self.conflicts.clear()
        self.last.clear()
        self.retired.clear()
        self.received.clear()
        self.identity.clear()
        self.memory.clear()

    def retire(self, node: NodeId) -> None:
        """Withdraw a node and fence delayed reports from its boot until a new registration."""
        # A live process can receive its own timeout after a partition. Renew
        # its registration even if the last local advertisement never echoed.
        if node == self._advertiser or self.local_reader(node):
            self.retired.add((node, self.boot))
            self.boot = uuid4().hex
            self._advertiser = None
        self.current.pop(node, None)
        self.members.discard(node)
        self.received.pop(node, None)
        self.last.pop(node, None)
        self.conflicts.discard(node)
        if binding := self._bindings.pop(node, None):
            self.retired.add((node, binding[1]))
            # A duplicate registration must publish again after the older one leaves.
            for peer, other in tuple(self.current.items()):
                if other.installation == binding[0]:
                    self.current.pop(peer, None)
        self.identity.pop(node, None)
        self.memory.pop(node, None)

    def identify(
        self, node: NodeId, installation: UUID | None, version: str, now: int
    ) -> None:
        """Record a worker’s installation and release at local receipt time, or withdraw its proof."""
        if not enabled_version() or not self.session:
            return
        self.members.add(node)
        if installation is None or installation.version != 4:
            self.identity.pop(node, None)
            return
        key = _fingerprint(installation.hex)
        if self.installations.setdefault(node, key) != key:
            self.conflicts.add(node)
        self.identity[node] = key, version, now

    def _epoch(self, node: NodeId, version: str) -> str:
        assert self.session is not None
        return _fingerprint(
            str(node),
            self.session.master_node_id,
            str(self.session.election_clock),
            version,
        )

    def advertise(self, node: NodeId, row: NodeResources) -> NodeResources:
        """Add this node’s current registration to a copy of the resource report when enabled."""
        version = enabled_version()
        if not version or not self.session or not self.installation:
            return row
        if self.installation.version != 4:
            return row
        self._advertiser = node
        registration = f"{_PREFIX}{_fingerprint(self.installation.hex)}:{self.boot}:{self._epoch(node, version)}:{time.monotonic_ns()}"
        # Reusing a resource snapshot must not publish two boot tokens.
        classes = frozenset(
            tag for tag in row.hardware_classes if not tag.startswith(_PREFIX)
        )
        return row.model_copy(
            update={"hardware_classes": classes | {PROFILE_READER, registration}}
        )

    def observe(
        self, node: NodeId, row: NodeResources, now: int
    ) -> NodeResources | None:
        """Bind a report to local receipt time and update registration history.

        Return the report with local evidence, a legacy report without evidence,
        or None for a replay, retired boot or conflicting registration."""
        version = enabled_version()
        if not version or not self.session:
            self.current.pop(node, None)
            return row
        tokens = [
            tag[len(_PREFIX) :]
            for tag in row.hardware_classes
            if tag.startswith(_PREFIX)
        ]
        token = _TOKEN.fullmatch(tokens[0]) if len(tokens) == 1 else None
        # A delayed report from a past election cannot replace fresh resources
        # or withdraw a registration already accepted in this election.
        if token and (
            token[3] != self._epoch(node, version) or (node, token[2]) in self.retired
        ):
            return None
        self.members.add(node)
        if not token or PROFILE_READER not in row.hardware_classes:
            self.current.pop(node, None)
            return row
        registration = Registration(token[1], token[2], token[3])
        binding = (registration.installation, registration.boot)
        if (
            self.installations.setdefault(node, registration.installation)
            != registration.installation
            or self._bindings.setdefault(node, binding) != binding
        ):
            self.conflicts.add(node)
        if node in self.conflicts:
            self.current.pop(node, None)
            return None
        counter = int(token[4])
        if counter <= self.last.get(node, -1):
            return None
        self.last[node] = counter
        self.received[node] = now
        self.current[node] = registration
        return row.observed_at(now, roster=self)

    def local_reader(self, node: NodeId) -> bool:
        """Return whether this process owns the current registration for the given node."""
        current = self.current.get(node)
        return bool(
            current
            and self.installation
            and current.boot == self.boot
            and current.installation == _fingerprint(self.installation.hex)
        )

    def prior_revision(
        self, node: NodeId, slot: str, pins: EnginePackagePinMap | None
    ) -> int:
        """A previous installation policy can veto use but never select a digest.

        Cold readers lack a trustworthy alias map. Hold a previously unseen slot
        until an operator sets or clears it explicitly under the fresh identity.
        """
        if not pins or node not in self.current or not enabled_version():
            return 0
        installation = self.installations[node]
        direct = pins.get(node, {}).get(slot)
        return max(
            (
                row[slot].revision
                for previous, row in pins.items()
                if previous != node
                and slot in row
                and (
                    self.installations.get(previous) == installation
                    or (direct is None and previous not in self.installations)
                )
            ),
            default=0,
        )

    def needs_rebind(
        self, node: NodeId, slot: str, pins: EnginePackagePinMap | None
    ) -> bool:
        """Check whether a predecessor’s revision still requires explicit operator reconciliation."""
        prior = self.prior_revision(node, slot, pins)
        pin = pins.get(node, {}).get(slot) if pins else None
        return prior > 0 and (not pin or pin.revision <= prior)

    def deadline(self, node: NodeId, row: NodeResources, now: int) -> int | None:
        """Return the earliest local expiry for a current report or None if proof is incomplete."""
        version = enabled_version()
        registered = self.current.get(node)
        received = row.profile_received_at
        if (
            not version
            or not self.session
            or not registered
            or node in self.conflicts
            or received is None
            or PROFILE_READER not in row.hardware_classes
            or registered.session != self._epoch(node, version)
        ):
            return None
        token = f"{_PREFIX}{registered.installation}:{registered.boot}:{registered.session}:{self.last[node]}"
        if (
            token not in row.hardware_classes
            or sum(tag.startswith(_PREFIX) for tag in row.hardware_classes) != 1
        ):
            return None
        evidence = [received, self.received.get(node, -1)]
        if row.participation not in ("management", "capability"):
            identity = self.identity.get(node)
            memory = self.memory.get(node)
            if (
                not identity
                or identity[:2] != (registered.installation, version)
                or memory is None
            ):
                return None
            evidence.extend((identity[2], memory))
        return (
            min(evidence) + _TTL if all(t <= now < t + _TTL for t in evidence) else None
        )
