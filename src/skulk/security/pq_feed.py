"""Per-feed post-quantum enforcement: policy floors, the required latch, outcomes.

A feed's signed policy (`skulk.security.pq_companion`) says whether its
companions are optional or required. This module decides what each check means
for an update and remembers, per feed, what the reader has already accepted:

- A policy `version` never goes down. A lower version is refused as a rollback.
- Once a reader accepts `required: true` for a feed, it keeps that forever,
  even if the policy later disappears, expires or says false again.
- While the feed is not required, a missing, expired or invalid policy or
  companion is reported and logged, and the classical signature alone decides.
  An invalid companion is still never trusted for anything.
- Once required, every one of those is a refusal (`PqRequiredError`). The
  caller keeps its last verified copy, exactly as for a failed classical check.

The decisions are pure functions over `PqFeedState`. `PqFeedGuard` adds the
one effect, persisting that state in a private file beside the feed's other
last-known-good files, so a restart cannot forget a floor or the latch.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, Literal, final

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from skulk.security.pq_companion import (
    PqCompanionError,
    PqPolicy,
    PqRole,
    PqRoot,
    verify_companion,
    verify_policy,
)
from skulk.utils.runtime_files import private_directory, read_private, write_private

STATE_FORMAT: Final = "skulk-pq-feed-state-v1"
_STATE_LIMIT: Final = 16 * 1024

PqOutcome = Literal[
    "verified",
    "no_policy",
    "policy_expired",
    "policy_invalid",
    "role_unassigned",
    "companion_missing",
    "companion_invalid",
]
"""What one post-quantum check found.

`verified` is the only outcome that adds assurance. Every other outcome is
reported while the feed is optional and refused once it is required, except
`role_unassigned`, which means the feed's policy covers no such role.
"""


class PqRequiredError(PqCompanionError):
    """A feed requires post-quantum signatures and a check did not verify."""


class PqRollbackError(PqCompanionError):
    """A feed served a policy older than one this reader already accepted."""


@final
class PqFeedState(BaseModel):
    """What a reader has accepted from one feed's policies, kept across restarts."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    format: Literal["skulk-pq-feed-state-v1"] = STATE_FORMAT
    feed: Annotated[str, Field(min_length=1)]
    highest_policy_version: Annotated[int, Field(ge=0)] = 0
    required: bool = Field(
        default=False,
        description="Latched once any accepted policy said required: true.",
    )


@final
@dataclass(frozen=True)
class PqPolicyDecision:
    """The result of reading one served policy."""

    state: PqFeedState
    """The state to keep after this policy."""
    policy: PqPolicy | None
    """The policy to check companions against, or None if none is usable."""
    outcome: PqOutcome
    detail: str


@final
@dataclass(frozen=True)
class PqCheckResult:
    """The result of one companion check."""

    outcome: PqOutcome
    enforced: bool
    """True when the feed was required, so anything but `verified` refused."""
    detail: str
    signers: frozenset[str] = frozenset()


def decide_policy(
    state: PqFeedState,
    root: PqRoot,
    policy_bytes: bytes | None,
    companion_bytes: bytes | None,
    now: datetime,
) -> PqPolicyDecision:
    """Decide which policy, if any, governs the feed after this fetch.

    Pure: it raises nothing for an optional feed and changes nothing on disk.

    Args:
        state: What the reader accepted before.
        root: The feed's embedded post-quantum root.
        policy_bytes: The served `pq/policy.json`, or None if it is absent.
        companion_bytes: The served `pq/policy.json.mldsa`, or None if absent.
        now: The current time, aware.

    Raises:
        PqRollbackError: The served policy is validly signed but older than
            one already accepted. This is refused whether or not the feed is
            required, because only a rollback attack produces it.
    """
    if policy_bytes is None or companion_bytes is None:
        return PqPolicyDecision(
            state, None, "no_policy", "the feed serves no post-quantum policy"
        )
    try:
        policy = verify_policy(policy_bytes, companion_bytes, root)
    except PqCompanionError as error:
        return PqPolicyDecision(state, None, "policy_invalid", str(error))
    if policy.version < state.highest_policy_version:
        raise PqRollbackError(
            f"{root.feed} served post-quantum policy version {policy.version}, "
            f"older than accepted version {state.highest_policy_version}"
        )
    if policy.is_expired(now):
        return PqPolicyDecision(
            state,
            None,
            "policy_expired",
            f"post-quantum policy version {policy.version} expired at {policy.expires}",
        )
    advanced = PqFeedState(
        feed=state.feed,
        highest_policy_version=policy.version,
        required=state.required or policy.required,
    )
    return PqPolicyDecision(
        advanced, policy, "verified", f"policy version {policy.version}"
    )


def check_document(
    state: PqFeedState,
    policy: PqPolicy | None,
    policy_outcome: PqOutcome,
    role: PqRole,
    name: str,
    file_bytes: bytes,
    companion_bytes: bytes | None,
) -> PqCheckResult:
    """Check one served document's companion under the governing policy.

    Pure. The caller raises or reports through `enforce`.

    Args:
        state: The feed state after the policy decision.
        policy: The governing policy, or None.
        policy_outcome: Why `policy` is None, when it is.
        role: The role whose keys must have signed the document.
        name: The served name the companion must bind.
        file_bytes: The exact served bytes.
        companion_bytes: The served companion, or None if absent.
    """
    if policy is None:
        return PqCheckResult(
            policy_outcome, state.required, f"no usable policy for {name}"
        )
    try:
        role_keys = policy.role_keys(role)
    except PqCompanionError as error:
        return PqCheckResult("policy_invalid", state.required, str(error))
    if role_keys is None:
        # A required feed that assigns no keys to a role has chosen not to
        # cover it; refusing here would make the latch unsatisfiable.
        return PqCheckResult(
            "role_unassigned", False, f"the policy assigns no {role} keys"
        )
    if companion_bytes is None:
        return PqCheckResult(
            "companion_missing", state.required, f"{name} has no companion"
        )
    trusted, threshold = role_keys
    try:
        signers = verify_companion(
            name, file_bytes, companion_bytes, trusted, threshold
        )
    except PqCompanionError as error:
        return PqCheckResult("companion_invalid", state.required, str(error))
    return PqCheckResult("verified", state.required, f"{name} verified", signers)


def enforce(feed: str, result: PqCheckResult) -> PqCheckResult:
    """Raise for a required feed's failed check; log an optional one.

    Raises:
        PqRequiredError: The feed is required and the check did not verify.
    """
    if result.outcome in ("verified", "role_unassigned"):
        return result
    if result.enforced:
        raise PqRequiredError(
            f"{feed} requires post-quantum signatures: {result.detail}"
        )
    if result.outcome == "no_policy":
        # The normal state of a feed that has not started publishing
        # companions; repeating it on every refresh would only be noise.
        logger.debug(f"{feed} post-quantum check skipped: {result.detail}")
    else:
        logger.warning(
            f"{feed} post-quantum check not satisfied (optional): {result.detail}"
        )
    return result


@final
class PqFeedGuard:
    """Apply one feed's post-quantum policy across fetches and restarts.

    Use one guard per feed refresh: call `accept_policy` once with the served
    policy files, then `check` for each document the refresh trusts. The state
    is written only after a policy is accepted, never for a refused one.
    """

    def __init__(
        self,
        root: PqRoot,
        state_path: Path,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """Bind the guard to a feed's embedded root and its state file.

        Args:
            root: The feed's embedded post-quantum root.
            state_path: A file in a private directory for this feed's state.
            clock: Returns the current aware time; injectable for tests.
        """
        self._root = root
        self._state_path = state_path
        self._clock = clock
        self._state = self._load_state()
        self._policy: PqPolicy | None = None
        self._policy_outcome: PqOutcome = "no_policy"

    @property
    def state(self) -> PqFeedState:
        """The state the guard currently holds."""
        return self._state

    @property
    def required(self) -> bool:
        """Whether this feed requires post-quantum signatures."""
        return self._state.required

    def needs_companion(self, role: PqRole) -> bool:
        """Whether checking `role` can change the outcome, so its companion is worth fetching.

        False when the accepted policy assigns the role no keys, or when the
        feed has no usable policy and is optional (the check would only report
        the missing policy again). A required feed with no usable policy has
        already refused in `accept_policy`.
        """
        if self._policy is None:
            return self._state.required
        try:
            return self._policy.role_keys(role) is not None
        except PqCompanionError:
            return True

    def accept_policy(
        self, policy_bytes: bytes | None, companion_bytes: bytes | None
    ) -> PqPolicyDecision:
        """Read the served policy, persist any advance, and enforce the latch.

        Raises:
            PqRollbackError: The served policy is older than one accepted.
            PqRequiredError: The feed is required and no usable policy was served.
            OSError: The advanced state could not be written.
        """
        decision = decide_policy(
            self._state, self._root, policy_bytes, companion_bytes, self._clock()
        )
        if decision.state != self._state:
            self._write_state(decision.state)
        self._state = decision.state
        self._policy = decision.policy
        self._policy_outcome = decision.outcome
        if decision.policy is None:
            enforce(
                self._root.feed,
                PqCheckResult(decision.outcome, self._state.required, decision.detail),
            )
        return decision

    def check(
        self, role: PqRole, name: str, file_bytes: bytes, companion_bytes: bytes | None
    ) -> PqCheckResult:
        """Check one document under the accepted policy and enforce the result.

        Raises:
            PqRequiredError: The feed is required and the check did not verify.
        """
        result = check_document(
            self._state,
            self._policy,
            self._policy_outcome,
            role,
            name,
            file_bytes,
            companion_bytes,
        )
        return enforce(self._root.feed, result)

    def _load_state(self) -> PqFeedState:
        empty = PqFeedState(feed=self._root.feed)
        try:
            data = read_private(self._state_path, _STATE_LIMIT)
        except FileNotFoundError:
            return empty
        try:
            state = PqFeedState.model_validate(json.loads(data))
        except (ValueError, ValidationError) as error:
            # A damaged state file must not silently drop a required latch.
            raise PqCompanionError(
                f"post-quantum state for {self._root.feed} is unreadable: {self._state_path}"
            ) from error
        if state.feed != self._root.feed:
            raise PqCompanionError(
                f"post-quantum state at {self._state_path} is for another feed"
            )
        return state

    def _write_state(self, state: PqFeedState) -> None:
        private_directory(self._state_path.parent)
        write_private(
            self._state_path, (state.model_dump_json(indent=2) + "\n").encode()
        )
