"""Post-quantum companion checks for a refreshed TUF repository.

Both of Skulk's TUF feeds, the model registry and the capability store, lay
out their post-quantum files the same way beneath the repository root:

- `pq/policy.json` and `pq/policy.json.mldsa`: the feed's signed policy;
- `metadata/<version>.<role>.json.mldsa`: one companion per role file, named
  by the role file's version. The timestamp's too: `timestamp.json` is
  replaced on every publication, but `<version>.timestamp.json.mldsa` is
  written once, before the timestamp it signs.

python-tuf verifies the classical signatures and writes the trusted role
files to its metadata directory first. This module then checks those exact
bytes. Every target, the catalog included, is bound to the checked targets
metadata by its hash, so checking the four role files covers the feed.

Callers hold their feed's refresh lock around the refresh and this check, so
two checks never race on one feed's state file.
"""

import hashlib
from collections.abc import Callable, MutableSet
from pathlib import Path
from typing import Final

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from tuf.api.exceptions import DownloadHTTPError
from tuf.ngclient.fetcher import FetcherInterface

from skulk.security.pq_companion import (
    MAX_COMPANION_BYTES,
    MAX_POLICY_BYTES,
    POLICY_COMPANION_PATH,
    POLICY_PATH,
    PqRole,
    PqRoot,
    companion_name,
)
from skulk.security.pq_feed import PqFeedGuard

TUF_ROLES: Final[tuple[PqRole, ...]] = ("root", "snapshot", "targets", "timestamp")
"""The TUF role files a feed's companions cover."""

VerifiedCompanions = MutableSet[tuple[int, str, str]]
"""Companions already verified: (policy version, served name, file SHA-256)."""


class _RoleVersion(BaseModel):
    """Minimal view of a TUF role file's signed version."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    version: int = Field(ge=1)


class _RoleFile(BaseModel):
    """Minimal envelope of a TUF role file."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    signed: _RoleVersion


def fetch_optional(
    fetcher: FetcherInterface, url: str, max_length: int
) -> bytes | None:
    """Fetch a post-quantum file, or None when it is absent or unreachable.

    Absence is normal until a feed publishes companions, and a failed fetch
    counts the same: the feed's policy decides whether it matters.
    """
    try:
        return fetcher.download_bytes(url, max_length)
    except DownloadHTTPError as error:
        if error.status_code != 404:
            logger.debug(f"post-quantum fetch of {url} answered {error.status_code}")
        return None
    except Exception as error:  # noqa: BLE001 - absence is decided by the policy
        logger.debug(f"post-quantum fetch of {url} failed: {error}")
        return None


def verify_tuf_companions(
    fetcher: FetcherInterface,
    *,
    root: PqRoot,
    state_path: Path,
    metadata_dir: Path,
    repository_url: str,
    verified: VerifiedCompanions,
    on_policy_accepted: Callable[[bytes, bytes], None] | None = None,
) -> tuple[bytes, bytes] | None:
    """Check a freshly refreshed TUF repository's role files against their companions.

    Args:
        fetcher: The fetcher the refresh used.
        root: The feed's embedded post-quantum root.
        state_path: The feed's private post-quantum state file.
        metadata_dir: python-tuf's metadata directory after `refresh()`.
        repository_url: The repository root, ending in a slash.
        verified: Companions this client already verified; a companion for
            the same bytes under the same policy version is not fetched again,
            and newly verified ones are added.
        on_policy_accepted: Called with the served policy and its companion as
            soon as the policy is accepted, before any role is checked, so a
            client can retain a policy whose floor has already advanced even
            when a role check then fails.

    Returns:
        The served policy and its companion when they were accepted, so a
        client can retain them for documents checked later under the policy's
        `publisher` role; None when no usable policy was served.

    Raises:
        PqRequiredError: The feed requires post-quantum signatures and a role
            file lacks a valid companion, or no usable policy was served.
        PqRollbackError: The feed served an older policy than one accepted.
    """
    guard = PqFeedGuard(root, state_path)
    policy_bytes = fetch_optional(
        fetcher, f"{repository_url}{POLICY_PATH}", MAX_POLICY_BYTES
    )
    policy_companion = fetch_optional(
        fetcher, f"{repository_url}{POLICY_COMPANION_PATH}", MAX_COMPANION_BYTES
    )
    decision = guard.accept_policy(policy_bytes, policy_companion)
    if (
        on_policy_accepted is not None
        and decision.policy is not None
        and policy_bytes is not None
        and policy_companion is not None
    ):
        on_policy_accepted(policy_bytes, policy_companion)
    policy_version = decision.policy.version if decision.policy is not None else 0
    for role in TUF_ROLES:
        if not guard.needs_companion(role):
            continue
        data = (metadata_dir / f"{role}.json").read_bytes()
        version = _RoleFile.model_validate_json(data, strict=False).signed.version
        name = f"{version}.{role}.json"
        memo = (policy_version, name, hashlib.sha256(data).hexdigest())
        if memo in verified:
            continue
        companion = fetch_optional(
            fetcher,
            f"{repository_url}metadata/{companion_name(name)}",
            MAX_COMPANION_BYTES,
        )
        if guard.check(role, name, data, companion).outcome == "verified":
            verified.add(memo)
    if decision.policy is None or policy_bytes is None or policy_companion is None:
        return None
    return policy_bytes, policy_companion
