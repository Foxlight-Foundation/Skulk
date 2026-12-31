"""Post-quantum companion signatures and the signed feed policy (reader side).

Skulk's signed feeds (the model registry, the capability store and the
documents the store's publishers sign) are signed with Ed25519 or ECDSA P-256.
Released Skulk versions must keep reading those feeds unchanged, so the
ML-DSA-65 signatures do not go inside the signed files. Each signed file gets
a sibling `<file>.mldsa` companion, and each feed publishes a policy,
`pq/policy.json`, that names the post-quantum keys allowed to sign each role.
The policy is itself signed (`pq/policy.json.mldsa`) by the feed's offline
post-quantum root key, whose public half ships with Skulk in `pq_roots/`.

The format is `foxlight-pq-companion-v1`. The registry and the capability
store publish it, and both sides check the same test vectors.

A companion signs these exact bytes, under the FIPS 204 context string of its
purpose (companion signatures and the policy use different contexts, so a
signature never crosses purposes)::

    foxlight-pq-companion-v1 \\n <served name> \\n <exact served file bytes>

This module only parses and verifies. Whether a failed check refuses an update
or is only reported is decided per feed in `skulk.security.pq_feed`.
"""

import base64
import binascii
import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import resources
from typing import Annotated, Final, Literal, final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
from pydantic import BaseModel, ConfigDict, Field, ValidationError

COMPANION_FORMAT: Final = "foxlight-pq-companion-v1"
POLICY_FORMAT: Final = "foxlight-pq-policy-v1"
ROOT_FORMAT: Final = "skulk-pq-root-v1"
ALGORITHM: Final = "ml-dsa-65"
COMPANION_SUFFIX: Final = ".mldsa"
POLICY_PATH: Final = "pq/policy.json"
"""Where a feed serves its policy, relative to the feed root."""
POLICY_COMPANION_PATH: Final = POLICY_PATH + COMPANION_SUFFIX

MAX_COMPANION_BYTES: Final = 256 * 1024
"""Upper bound for one companion; a 3,309-byte signature is about 4.7 KB here."""
MAX_POLICY_BYTES: Final = 256 * 1024
"""Upper bound for one policy document."""
PUBLIC_KEY_BYTES: Final = 1952
"""Length of a raw ML-DSA-65 public key."""

PqContext = Literal["companion", "policy"]
"""What a signature is for, which selects its FIPS 204 context string."""

PqRole = Literal["root", "targets", "snapshot", "timestamp", "publisher"]
"""A signing role a policy can assign post-quantum keys to.

`root`, `targets`, `snapshot` and `timestamp` cover a feed's TUF metadata.
`publisher` covers documents signed outside TUF: catalogs, runtime releases,
engine manifests and the engine index.
"""

PqFeed = Literal["registry", "store"]
"""The feeds whose post-quantum root keys ship with Skulk."""

_CONTEXTS: Final[Mapping[PqContext, bytes]] = {
    "companion": COMPANION_FORMAT.encode(),
    "policy": POLICY_FORMAT.encode(),
}


class PqCompanionError(ValueError):
    """A companion, policy or root key file is malformed or not signed enough."""


def context_bytes(context: PqContext) -> bytes:
    """Return the FIPS 204 context string for one signature purpose."""
    return _CONTEXTS[context]


def keyid(raw_public_key: bytes) -> str:
    """Return the key ID of a raw public key: its lowercase hex SHA-256."""
    return hashlib.sha256(raw_public_key).hexdigest()


def companion_name(name: str) -> str:
    """Return the served name of the companion for the file served as `name`."""
    return name + COMPANION_SUFFIX


def signed_message(name: str, file_bytes: bytes) -> bytes:
    """Return the exact bytes a companion signature covers.

    The served name is bound into the message, so a valid companion for one
    file (a snapshot) can never be presented for another (targets).

    Raises:
        PqCompanionError: `name` is empty or not a single-line ASCII path.
    """
    if not name or "\n" in name or not name.isascii():
        raise PqCompanionError("companion names are single-line ASCII paths")
    return COMPANION_FORMAT.encode() + b"\n" + name.encode("ascii") + b"\n" + file_bytes


def public_key_from_base64(encoded: str) -> MLDSA65PublicKey:
    """Load a base64 raw ML-DSA-65 public key.

    Raises:
        PqCompanionError: The text is not base64 of a 1,952-byte key.
    """
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise PqCompanionError("a post-quantum public key is not base64") from error
    if len(raw) != PUBLIC_KEY_BYTES:
        raise PqCompanionError("an ML-DSA-65 public key is 1952 bytes")
    return MLDSA65PublicKey.from_public_bytes(raw)


class _CompanionEntry(BaseModel):
    """One signature as written. Entries of other algorithms parse and are skipped."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    algorithm: str
    keyid: str
    sig: str


class _CompanionDocument(BaseModel):
    """A companion file. Fields a later format adds are ignored, never trusted."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    format: Literal["foxlight-pq-companion-v1"]
    name: str
    signatures: list[_CompanionEntry]


def verify_companion(
    name: str,
    file_bytes: bytes,
    companion: bytes,
    trusted: Mapping[str, MLDSA65PublicKey],
    threshold: int,
    *,
    context: PqContext = "companion",
) -> frozenset[str]:
    """Require `threshold` distinct trusted keys to have signed `file_bytes`.

    Signatures by unknown keys or in unknown algorithms are ignored, never
    trusted, and a key that signs twice counts once.

    Args:
        name: The served name of the signed file, which the companion must name.
        file_bytes: The exact bytes that were served.
        companion: The companion document's bytes.
        trusted: The keys allowed to sign, by key ID.
        threshold: How many distinct trusted keys must have signed.
        context: The purpose the signatures were made for.

    Returns:
        The key IDs whose signatures verified.

    Raises:
        PqCompanionError: The companion is malformed, names another file, or
            carries fewer than `threshold` valid trusted signatures.
    """
    if threshold < 1:
        raise PqCompanionError("a companion threshold must be at least 1")
    if len(companion) > MAX_COMPANION_BYTES:
        raise PqCompanionError(f"the companion for {name} is too large")
    try:
        document = _CompanionDocument.model_validate_json(companion)
    except ValidationError as error:
        raise PqCompanionError(f"the companion for {name} is not valid") from error
    if document.name != name:
        raise PqCompanionError(f"the companion offered for {name} is for another file")
    message = signed_message(name, file_bytes)
    signature_context = context_bytes(context)
    valid: set[str] = set()
    for entry in document.signatures:
        public_key = trusted.get(entry.keyid)
        if entry.algorithm != ALGORITHM or public_key is None or entry.keyid in valid:
            continue
        try:
            signature = base64.b64decode(entry.sig, validate=True)
            public_key.verify(signature, message, signature_context)
        except (InvalidSignature, binascii.Error, ValueError):
            continue
        valid.add(entry.keyid)
    if len(valid) < threshold:
        raise PqCompanionError(
            f"{name} has {len(valid)} valid post-quantum signatures, needs {threshold}"
        )
    return frozenset(valid)


class PolicyKey(BaseModel):
    """One post-quantum public key a policy defines."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    algorithm: str = Field(description="Signature algorithm; only ml-dsa-65 is read.")
    public: str = Field(description="Base64 of the raw public key.")


class PolicyRole(BaseModel):
    """The keys and threshold for one signing role."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    keyids: Annotated[list[str], Field(min_length=1)]
    threshold: Annotated[int, Field(ge=1)]


class PolicyRoles(BaseModel):
    """The roles a feed's policy assigns post-quantum keys to.

    A role the policy leaves out has no post-quantum check for that feed.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    root: PolicyRole
    targets: PolicyRole
    snapshot: PolicyRole
    timestamp: PolicyRole | None = None
    publisher: PolicyRole | None = None


@final
class PqPolicy(BaseModel):
    """A feed's signed post-quantum policy (`pq/policy.json`).

    Unknown fields are ignored so a later publisher can add one without
    cutting off this reader. None can loosen a check: the policy is only ever
    read for the fields below.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    format: Literal["foxlight-pq-policy-v1"]
    feed: Annotated[str, Field(min_length=1)]
    version: Annotated[int, Field(ge=1)]
    expires: str = Field(
        description="RFC 3339 UTC time, for example 2030-01-01T00:00:00Z."
    )
    required: bool = Field(
        description=(
            "Whether readers must refuse feed documents without valid companions. "
            "Once a reader accepts true it keeps it."
        )
    )
    keys: dict[str, PolicyKey]
    roles: PolicyRoles

    def expires_at(self) -> datetime:
        """Return the expiry as an aware UTC datetime.

        Raises:
            PqCompanionError: The expiry is not an RFC 3339 time with a zone.
        """
        try:
            parsed = datetime.fromisoformat(self.expires)
        except ValueError as error:
            raise PqCompanionError(
                "the policy expiry is not an RFC 3339 time"
            ) from error
        if parsed.tzinfo is None:
            raise PqCompanionError("the policy expiry has no time zone")
        return parsed.astimezone(UTC)

    def is_expired(self, now: datetime) -> bool:
        """Return whether the policy has expired at `now`."""
        return now >= self.expires_at()

    def role_keys(self, role: PqRole) -> tuple[dict[str, MLDSA65PublicKey], int] | None:
        """Return the trusted keys and threshold for `role`, or None if unassigned.

        Raises:
            PqCompanionError: The role names a key the policy does not define,
                or a key in another algorithm.
        """
        roles_by_name: dict[PqRole, PolicyRole | None] = {
            "root": self.roles.root,
            "targets": self.roles.targets,
            "snapshot": self.roles.snapshot,
            "timestamp": self.roles.timestamp,
            "publisher": self.roles.publisher,
        }
        role_policy = roles_by_name[role]
        if role_policy is None:
            return None
        trusted: dict[str, MLDSA65PublicKey] = {}
        for role_keyid in role_policy.keyids:
            entry = self.keys.get(role_keyid)
            if entry is None:
                raise PqCompanionError(
                    f"the {role} role names undefined key {role_keyid}"
                )
            if entry.algorithm != ALGORITHM:
                raise PqCompanionError(f"the {role} role names a non-{ALGORITHM} key")
            trusted[role_keyid] = public_key_from_base64(entry.public)
        if role_policy.threshold > len(trusted):
            raise PqCompanionError(f"the {role} role's threshold cannot be met")
        return trusted, role_policy.threshold


def parse_policy(data: bytes) -> PqPolicy:
    """Parse a policy document and check its keys are self-consistent.

    Raises:
        PqCompanionError: The document is too large or not a valid policy.
    """
    if len(data) > MAX_POLICY_BYTES:
        raise PqCompanionError("the post-quantum policy is too large")
    try:
        policy = PqPolicy.model_validate_json(data)
    except ValidationError as error:
        raise PqCompanionError("not a valid post-quantum policy") from error
    policy.expires_at()
    for policy_keyid, entry in policy.keys.items():
        if entry.algorithm != ALGORITHM:
            continue
        public_key = public_key_from_base64(entry.public)
        if keyid(public_key.public_bytes_raw()) != policy_keyid:
            raise PqCompanionError(
                f"policy key {policy_keyid} does not match its public key"
            )
    for role in ("root", "targets", "snapshot", "timestamp", "publisher"):
        policy.role_keys(role)
    return policy


@final
class PqRoot(BaseModel):
    """A feed's offline post-quantum root keys, as embedded in Skulk."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    format: Literal["skulk-pq-root-v1"]
    feed: Annotated[str, Field(min_length=1)]
    threshold: Annotated[int, Field(ge=1)]
    keys: dict[str, PolicyKey]

    def trusted_keys(self) -> dict[str, MLDSA65PublicKey]:
        """Return the root's public keys by key ID.

        Raises:
            PqCompanionError: A key ID does not match its key, or the threshold
                exceeds the number of keys.
        """
        trusted: dict[str, MLDSA65PublicKey] = {}
        for root_keyid, entry in self.keys.items():
            if entry.algorithm != ALGORITHM:
                raise PqCompanionError(
                    f"embedded root key {root_keyid} is not {ALGORITHM}"
                )
            public_key = public_key_from_base64(entry.public)
            if keyid(public_key.public_bytes_raw()) != root_keyid:
                raise PqCompanionError(f"embedded root key {root_keyid} does not match")
            trusted[root_keyid] = public_key
        if self.threshold > len(trusted):
            raise PqCompanionError("the embedded root's threshold cannot be met")
        return trusted


def load_embedded_root(feed: PqFeed) -> PqRoot:
    """Load the post-quantum root keys Skulk ships for `feed`.

    Raises:
        PqCompanionError: The embedded file is missing or invalid, which is a
            packaging fault.
    """
    try:
        data = (
            resources.files("skulk.security")
            .joinpath(f"pq_roots/{feed}.json")
            .read_bytes()
        )
        root = PqRoot.model_validate(json.loads(data))
    except (OSError, ValueError, ValidationError) as error:
        raise PqCompanionError(
            f"the embedded {feed} post-quantum root is unreadable"
        ) from error
    root.trusted_keys()
    return root


def verify_policy(policy: bytes, policy_companion: bytes, root: PqRoot) -> PqPolicy:
    """Verify a feed's policy against its offline root keys and parse it.

    Args:
        policy: The served `pq/policy.json` bytes.
        policy_companion: The served `pq/policy.json.mldsa` bytes.
        root: The feed's embedded post-quantum root.

    Returns:
        The verified policy. Expiry and version floors are the caller's to
        apply (see `skulk.security.pq_feed`).

    Raises:
        PqCompanionError: The signature is insufficient, the document is
            invalid, or it names another feed.
    """
    verify_companion(
        POLICY_PATH,
        policy,
        policy_companion,
        root.trusted_keys(),
        root.threshold,
        context="policy",
    )
    parsed = parse_policy(policy)
    if parsed.feed != root.feed:
        raise PqCompanionError(f"the policy is for {parsed.feed}, not {root.feed}")
    return parsed
