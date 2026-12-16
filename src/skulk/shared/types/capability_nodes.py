"""Operator-visible summaries of the capability nodes a host runs.

A capability node is a managed extension child (a plugin bundle installed on
one Skulk host) that may expose its own user interface. The dashboard shows
each one as a satellite of its host in the topology graph and opens its
surfaces and actions from a flyout. This module holds the bounded, credential
free summary a host gossips for that purpose; the host's extension surface
publishes it, the telemetry plane carries it, and ``GET /state`` projects it.

Nothing here is a control-plane record. A summary is a last-write-wins
telemetry reading and disappears with its host.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from ipaddress import ip_address
from typing import Literal, cast
from urllib.parse import parse_qsl, urlsplit

from pydantic import Field, JsonValue, field_validator, model_validator

from skulk.utils.pydantic_ext import FrozenModel

MAX_CAPABILITY_NODES_PER_HOST = 16
"""Upper bound on summaries one host publishes in a single reading."""

MAX_CAPABILITY_NODE_SURFACES = 4
"""Upper bound on surfaces one capability node advertises."""

MAX_CAPABILITY_NODE_ACTIONS = 8
"""Upper bound on actions one capability node advertises."""

MAX_ACTION_PAYLOAD_BYTES = 4096

CAPABILITY_NODES_STALE_AFTER_SECONDS = 90.0
"""Age after which a host's last capability-node reading no longer counts.

A live host republishes a non-empty snapshot every thirty seconds, so three
missed intervals mean the summaries are gone or the host is silent; either
way a peer that missed the single empty withdrawal reading must not keep
projecting the old summaries. The dashboard mutes at the same age."""

MAX_OPERATIONS_ACTIVE = 10_000
"""Upper bound on the reported active-operation count; the value is a hint
for the flyout, not an inventory, and a larger integer is a malformed owner."""
"""Upper bound on a descriptor action's serialized fixed payload."""

MAX_SURFACE_URL_LENGTH = 2048
"""Upper bound on a surface or link URL; longer values are refused."""

_MAX_TEXT_LENGTH = 200

_CREDENTIAL_NAME_SUFFIXES = (
    "token",
    "secret",
    "password",
    "passwd",
    "apikey",
    "signature",
    "credential",
    "credentials",
)
"""Name stems that mark a credential whatever the prefix or spelling
(``accessToken``, ``client_secret``, ``x-api-key``)."""

_CREDENTIAL_QUERY_NAMES = frozenset(
    {
        "token",
        "access_token",
        "id_token",
        "refresh_token",
        "auth",
        "authorization",
        "bearer",
        "key",
        "apikey",
        "api_key",
        "secret",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "signature",
        "sig",
        "session",
        "sessionid",
        "session_id",
    }
)

CapabilityNodeStatus = Literal[
    "installed",
    "starting",
    "ready",
    "degraded",
    "disabled",
    "configuration_invalid",
    "failed",
]
"""Lifecycle status of a capability node as its owner reports it."""

CapabilityNodeActionKind = Literal["surface", "descriptor", "link"]
"""What a flyout action does: open a surface, call a capability, or open a link."""


def _is_credential_name(name: str) -> bool:
    """Whether a parameter or key name announces a credential.

    Spelling is normalized (case folded, separators dropped) so camelCase,
    snake_case, and kebab-case variants match the same stems: an exact hit
    on the short names (``auth``, ``sig``, ``key``, ``session``) or any name
    ending in a credential stem (``accessToken``, ``client_secret``).
    """
    normalized = "".join(character for character in name.lower() if character.isalnum())
    if not normalized:
        return False
    if normalized in _CREDENTIAL_QUERY_NAMES:
        return True
    return normalized.endswith(_CREDENTIAL_NAME_SUFFIXES)


def _validate_public_url(url: str) -> str:
    """Accept only bounded, absolute http(s) URLs without embedded credentials.

    The URL is opened by an operator's browser from the dashboard, so it must
    be something a browser can follow on its own. Userinfo is refused because
    a summary is gossiped to every node and must never carry a credential; the
    same goes for query or fragment parameters whose names announce a
    credential (token, key, signature, and the like). That screen is a guard against the obvious
    mistake, not proof of absence: a surface that needs an authenticated URL
    must authenticate in its own page instead. Length is capped so a signed or
    padded URL cannot inflate the reading.
    """
    if len(url) > MAX_SURFACE_URL_LENGTH:
        raise ValueError(
            f"surface and link URLs are limited to {MAX_SURFACE_URL_LENGTH} characters"
        )
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("surface and link URLs must be absolute http or https URLs")
    if "@" in parts.netloc:
        raise ValueError("surface and link URLs must not embed credentials")
    # OAuth-style implicit flows put tokens in the fragment rather than the
    # query, so both halves get the same name screen.
    for part_name, raw in (("query", parts.query), ("fragment", parts.fragment)):
        for name, _value in parse_qsl(raw, keep_blank_values=True):
            if _is_credential_name(name):
                raise ValueError(
                    f"surface and link URLs must not carry credential-like {part_name} "
                    f"parameters ({name!r})"
                )
    return url


def _check_payload_keys(value: object, path: str = "payload") -> None:
    """Refuse credential-like names anywhere in a fixed action payload.

    The payload is gossiped and rendered cluster-wide like the rest of the
    summary, so it gets the same name screen as URL parameters, applied to
    every nested object key.
    """
    if isinstance(value, dict):
        for key, nested in cast("dict[str, object]", value).items():
            if _is_credential_name(key):
                raise ValueError(
                    f"action payloads must not carry credential-like keys ({path}.{key})"
                )
            _check_payload_keys(nested, f"{path}.{key}")
    elif isinstance(value, list):
        for index, nested in enumerate(cast("list[object]", value)):
            _check_payload_keys(nested, f"{path}[{index}]")


def _validate_key_segment(value: str) -> str:
    """Identifiers that form the host-local ``plugin_id/node_id`` key.

    A slash is refused so the joined key stays injective: otherwise
    ``("a/b", "c")`` and ``("a", "b/c")`` would publish and withdraw each
    other's summary.
    """
    _validate_identifier(value)
    if "/" in value:
        raise ValueError("plugin_id and node_id must not contain '/'")
    return value


def _validate_identifier(value: str) -> str:
    stripped = value.strip()
    if not stripped or len(stripped) > _MAX_TEXT_LENGTH or stripped != value:
        raise ValueError(
            "identifiers and titles must be non-empty, carry no leading or "
            f"trailing whitespace, and be at most {_MAX_TEXT_LENGTH} characters"
        )
    return value


def build_app_surface_url(
    *,
    scheme: Literal["http", "https"],
    host: str,
    port: int,
    path: str = "/",
) -> str:
    """Build and validate a public browser URL for an App Node web surface.

    Resolves bare IPv6 hosts with bracket formatting, rejects unspecified or
    multicast numeric addresses, normalizes ``path``, and validates the final
    URL through :func:`_validate_public_url`.

    Args:
        scheme: ``"http"`` or ``"https"``.
        host: Verified reachable IP address or hostname.
        port: TCP port in ``1..65535``.
        path: Relative URL path (defaults to ``"/"``).

    Returns:
        Validated absolute ``http(s)`` URL string safe to advertise on telemetry.

    Raises:
        ValueError: If scheme, host, port, path, or resulting URL is invalid.
    """
    if scheme not in ("http", "https"):
        raise ValueError("app surface scheme must be 'http' or 'https'")
    if isinstance(port, bool) or not (1 <= port <= 65535):
        raise ValueError("app surface port must be an integer in 1..65535")
    stripped_host = host.strip()
    if (
        not stripped_host
        or any(ch in stripped_host for ch in "@/?#\\")
        or any(ch.isspace() for ch in stripped_host)
    ):
        raise ValueError("app surface host must be a bare host or IP address")
    formatted_host = stripped_host
    try:
        parsed_ip = ip_address(stripped_host.strip("[]"))
    except ValueError:
        parsed_ip = None
    if parsed_ip is not None:
        if parsed_ip.is_unspecified or parsed_ip.is_multicast:
            raise ValueError(
                "app surface host must not be an unspecified or multicast IP"
            )
        formatted_host = f"[{parsed_ip}]" if parsed_ip.version == 6 else str(parsed_ip)
    elif any(ch in stripped_host for ch in ":[]"):
        raise ValueError("app surface hostname must not contain port or brackets")
    normalized_path = path.strip() or "/"
    if not normalized_path.startswith("/"):
        normalized_path = "/" + normalized_path
    default_port = 443 if scheme == "https" else 80
    netloc = formatted_host if port == default_port else f"{formatted_host}:{port}"
    return _validate_public_url(f"{scheme}://{netloc}{normalized_path}")


class CapabilityNodeSurface(FrozenModel):
    """One user-facing surface a capability node exposes.

    The dashboard opens ``url`` in a new tab. A declared proxied management
    surface also projects as an opening link once its owner supplies a ready,
    isolated loopback facade. Neither private upstream ports nor application
    scripts are put under the Core dashboard's origin.
    """

    surface_id: str
    """Stable identifier of the surface within its node."""
    title: str
    """Human-readable label shown in the flyout."""
    kind: Literal["link"] = "link"
    """How the dashboard opens the surface."""
    url: str
    """Absolute http(s) URL the browser opens; never carries credentials."""
    ready: bool = True
    """Whether the surface currently answers; unready surfaces render muted."""

    @field_validator("surface_id", "title")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _validate_identifier(value)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_public_url(value)

    @classmethod
    def from_endpoint(
        cls,
        *,
        surface_id: str,
        title: str,
        scheme: Literal["http", "https"],
        host: str,
        port: int,
        path: str = "/",
        ready: bool = True,
    ) -> "CapabilityNodeSurface":
        """Construct a validated surface from a verified host/port endpoint."""
        return cls(
            surface_id=surface_id,
            title=title,
            url=build_app_surface_url(
                scheme=scheme,
                host=host,
                port=port,
                path=path,
            ),
            ready=ready,
        )


class CapabilityNodeAction(FrozenModel):
    """One top-level action the flyout offers for a capability node.

    A ``surface`` action opens one of the node's surfaces, a ``link`` action
    opens an external URL, and a ``descriptor`` action performs a fixed unary
    capability call on the host through ``POST /v1/capabilities/call``.
    """

    action_id: str
    """Stable identifier of the action within its node."""
    title: str
    """Human-readable label shown in the flyout."""
    kind: CapabilityNodeActionKind
    """Which of the three action shapes this is."""
    surface_id: str | None = None
    """Target surface for ``surface`` actions."""
    capability_id: str | None = None
    """Capability invoked by ``descriptor`` actions."""
    payload: dict[str, JsonValue] | None = None
    """Fixed input for ``descriptor`` actions, at most 4 KiB serialized."""
    url: str | None = None
    """Target of ``link`` actions."""

    @field_validator("action_id", "title")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _validate_identifier(value)

    @field_validator("surface_id", "capability_id")
    @classmethod
    def _check_targets(cls, value: str | None) -> str | None:
        # Targets are bounded like every other identifier so a malformed
        # action cannot smuggle an unbounded string into the reading.
        return None if value is None else _validate_identifier(value)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str | None) -> str | None:
        return None if value is None else _validate_public_url(value)

    @model_validator(mode="after")
    def _check_shape(self) -> CapabilityNodeAction:
        if self.kind == "surface" and self.surface_id is None:
            raise ValueError("surface actions need a surface_id")
        if self.kind == "link" and self.url is None:
            raise ValueError("link actions need a url")
        if self.kind == "descriptor" and self.capability_id is None:
            raise ValueError("descriptor actions need a capability_id")
        # Only descriptor actions have a use for a payload; refusing it on the
        # other kinds keeps every accepted action within the byte bound rather
        # than leaving a side door into the gossiped reading.
        if self.payload is not None and self.kind != "descriptor":
            raise ValueError("only descriptor actions may carry a payload")
        if self.payload is not None:
            _check_payload_keys(self.payload)
            try:
                # allow_nan=False refuses NaN and Infinity, which are not JSON
                # and would fail the strict encoder behind GET /state later.
                encoded = json.dumps(
                    self.payload, separators=(",", ":"), allow_nan=False
                )
            except ValueError as error:
                raise ValueError(
                    "descriptor action payloads must be plain JSON without NaN or Infinity"
                ) from error
            if len(encoded.encode("utf-8")) > MAX_ACTION_PAYLOAD_BYTES:
                raise ValueError(
                    f"descriptor action payloads are limited to {MAX_ACTION_PAYLOAD_BYTES} bytes"
                )
        return self


class CapabilityNodeSummary(FrozenModel):
    """What a host says about one capability node it runs.

    Bounded and credential free by construction: it is gossiped to every node
    and rendered by every dashboard. Titles and identifiers are capped, URLs
    are validated, and the counts are what the flyout needs to draw itself
    without a second request.
    """

    plugin_id: str
    """Installed plugin the node belongs to."""
    node_id: str
    """Identifier of the node within its plugin; unique per host."""
    bundle_id: str
    """Bundle the node was installed from (for example ``foxlight.video-studio``)."""
    version: str
    """Installed bundle version."""
    title: str | None = None
    """Display name; the dashboard falls back to ``node_id``."""
    status: CapabilityNodeStatus
    """Owner-reported lifecycle status."""
    owner_available: bool
    """Whether the owning extension currently answers for the node."""
    surfaces: tuple[CapabilityNodeSurface, ...] = Field(
        default=(), max_length=MAX_CAPABILITY_NODE_SURFACES
    )
    """Surfaces the flyout can open."""
    actions: tuple[CapabilityNodeAction, ...] = Field(
        default=(), max_length=MAX_CAPABILITY_NODE_ACTIONS
    )
    """Additional top-level actions the flyout offers."""
    operations_active: int = Field(default=0, ge=0, le=MAX_OPERATIONS_ACTIVE)
    """Durable operations currently running on the node."""

    @field_validator("plugin_id", "node_id")
    @classmethod
    def _check_key_segments(cls, value: str) -> str:
        return _validate_key_segment(value)

    @field_validator("bundle_id", "version")
    @classmethod
    def _check_identifiers(cls, value: str) -> str:
        return _validate_identifier(value)

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str | None) -> str | None:
        return None if value is None else _validate_identifier(value)

    @field_validator("surfaces", "actions", mode="before")
    @classmethod
    def _coerce_sequences(cls, value: object) -> object:
        # The wire path decodes JSON arrays as lists, which strict mode rejects
        # for a tuple field; coerce before strict validation so readings
        # populate over gossip the same way NodeResources.capability_conflicts
        # does.
        if isinstance(value, list):
            return tuple(cast("Iterable[object]", value))
        return value

    @model_validator(mode="after")
    def _check_unique_ids(self) -> CapabilityNodeSummary:
        surface_ids = [surface.surface_id for surface in self.surfaces]
        if len(set(surface_ids)) != len(surface_ids):
            raise ValueError("surface_id values must be unique within a node")
        action_ids = [action.action_id for action in self.actions]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("action_id values must be unique within a node")
        for action in self.actions:
            if action.kind == "surface" and action.surface_id not in surface_ids:
                raise ValueError(
                    f"action {action.action_id!r} targets unknown surface "
                    f"{action.surface_id!r}"
                )
        return self

    @property
    def key(self) -> str:
        """Host-local identity of the node: plugin plus node identifier."""
        return f"{self.plugin_id}/{self.node_id}"
