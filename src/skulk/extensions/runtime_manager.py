"""Fixed owner-local manager socket for installed plugin lifecycle operations."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Final, Literal, cast, final
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, TypeAdapter

from skulk.extensions.capabilities import (
    CapabilityDescriptor,
    InstalledCapabilityRegistration,
    RegisteredCapabilitySummary,
    descriptor_revision,
)
from skulk.extensions.capability_store import (
    EMBEDDED_CAPABILITY_STORE_ROOT,
    StoreTrustClient,
)
from skulk.extensions.managed_limits import (
    MAX_MANAGED_DESCRIPTOR_BYTES,
    MAX_MANAGED_DISCOVERY_BYTES,
    MAX_RUNTIME_METADATA_BYTES,
)
from skulk.extensions.native_contracts import NativeDescriptor, NativeManifest
from skulk.extensions.native_inference_contracts import (
    InferenceDescriptor,
    InferenceManifest,
)
from skulk.extensions.runtime_artifacts import (
    ProtocolUnsupportedError,
    QualifiedHost,
    RuntimeTrust,
    canonical_json,
    canonical_platform,
    is_native_runtime,
    measure_host,
)
from skulk.extensions.runtime_attachment import (
    AttachmentJournal,
    AttachmentRequest,
    HostSettings,
    OwnerBinding,
    ServeBinding,
    finish_attachment,
    publish_serve_host,
    read_serve_host,
    recover_attachment,
)
from skulk.extensions.runtime_catalog import (
    BuiltinCatalogSelection,
    CatalogEntryReview,
    CatalogRefusedError,
    CatalogReview,
    CatalogSourceUpdate,
    HostCatalog,
    catalog_refusal_payload,
)
from skulk.extensions.runtime_controller import (
    LifecycleOperation,
    LifecycleRequest,
    RuntimeController,
)
from skulk.extensions.runtime_download import (
    InstallRequest,
    ReleaseReview,
    ReleaseSource,
    RuntimeDownloads,
    SourceStatus,
    SourceUpdate,
    store_trust_record,
)
from skulk.extensions.runtime_files import (
    RuntimeLock,
    is_desktop_metadata,
    private_directory,
    read_private,
    remove_private,
    write_private,
)
from skulk.extensions.runtime_install import finish_runtime_work
from skulk.extensions.runtime_integrity import (
    RuntimePathTooLongError,
    owned_generation,
    path_refusal_payload,
)
from skulk.extensions.runtime_service import RuntimeServiceStatus
from skulk.extensions.service_bootstrap import started_from
from skulk.extensions.service_snapshot import ServiceSnapshot, activate_staged_runtime
from skulk.utils.local_transport import (
    LocalServer,
    connect,
    discard,
    endpoint_directory,
    endpoint_is_private,
    serve,
)
from skulk.utils.runtime_files import has_root_authority, sync_directory
from skulk.utils.stop_signals import stop_on_signal

PluginIdentifier = Annotated[
    str, Field(pattern=r"^managed\.[a-z0-9][a-z0-9._-]{0,80}$")
]
_PLUGIN_ID: TypeAdapter[str] = TypeAdapter(PluginIdentifier)
_OBJECT = TypeAdapter(dict[str, JsonValue])


PROTOCOL_UNSUPPORTED = "release_protocol_unsupported"
"""Manager error naming a release outside this host's protocol window."""


def refusal_payload(refused: ProtocolUnsupportedError) -> bytes:
    """Encode the typed refusal as a fixed vocabulary: a code and integers only."""
    return (
        json.dumps(
            {
                "error": PROTOCOL_UNSUPPORTED,
                "kind": refused.kind,
                "offered": refused.offered,
                "accepted": list(refused.accepted),
            },
            sort_keys=True,
        ).encode()
        + b"\n"
    )


class _Request(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


def _registration_unavailable(value: object) -> bool:
    """Keep legacy metadata shape when optional registration is unavailable."""
    return value is None


class InstalledRelease(BaseModel):
    """Display identity of the signed release an installation has selected.

    Read from that release's staged metadata, which was verified when it was
    staged and is private to the manager's owner. It names what is installed;
    it grants nothing and is never used for a trust or compatibility decision.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    bundle_id: str = Field(
        min_length=1,
        max_length=128,
        description="Signed capability bundle identifier, such as `foxlight.video-studio`.",
    )
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Human-readable bundle title from the signed manifest, when it declares one.",
    )
    bundle_version: str = Field(
        min_length=1,
        max_length=64,
        description="Bundle version from the signed manifest.",
    )
    publisher: str = Field(
        min_length=1,
        max_length=64,
        description="Identifier of the publisher that signed the release.",
    )
    sequence: int = Field(
        ge=1, description="The publisher's increasing release sequence number."
    )
    registration: InstalledCapabilityRegistration | None = Field(
        default=None,
        exclude_if=_registration_unavailable,
        description="Selected metadata's capability contracts and declared requirements; absent when unavailable. This is not live readiness or execution authority.",
    )


_STAGED_METADATA_BYTES: Final = MAX_RUNTIME_METADATA_BYTES
"""Signed runtime metadata is refused above this size, so staged copies fit it."""


def installed_release(staged: Path) -> InstalledRelease | None:
    """Read the display identity of one staged generation, or ``None``.

    Any unreadable, oversized, or unexpected document yields ``None``: a
    missing name must never hide an installation or fail the inventory.
    """
    try:
        document = _OBJECT.validate_json(read_private(staged, _STAGED_METADATA_BYTES))
    except (OSError, ValueError):
        return None
    runtime = document.get("runtime")
    release = runtime.get("release") if isinstance(runtime, dict) else None
    manifest = release.get("manifest") if isinstance(release, dict) else None
    if not isinstance(release, dict) or not isinstance(manifest, dict):
        return None
    runtime_protocol = runtime.get("protocol") if isinstance(runtime, dict) else None
    native = isinstance(runtime, dict) and is_native_runtime(runtime)
    if native:
        try:
            manifest = (
                InferenceManifest.model_validate_json(canonical_json(manifest))
                if runtime_protocol == 5
                else NativeManifest.model_validate_json(canonical_json(manifest))
            ).value()
        except ValueError:
            return None
    title = manifest.get("title")
    registration = None
    try:
        if native:
            contracts = _OBJECT.validate_python(manifest["contracts"], strict=True)
            descriptors = (
                TypeAdapter(tuple[InferenceDescriptor, ...]).validate_json(
                    json.dumps(contracts["descriptors"])
                )
                if runtime_protocol == 5
                else TypeAdapter(tuple[NativeDescriptor, ...]).validate_json(
                    json.dumps(contracts["descriptors"])
                )
            )
            configuration = contracts.get("configuration_schema")
        else:
            descriptors = TypeAdapter(tuple[CapabilityDescriptor, ...]).validate_json(
                json.dumps(manifest.get("descriptors"))
            )
            configuration = manifest.get("configuration_schema")
        credential_inputs = TypeAdapter(list[dict[str, JsonValue]]).validate_json(
            json.dumps(manifest.get("credential_inputs") or [])
        )
        registration = InstalledCapabilityRegistration.model_validate_json(
            json.dumps(
                {
                    "capabilities": [
                        RegisteredCapabilitySummary(
                            qualified_id=value.qualified_id,
                            revision=descriptor_revision(value),
                            title=value.title[:128],
                            purpose=value.description[:256],
                            io_mode=value.io_mode,
                        ).model_dump(mode="json")
                        for value in descriptors
                    ],
                    "skulk_requires": manifest.get("skulk_requires"),
                    "python_requires": release.get("python_requires"),
                    "platforms": release.get("platforms"),
                    "configuration_required": configuration is not None,
                    "required_credential_ids": [
                        value.get("credential_id")
                        for value in credential_inputs
                        if value.get("required", True) is True
                    ],
                }
            )
        )
    except ValueError:
        # Older or malformed display contracts must not hide the installation.
        pass
    try:
        return InstalledRelease.model_validate(
            {
                "bundle_id": manifest.get("bundle_id"),
                "title": title if isinstance(title, str) and title.strip() else None,
                "bundle_version": manifest.get("bundle_version"),
                "publisher": release.get("publisher"),
                "sequence": release.get("sequence"),
                "registration": registration,
            }
        )
    except ValueError:
        # A strict field check failed (a missing or mistyped claim): no name.
        return None


class InventoryRequest(_Request):
    """Read registered installations even when their runtime is unavailable."""

    action: Literal["list"] = "list"


class InstallationRequest(_Request):
    """Register an empty installation, inspect its desired state, or purge it.

    ``purge`` removes an installation that is uninstalled, or that never
    selected a release, together with everything it retained: records,
    staged generations, feed credentials and cleanup state. It is refused
    for a live installation and for one with work under way.
    """

    action: Literal["register", "get", "purge"]
    plugin_id: PluginIdentifier = Field(
        description="Stable local installation ID; never a path."
    )


class InstalledContractRequest(_Request):
    """Read one selected declaration without starting or invoking its child."""

    action: Literal["installed_contract"] = "installed_contract"
    plugin_id: PluginIdentifier = Field(
        description="Exact local installation identity."
    )
    qualified_id: str = Field(
        min_length=1, max_length=256, description="Exact declared id@version."
    )
    revision: str = Field(
        pattern=r"^(?:[a-f0-9]{16}|[a-f0-9]{64})$",
        description="Observed exact legacy or full native descriptor digest.",
    )


class SubmitRequest(_Request):
    """Submit exact local lifecycle intent to its independently owned controller."""

    action: Literal["submit"] = "submit"
    plugin_id: PluginIdentifier = Field(description="Exact registered installation.")
    request: LifecycleRequest = Field(
        description="Revision-fenced nonbillable lifecycle request."
    )


class OperationRequest(_Request):
    """Read or explicitly recover one retained local operation."""

    action: Literal["operation", "recover"] = "operation"
    plugin_id: PluginIdentifier = Field(description="Exact registered installation.")
    operation_id: str = Field(
        pattern=r"^[a-f0-9]{32}$", description="Previously submitted operation ID."
    )


class ReleaseRequest(_Request):
    """Inspect the configured signed release or read current installation progress."""

    action: Literal["inspect_release", "install_status", "source_status"]
    plugin_id: PluginIdentifier = Field(description="Exact registered installation.")


class InstallSubmission(_Request):
    """Download and stage an exact reviewed runtime without activating it."""

    action: Literal["install"] = "install"
    plugin_id: PluginIdentifier = Field(description="Exact registered installation.")
    request: InstallRequest = Field(description="Immutable reviewed release intent.")


class SourceRegistration(_Request):
    """Direct owner source/trust provisioning, never an ordinary remote management grant."""

    action: Literal["configure_source"] = "configure_source"
    plugin_id: PluginIdentifier = Field(description="Exact registered installation.")
    request: SourceUpdate = Field(
        description="Owner-reviewed source, trust and write-only credential."
    )


class InstallRecoveryRequest(_Request):
    """Explicitly recover one original installation using the reviewed current source."""

    action: Literal["recover_install"] = "recover_install"
    plugin_id: PluginIdentifier = Field(description="Exact registered installation.")
    operation_id: str = Field(
        pattern=r"^[a-f0-9]{32}$", description="Original installation operation ID."
    )
    expected_source_revision: int = Field(
        ge=1,
        description="Reviewed current source revision, including any credential rotation.",
    )


class ReloadRuntimeRequest(_Request):
    """Activate a staged manager generation and exit for the OS service to restart.

    Local setup or the Skulk host stages the generation from the live Skulk
    build; the running manager verifies its seal under the fences it holds,
    selects it, and stops. Launchd and systemd keep the service alive, so the
    next start runs the new generation without an elevated registration step.
    """

    action: Literal["reload_runtime"] = "reload_runtime"
    generation: str = Field(pattern=r"^[a-f0-9]{32}$", description="Staged generation.")
    manifest_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$", description="Its snapshot manifest digest."
    )


class ManagerBuildMismatchError(ValueError):
    """The live Skulk build differs from the one the manager runs; named on purpose.

    Carries the two build digests so the host can stage a matching runtime and
    ask the manager to reload rather than treating it as a generic refusal.
    """

    def __init__(self, manager: str, live: str) -> None:
        super().__init__("live Skulk build differs from manager")
        self.manager = manager
        self.live = live


MANAGER_BUILD_DIFFERS = "manager_build_differs"
"""Manager error naming a live Skulk build the manager does not run."""


def build_mismatch_payload(differs: ManagerBuildMismatchError) -> bytes:
    """Encode the mismatch as a fixed vocabulary: a code and two digests."""
    return (
        json.dumps(
            {
                "error": MANAGER_BUILD_DIFFERS,
                "manager": differs.manager,
                "live": differs.live,
            },
            sort_keys=True,
        ).encode()
        + b"\n"
    )


class CatalogRequest(_Request):
    """Read the host's signed catalog or its source readiness; nothing installs."""

    action: Literal["read_catalog", "catalog_status"]
    offline: bool = Field(
        default=False,
        description="Read the built-in store's trust from its last verified "
        "copy, without network access. Current nodes never set it; it stays "
        "so a request from an older node, which always sends the field, is "
        "still accepted.",
    )


class CatalogRegistration(_Request):
    """Configure the host's one catalog address and discovery trust."""

    action: Literal["configure_catalog"] = "configure_catalog"
    request: CatalogSourceUpdate = Field(description="Owner-supplied catalog settings.")


class StoreTrustRequest(_Request):
    """Renew the built-in store's trust and bring store-bound installations up to it.

    The node sends this periodically.
    """

    action: Literal["refresh_store_trust"] = "refresh_store_trust"
    offline: bool = Field(
        default=False,
        description="Use only the store's last verified trust, without network "
        "access. Current nodes never set it; it stays so a request from an "
        "older node, which always sends the field, is still accepted.",
    )


class StoreTrustRefresh(BaseModel):
    """The store trust in force after a refresh and the installations it reached."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    trust_revision: int | None = Field(
        description="Revision of the store trust in force, or null when no "
        "installation follows the store (nothing is fetched then) or this "
        "build has no store. With followers and no verified store trust in "
        "force, the request is refused instead, so the node retries soon."
    )
    followed: tuple[str, ...] = Field(
        description="Installations bound to the store whose trust changed to it."
    )
    deferred: tuple[str, ...] = Field(
        default=(),
        description="Installations bound to the store that were busy and still "
        "hold their earlier trust; the next refresh retries them.",
    )


def _store_release_trust(
    downloads: RuntimeDownloads,
    publisher: str,
    store: RuntimeTrust,
    *,
    following: bool,
) -> RuntimeTrust | None:
    """The store's trust rebased onto the installation's history, or ``None`` to keep it.

    A binding from the built-in store gives the installation the store's
    trust as published (publishers, expiry, revocations), at the next
    revision of the installation's own history, which its trust floor
    requires to rise. Nothing of a previous private trust carries over. A
    publisher an installation not yet following the store trusts under
    another key still refuses the binding: a key is never swapped under a
    name without the owner reconfiguring on purpose.
    """
    key = store.publishers[publisher]
    try:
        current: RuntimeTrust | None = RuntimeTrust.model_validate_json(
            read_private(downloads.root / "publisher-trust.json")
        )
    except FileNotFoundError:
        current = None
    if (
        current is not None
        and not following
        and current.publishers.get(publisher, key) != key
    ):
        raise ValueError(
            "the installation trusts this publisher under another key; "
            "reconfigure its source before binding it to the listing"
        )
    if current is not None and (
        store.model_copy(update={"revision": current.revision}) == current
    ):
        return None
    return store.model_copy(
        update={"revision": current.revision + 1 if current is not None else 1}
    )


class CatalogRead(BaseModel):
    """A verified catalog review, and what renewing the store's trust left undone."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    review: CatalogReview = Field(description="The verified catalog, as reviewed.")
    store_trust_deferred: tuple[str, ...] = Field(
        default=(),
        description="Installations following the built-in store that were busy "
        "when this read renewed the store's trust; the node retries them within "
        "minutes rather than at its next hourly renewal.",
    )

    @classmethod
    def from_reply(cls, reply: dict[str, JsonValue]) -> "CatalogRead":
        """Read a manager's ``read_catalog`` result in either shape.

        A manager from before this result was wrapped answers with the bare
        review; it is still running during the moments a Skulk update takes
        to reload it, and a terminal command can reach it then.
        """
        if "review" in reply:
            return cls.model_validate_json(json.dumps(reply))
        return cls(review=CatalogReview.model_validate_json(json.dumps(reply)))


_STORE_FOLLOW_SECONDS: Final = 10.0
"""One deadline for bringing every follower up to a renewed trust.

Shared across installations rather than per installation: sixteen busy
installations must not multiply the wait past the manager's request deadline.
A follower still busy when it runs out is deferred and retried soon."""

_READ_FOLLOW_SECONDS: Final = 2.0
"""The same deadline inside a catalog read, which already spends most of the
request deadline on the store's trust and the catalog download."""


class CatalogStoreRequest(_Request):
    """Make the built-in capability store the host's catalog source again."""

    action: Literal["use_builtin_catalog"] = "use_builtin_catalog"
    request: BuiltinCatalogSelection = Field(
        description="The source revision the owner reviewed."
    )
    offline: bool = Field(
        default=False,
        description="Use the store's last verified trust without network "
        "access. Current nodes never set it; it stays so a request from an "
        "older node, which always sends the field, is still accepted.",
    )


def _release_trust(
    downloads: RuntimeDownloads, publisher: str, discovery: RuntimeTrust, *, now: int
) -> RuntimeTrust | None:
    """The installation's publisher trust after a catalog binding, or ``None`` to keep it.

    Discovery trust and an installation's trust have independent revision
    histories, so the listed publisher's key is rebased onto the
    installation's own: kept as is when it already authorizes that key, is
    current and carries every discovery revocation, else the next revision
    of the installation's trust with the key added, the earlier expiry, and
    every revocation of both records; an expired record contributes only
    its revocations. A publisher the installation trusts under another key
    refuses the binding. Revocations always travel: a catalog entry
    names no wheel digests, so a wheel the operator revoked for discovery
    is refused by the release path only if the installation's trust has it.
    """
    key = discovery.publishers[publisher]
    try:
        current: RuntimeTrust | None = RuntimeTrust.model_validate_json(
            read_private(downloads.root / "publisher-trust.json")
        )
    except FileNotFoundError:
        current = None
    if current is not None and current.publishers.get(publisher, key) != key:
        # A key is never swapped under a name by a binding: the operator
        # reconfigures the installation's trust on purpose, or installs the
        # listing as a new installation.
        raise ValueError(
            "the installation trusts this publisher under another key; "
            "reconfigure its source before binding it to the listing"
        )
    if (
        current is not None
        and current.publishers.get(publisher) == key
        and publisher not in current.revoked_publishers
        and now < current.expires_at
        and set(discovery.revoked_publishers) <= set(current.revoked_publishers)
        and set(discovery.revoked_artifacts) <= set(current.revoked_artifacts)
    ):
        return None
    # Authorization never widens through a binding: an expired record keeps
    # only its revocations (its publishers are not revived under the
    # discovery expiry), and a current record's publishers keep the earlier
    # of the two expiries rather than gaining the later one.
    live = current is not None and now < current.expires_at
    publishers = dict(current.publishers) if current is not None and live else {}
    publishers[publisher] = key
    return RuntimeTrust(
        revision=current.revision + 1 if current is not None else 1,
        expires_at=min(discovery.expires_at, current.expires_at)
        if current is not None and live
        else discovery.expires_at,
        publishers=publishers,
        revoked_publishers=tuple(
            sorted(
                set(discovery.revoked_publishers)
                | set(current.revoked_publishers if current is not None else ())
            )
        ),
        revoked_artifacts=tuple(
            sorted(
                set(discovery.revoked_artifacts)
                | set(current.revoked_artifacts if current is not None else ())
            )
        ),
    )


def _listing_matches(
    listing: CatalogEntryReview,
    release_sha256: str,
    review: ReleaseReview,
    downloads: RuntimeDownloads,
) -> bool:
    """Whether every consent fact the listing carries is the verified record's own.

    The listing is the consent screen, so it must describe the record the
    release path verified: the served document by hash, the signed claims
    the review exposes, and the artifact identity read from the retained
    reviewed metadata. A listing without an artifact family cannot describe
    a runtime-bearing record, which is the only kind this host installs.
    """
    metadata = read_private(
        downloads.directory / "reviews" / (review.runtime_digest + ".json"),
        MAX_RUNTIME_METADATA_BYTES,
    )
    signed = _OBJECT.validate_json(metadata)
    runtime = _OBJECT.validate_python(signed["runtime"])
    release = _OBJECT.validate_python(runtime["release"])
    manifest = _OBJECT.validate_python(release["manifest"])
    if runtime.get("protocol") == 5:
        declaration = InferenceManifest.model_validate_json(canonical_json(manifest))
        binding = listing.native
        if (
            binding is None
            or release.get("protocol") != binding.release_protocol
            or declaration.digest != binding.manifest_revision
            or _OBJECT.validate_python(runtime["kernel"], strict=True)
            != _OBJECT.validate_json(binding.kernel.model_dump_json())
            or tuple(sorted({d.processing_domain for d in declaration.descriptors}))
            != binding.processing_domains
            or tuple(f"{d.id}@{d.version}" for d in declaration.descriptors)
            != listing.descriptors
        ):
            return False
        value = declaration.value()
        surfaces = value.get("surfaces")
        steward = value.get("steward")
        if (
            value.get("title") != listing.title
            or not isinstance(surfaces, list)
            or tuple(
                _OBJECT.validate_python(surface, strict=True).get("title")
                for surface in surfaces
            )
            != listing.surfaces
            or (value.get("operations") is not None) != listing.operations
            or not isinstance(steward, list)
            or tuple(
                sorted(
                    {
                        str(_OBJECT.validate_python(exposure, strict=True)["risk"])
                        for exposure in steward
                    }
                )
            )
            != listing.steward_risks
        ):
            return False
    elif listing.native is not None:
        return False
    if is_native_runtime(runtime):
        # This metadata was authenticated during review. Read its exact native
        # manifest for consent comparison instead of treating the byte wrapper
        # as the legacy declaration.
        manifest = (
            InferenceManifest.model_validate_json(canonical_json(manifest))
            if runtime.get("protocol") == 5
            else NativeManifest.model_validate_json(canonical_json(manifest))
        ).value()
    platforms = TypeAdapter(list[str]).validate_python(release["platforms"])
    return (
        review.runtime_digest == listing.release_digest
        and hashlib.sha256(metadata).hexdigest() == release_sha256
        and review.publisher == listing.publisher
        and review.bundle_id == listing.bundle_id
        and review.version == listing.bundle_version
        and review.sequence == listing.sequence
        and listing.runtime_platform is not None
        and canonical_platform(review.platform)
        == canonical_platform(listing.runtime_platform)
        and review.skulk_build_sha256 == listing.skulk_build_sha256
        and tuple(review.permissions) == tuple(listing.permissions)
        and review.artifact_bytes == listing.transfer_bytes
        and review.expires_at == listing.expires_at
        and manifest.get("executable_sha256") == listing.artifact_sha256
        and release.get("artifact_size") == listing.artifact_bytes
        and sorted(platforms) == sorted(listing.platforms)
    )


class CatalogInstall(BaseModel):
    """One reviewed listing to bind an installation to; no address or credential."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    catalog_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
        description="Digest of the reviewed catalog document, from its review.",
    )
    bundle_id: str = Field(max_length=200, description="Listed bundle identity.")
    sequence: int = Field(ge=1, description="Listed publisher release sequence.")
    runtime_platform: str | None = Field(
        default=None,
        max_length=64,
        description="Listed artifact family of a runtime-bearing release, else null.",
    )
    plugin_id: PluginIdentifier | None = Field(
        default=None,
        description="Existing installation to upgrade, or omit to register a new one.",
    )


class CatalogInstallRequest(_Request):
    """Bind an installation's source to one listed release and inspect it.

    Direct owner provisioning like ``configure_source``: the listing supplies
    the feed and the discovery trust supplies the publisher; nothing is
    downloaded beyond the release record, and nothing is staged or activated.
    """

    action: Literal["install_from_catalog"] = "install_from_catalog"
    request: CatalogInstall = Field(description="The reviewed listing to install.")


class CatalogInstallation(BaseModel):
    """An installation bound to a listing, with the release record as inspected."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    plugin_id: PluginIdentifier = Field(description="The bound installation.")
    listing: CatalogEntryReview = Field(description="The listing as reviewed.")
    source: SourceStatus = Field(description="Source readiness after binding.")
    review: ReleaseReview = Field(
        description="The verified release record at the listed feed; it matches the listing."
    )


type ManagerRequest = (
    InventoryRequest
    | ReloadRuntimeRequest
    | CatalogRequest
    | CatalogRegistration
    | CatalogStoreRequest
    | StoreTrustRequest
    | CatalogInstallRequest
    | InstallationRequest
    | InstalledContractRequest
    | SubmitRequest
    | OperationRequest
    | AttachmentRequest
    | ReleaseRequest
    | InstallSubmission
    | SourceRegistration
    | InstallRecoveryRequest
)
MANAGER_REQUEST: TypeAdapter[ManagerRequest] = TypeAdapter(ManagerRequest)


def manager_socket(root: Path) -> Path:
    """Derive a protected short Unix socket address from the local service root."""
    digest = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:24]
    directory = endpoint_directory("manager", digest)
    private_directory(directory)
    return directory / "manager.sock"


@final
class RuntimeManager:
    """Supervise bounded local installations independently of Skulk's API lifetime."""

    def __init__(
        self, root: Path, request_stop: Callable[[], None] | None = None
    ) -> None:
        """Read only the fixed local host binding and prepare owner-only storage."""
        if has_root_authority():
            raise ValueError("plugin manager must run without root")
        private_directory(root)
        self.root = root.resolve()
        self.settings = HostSettings.model_validate_json(
            read_private(self.root / "host.json")
        )
        # Which service copy this process was started from, asked once, now.
        # A reload selects a successor and this manager goes on answering for
        # a moment; what it reports must stay the copy it runs, not the one
        # it selected.
        self.runtime_identity = started_from(self.root)
        # The address the installations last received, kept in its own file
        # so a manager built before it still reads host.json after a downgrade.
        self.serve_host = read_serve_host(self.root / "serve.json")
        self.installations = self.root / "installations"
        private_directory(self.installations)
        self.path = manager_socket(self.root)
        self.controllers: dict[str, RuntimeController] = {}
        self.downloads: dict[str, RuntimeDownloads] = {}
        # The store client reads the embedded root at call time through this
        # module, so a build without the root simply has no built-in store.
        self.catalog = HostCatalog(
            root,
            store=StoreTrustClient(
                root / "store-trust", embedded_root=EMBEDDED_CAPABILITY_STORE_ROOT
            ),
        )
        # One catalog read at a time: a second reader is refused as busy.
        # The host is measured once per manager lifetime (its environment
        # is fixed while it runs), so no read repeats the tree hash and a
        # cancelled first measurement cannot overlap a later one.
        self.catalog_read = asyncio.Lock()
        # Set when a store trust follow deferred busy installations, cleared by
        # one that reached them all; reported in the inventory for the node.
        self.store_trust_retry = False
        self.host: asyncio.Task[QualifiedHost] | None = None
        self.errors: dict[str, str] = {}
        # A generation's staged metadata never changes once written, so its
        # display identity is read once per digest; failures are not cached
        # because a staging in progress completes later.
        self.release_identities: dict[str, InstalledRelease] = {}
        self.server: LocalServer | None = None
        self.lock: RuntimeLock | None = None
        # Set by the serving loop: a reload activates the successor, then asks
        # the loop to stop so the OS service restarts on it.
        self.request_stop = request_stop
        self.tasks: set[asyncio.Task[None]] = set()
        self.boot: asyncio.Task[None] | None = None
        self.guard = asyncio.Lock()
        self.closed = False
        self.close_task: asyncio.Task[None] | None = None

    def _identifiers(self) -> list[str]:
        names = sorted(
            path.name
            for path in self.installations.iterdir()
            if not is_desktop_metadata(path)
        )
        if len(names) > 16:
            raise ValueError("installation count exceeds bound")
        return [_PLUGIN_ID.validate_python(name, strict=True) for name in names]

    async def start(self) -> None:
        """Expose management before starting possibly broken installed runtimes."""
        if self.lock is not None or self.closed:
            raise ValueError("manager lifetime already used")
        self.lock = RuntimeLock(self.root, "manager.lock")
        try:
            self.server = await serve(self.path, self.accept, limit=16385)
            self.boot = asyncio.create_task(self._restore())
        except BaseException:
            await self.close()
            raise

    async def _restore(self) -> None:
        async with self.guard:
            await self._restore_locked()

    async def _restore_locked(self) -> None:
        try:
            self.settings = await asyncio.to_thread(recover_attachment, self.root)
        except (OSError, ValueError):
            for identifier in self._identifiers():
                self.errors[identifier] = "attachment_recovery_required"
            return
        for identifier in self._identifiers():
            await self._load(identifier)

    async def _reload(self, request: ReloadRuntimeRequest) -> dict[str, JsonValue]:
        """Select a staged successor under this manager's own fences, then stop."""
        async with self.guard:
            generation = self.root / "core-runtimes" / request.generation
            snapshot = ServiceSnapshot.model_validate_json(
                read_private(generation / "staged.json", 131072)
            )
            if (
                snapshot.generation != request.generation
                or snapshot.manifest_sha256 != request.manifest_sha256
            ):
                raise ValueError("staged manager generation differs")
            installer = RuntimeLock(self.root)

            async def activate() -> None:
                try:
                    await asyncio.to_thread(
                        activate_staged_runtime, self.root, snapshot
                    )
                finally:
                    installer.close()
                if self.request_stop is not None:
                    # After the reply has been written: the OS service restarts
                    # this process on the generation just selected.
                    asyncio.get_running_loop().call_later(0.5, self.request_stop)

            # Owned work: a request waiter cancelled by its deadline neither
            # releases the fence early nor loses the stop after a selection.
            await finish_runtime_work(asyncio.create_task(activate()))
            return {"generation": snapshot.generation, "restarting": True}

    async def _attach(self, request: AttachmentRequest) -> dict[str, JsonValue]:
        async with self.guard:
            if self.settings.profile_id != request.profile_id:
                raise ValueError("attachment profile differs")
            host = await asyncio.to_thread(measure_host)
            if request.skulk_build_sha256 != host.skulk_build_sha256:
                raise ManagerBuildMismatchError(
                    host.skulk_build_sha256, request.skulk_build_sha256
                )
            # The bridge holds this fence for its whole API lifetime. Two local
            # Skulk profiles must not alternately attach this manager to themselves.
            try:
                lock = RuntimeLock(self.root, "attachment.lock")
            except BlockingIOError:
                pass
            else:
                lock.close()
                raise ValueError("attachment requires a live local bridge")
            recovered = await asyncio.to_thread(recover_attachment, self.root)
            self.settings = recovered
            transport_changed = (
                self.settings.transport_node_id != request.transport_node_id
            )
            # No address seen keeps the one the installations already have, so
            # a slow or failed Tailscale query never restarts every owner.
            serve_host = request.serve_host or self.serve_host
            if transport_changed or serve_host != self.serve_host:
                identifiers = self._identifiers()
                # Validate all existing bindings before disturbing a healthy owner.
                for identifier in identifiers:
                    binding = OwnerBinding.model_validate_json(
                        read_private(self.installations / identifier / "owner.json")
                    )
                    if binding != self.settings.owner_binding():
                        raise ValueError("installation transport identity differs")
                results = await asyncio.gather(
                    *(controller.close() for controller in self.controllers.values()),
                    return_exceptions=True,
                )
                self.controllers.clear()
                if any(isinstance(result, BaseException) for result in results):
                    # A completed close task can retain its original failure.
                    # Keep disk/process fences authoritative so a later attempt
                    # can recover after the surviving owner actually exits.
                    for identifier in identifiers:
                        self.errors[identifier] = "attachment_recovery_required"
                    raise ValueError("attachment could not stop all owners")
                journal = (
                    AttachmentJournal(
                        previous=self.settings,
                        current=self.settings.model_copy(
                            update={"transport_node_id": request.transport_node_id}
                        ),
                        installations=tuple(identifiers),
                        state="pending",
                    )
                    if transport_changed
                    else None
                )
                try:
                    if journal is not None:
                        self.settings = await asyncio.to_thread(
                            finish_attachment, self.root, journal
                        )
                    if serve_host is not None and serve_host != self.serve_host:
                        await asyncio.to_thread(
                            publish_serve_host,
                            self.root,
                            tuple(identifiers),
                            serve_host,
                        )
                        self.serve_host = serve_host
                finally:
                    await self._restore_locked()
            else:
                for identifier in self._identifiers():
                    if identifier not in self.controllers:
                        await self._load(identifier)
            return {
                "transport_node_id": self.settings.transport_node_id,
                "skulk_build_sha256": host.skulk_build_sha256,
            }

    async def _load(self, identifier: str) -> None:
        root = self.installations / identifier
        controller: RuntimeController | None = None
        try:
            private_directory(root)
            # A stale or copied binding must never be silently reattached to a
            # different host by a manager restart or repeated register request.
            binding = OwnerBinding.model_validate_json(
                read_private(root / "owner.json")
            )
            if binding != self.settings.owner_binding():
                raise ValueError("installation transport identity differs")
            if (
                self.serve_host is not None
                and read_serve_host(root / "serve.json") != self.serve_host
            ):
                # An owner always starts with the recorded address, whatever
                # interrupted the write that should have given it: a new
                # registration gets it here too.
                write_private(
                    root / "serve.json",
                    ServeBinding(serve_host=self.serve_host).model_dump_json().encode(),
                )
            if identifier not in self.downloads:
                # Store-following releases are checked under the store's
                # post-quantum policy, which this client retains.
                self.downloads[identifier] = RuntimeDownloads(
                    root, publisher=self.catalog.store
                )
            # A source and trust change a crash interrupted lands before the
            # owner can start and verify its generation under the old trust;
            # an unreadable one keeps the installation from starting at all.
            await self.downloads[identifier].recover_transition()
            controller = RuntimeController(root)
            await controller.start()
            self.controllers[identifier] = controller
            self.errors.pop(identifier, None)
        except (OSError, ValueError):
            self.errors[identifier] = "installation_unavailable"
            if controller is not None:
                with contextlib.suppress(OSError, ValueError):
                    await controller.close()

    def accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Bound local clients before parsing any request bytes."""
        if self.closed or len(self.tasks) >= 8:
            writer.close()
            return
        task = asyncio.create_task(self.handle(reader, writer))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Serve one bounded typed operation, exposing only sanitized failures."""
        try:
            async with asyncio.timeout(30):
                raw = await reader.readline()
                if len(raw) > 16384:
                    raise ValueError("manager request exceeds bound")
                request = MANAGER_REQUEST.validate_json(raw)
                result = await self.dispatch(request)
                # UTF-8 as written: escaping non-ASCII text would inflate a
                # reply (a catalog's permissions, say) past the bound.
                payload = json.dumps({"result": result}, ensure_ascii=False).encode()
                payload += b"\n"
                limit = (
                    MAX_MANAGED_DISCOVERY_BYTES
                    if isinstance(request, InstalledContractRequest)
                    else 262144
                )
                if len(payload) > limit:
                    raise ValueError("manager response exceeds bound")
                writer.write(payload)
                await writer.drain()
        except ManagerBuildMismatchError as differs:
            with contextlib.suppress(OSError, TimeoutError):
                async with asyncio.timeout(1):
                    writer.write(build_mismatch_payload(differs))
                    await writer.drain()
        except ProtocolUnsupportedError as refused:
            # Named by design: a fixed vocabulary of ints, so the installer
            # and the plugin routes can say what to do next.
            with contextlib.suppress(OSError, TimeoutError):
                async with asyncio.timeout(1):
                    writer.write(refusal_payload(refused))
                    await writer.drain()
        except CatalogRefusedError as refused:
            # Also named: a code and at most an HTTP status, never the address,
            # the credential or the document.
            with contextlib.suppress(OSError, TimeoutError):
                async with asyncio.timeout(1):
                    writer.write(catalog_refusal_payload(refused))
                    await writer.drain()
        except RuntimePathTooLongError as refused:
            # Also named: a code and how many characters too long, never the
            # path. Nothing was journaled or downloaded.
            with contextlib.suppress(OSError, TimeoutError):
                async with asyncio.timeout(1):
                    writer.write(path_refusal_payload(refused))
                    await writer.drain()
        except (OSError, ValueError, TimeoutError):
            with contextlib.suppress(OSError, TimeoutError):
                async with asyncio.timeout(1):
                    writer.write(b'{"error":"manager_operation_refused"}\n')
                    await writer.drain()
        finally:
            writer.close()
            try:
                async with asyncio.timeout(1):
                    await writer.wait_closed()
            except (OSError, TimeoutError):
                # A client that does not consume a response must not hold the
                # manager's shutdown after the request deadline has expired.
                writer.transport.abort()

    def _summary(self, identifier: str) -> dict[str, JsonValue]:
        controller = self.controllers.get(identifier)
        if controller is None:
            return {
                "plugin_id": identifier,
                "error_code": self.errors.get(identifier, "initializing"),
                "service": None,
                "stale": True,
            }
        try:
            selection = controller.selector.current()
            try:
                status = RuntimeServiceStatus.model_validate_json(
                    read_private(controller.root / "service-status.json")
                )
            except FileNotFoundError:
                status = None
            task = controller.service_task
            failed = (
                task is not None
                and task.done()
                and (task.cancelled() or task.exception() is not None)
            )
            stale = (
                status is None
                or controller.service is None
                or status.service_instance != controller.service.instance
                or time.time() - status.observed_at > 90
                or failed
            )
            operation = None
            try:
                if controller.pending.exists():
                    pending = LifecycleOperation.model_validate_json(
                        read_private(controller.pending)
                    )
                    operation = controller.operation(pending.request.operation_id)
                elif selection is not None:
                    operation = controller.operation(selection.operation_id)
            except FileNotFoundError:
                # Older selections created directly by the local selector do not
                # have a controller operation. Never invent an operation to replay.
                pass
            release = (
                self._release_identity(controller.root, selection.runtime_digest)
                if selection is not None
                else None
            )
            return {
                "plugin_id": identifier,
                "release": release.model_dump(mode="json") if release else None,
                "operation_id": operation.request.operation_id if operation else None,
                "operation_state": operation.state if operation else None,
                "error_code": "service_unavailable" if failed else None,
                "selected_digest": selection.runtime_digest if selection else None,
                "selection_revision": selection.revision if selection else 0,
                "enabled": selection.enabled if selection else False,
                "uninstalled": controller.is_uninstalled(selection),
                "service": status.model_dump(mode="json") if status else None,
                "stale": stale,
            }
        except (OSError, ValueError):
            return {
                "plugin_id": identifier,
                "error_code": "installation_unavailable",
                "service": None,
                "stale": True,
            }

    def _release_identity(self, root: Path, digest: str) -> InstalledRelease | None:
        """The selected generation's display identity, read once per digest."""
        cached = self.release_identities.get(digest)
        if cached is not None:
            return cached
        try:
            generation = owned_generation(root, digest)
        except ValueError:
            # Another runtime's folder says nothing about this one.
            return None
        identity = installed_release(generation / "staged.json")
        if identity is not None:
            if len(self.release_identities) >= 64:
                # Bounded: installations are capped at 16, so this only drops
                # identities of generations no longer selected.
                self.release_identities.clear()
            self.release_identities[digest] = identity
        return identity

    async def dispatch(self, request: ManagerRequest) -> dict[str, JsonValue]:
        """Execute the same fixed operations for terminal and authenticated API callers."""
        if self.closed:
            raise ValueError("manager is closing")
        if isinstance(request, ReloadRuntimeRequest):
            return await self._reload(request)
        if isinstance(request, InventoryRequest):
            # Naming reload support lets a host tell a manager from before the
            # request apart from one refusing it, before it sends the request.
            inventory: dict[str, JsonValue] = {
                "installations": [
                    self._summary(identifier) for identifier in self._identifiers()
                ],
                "reload_runtime": True,
            }
            if self.store_trust_retry:
                inventory["store_trust_retry"] = True
            if self.runtime_identity is not None:
                # Present only when known, so a caller can tell the manager
                # it is waiting for from another one that merely answers.
                inventory["runtime"] = {
                    "generation": self.runtime_identity[0],
                    "manifest_sha256": self.runtime_identity[1],
                }
            # Registration is optional display data. Never let its schema or
            # text growth break the existing bounded management inventory.
            rows = inventory["installations"]
            if isinstance(rows, list):
                for row in reversed(rows):
                    if len(json.dumps(inventory).encode()) <= 120000:
                        break
                    if isinstance(row, dict):
                        release = row.get("release")
                        if isinstance(release, dict):
                            release["registration"] = None
            return inventory
        if isinstance(request, AttachmentRequest):
            return await finish_runtime_work(asyncio.create_task(self._attach(request)))
        if isinstance(request, CatalogRequest):
            if request.action == "catalog_status":
                return self.catalog.source_status().model_dump(mode="json")
            # A slow catalog server must not block inventory or attachment
            # renewal behind the manager-wide lock, like release inspection.
            if self.catalog_read.locked():
                raise CatalogRefusedError("catalog_busy", "catalog source is busy")
            async with self.catalog_read:
                verified = await self.catalog.fetch(offline=request.offline)
                host = await self._measured_host()
                renewed = (
                    self.catalog.trust() if self.catalog.on_builtin_store() else None
                )
            deferred: tuple[str, ...] = ()
            if renewed is not None:
                # The read renewed the store's trust: installations bound to
                # the store follow it now, not only at the next periodic
                # refresh. Busy ones are named so the node retries them soon.
                _, deferred = await self._follow_store_trust(
                    renewed, budget=_READ_FOLLOW_SECONDS
                )
            return CatalogRead(
                review=verified.review(
                    skulk_version=host.skulk_version,
                    skulk_build_sha256=host.skulk_build_sha256,
                    platform=host.platform,
                ),
                store_trust_deferred=deferred,
            ).model_dump(mode="json")
        if isinstance(request, CatalogRegistration):
            # Configuration takes the same lock as reads and bindings, so a
            # binding cannot see catalog state change between accepting a
            # listing and configuring the release source.
            if self.catalog_read.locked():
                raise CatalogRefusedError("catalog_busy", "catalog source is busy")
            async with self.catalog_read:
                return (await self.catalog.configure(request.request)).model_dump(
                    mode="json"
                )
        if isinstance(request, CatalogStoreRequest):
            # The same lock as configuration: a binding never sees the source
            # switch between accepting a listing and configuring its release.
            if self.catalog_read.locked():
                raise CatalogRefusedError("catalog_busy", "catalog source is busy")
            async with self.catalog_read:
                return (
                    await self.catalog.use_builtin_store(
                        request.request.expected_revision, offline=request.offline
                    )
                ).model_dump(mode="json")
        if isinstance(request, StoreTrustRequest):
            # A host with nothing installed from the store never contacts it
            # on a schedule. Outside the catalog lock: this reads no catalog
            # state, and the store client fences its own refresh.
            if not self._store_followers():
                return StoreTrustRefresh(
                    trust_revision=None, followed=(), deferred=()
                ).model_dump(mode="json")
            trust = await self.catalog.builtin_store_trust(offline=request.offline)
            if trust is None:
                # Installations follow the store and no verified trust is in
                # force: a failed renewal, refused so the node retries soon.
                raise CatalogRefusedError(
                    "catalog_store_trust_unavailable", "no store trust for followers"
                )
            # The built-in catalog's discovery trust moves with every verified
            # renewal, so a later install from a retained listing is checked
            # against the same trust the followers now hold.
            await self.catalog.apply_store_trust(trust)
            followed, deferred = await self._follow_store_trust(
                trust, budget=_STORE_FOLLOW_SECONDS
            )
            return StoreTrustRefresh(
                trust_revision=trust.revision, followed=followed, deferred=deferred
            ).model_dump(mode="json")
        if isinstance(request, CatalogInstallRequest):
            return (await self._install_from_catalog(request.request)).model_dump(
                mode="json"
            )
        if isinstance(request, ReleaseRequest) and request.action == "inspect_release":
            async with self.guard:
                downloads = self.downloads.get(request.plugin_id)
                if request.plugin_id not in self.controllers or downloads is None:
                    raise ValueError("installation is unavailable")
            # A slow release server must not block inventory, attachment renewal
            # or another installation's lifecycle behind the manager-wide lock.
            return (await downloads.inspect()).model_dump(mode="json")
        async with self.guard:
            return await self._dispatch_installation(request)

    async def _dispatch_installation(
        self,
        request: InstallationRequest
        | InstalledContractRequest
        | SubmitRequest
        | OperationRequest
        | ReleaseRequest
        | InstallSubmission
        | SourceRegistration
        | InstallRecoveryRequest,
    ) -> dict[str, JsonValue]:
        identifier = request.plugin_id
        self._attachment_settled()
        if isinstance(request, InstallationRequest) and request.action == "register":
            await self._register(identifier)
            return self._summary(identifier)
        controller = self.controllers.get(identifier)
        if controller is None:
            raise ValueError("installation is unavailable")
        if isinstance(request, InstalledContractRequest):
            selection = controller.selector.current()
            if selection is None:
                raise ValueError("no selected installed contract")
            document = _OBJECT.validate_json(
                read_private(
                    owned_generation(controller.root, selection.runtime_digest)
                    / "staged.json",
                    _STAGED_METADATA_BYTES,
                )
            )
            runtime = document.get("runtime")
            release = runtime.get("release") if isinstance(runtime, dict) else None
            manifest = release.get("manifest") if isinstance(release, dict) else None
            if not isinstance(manifest, dict):
                raise ValueError("installed contract metadata unavailable")
            if isinstance(runtime, dict) and is_native_runtime(runtime):
                manifest = (
                    InferenceManifest.model_validate_json(canonical_json(manifest))
                    if runtime.get("protocol") == 5
                    else NativeManifest.model_validate_json(canonical_json(manifest))
                ).value()
                contracts = _OBJECT.validate_python(manifest["contracts"], strict=True)
                descriptors = (
                    TypeAdapter(tuple[InferenceDescriptor, ...]).validate_json(
                        json.dumps(contracts["descriptors"])
                    )
                    if runtime.get("protocol") == 5
                    else TypeAdapter(tuple[NativeDescriptor, ...]).validate_json(
                        json.dumps(contracts["descriptors"])
                    )
                )
            else:
                descriptors = TypeAdapter(
                    tuple[CapabilityDescriptor, ...]
                ).validate_json(json.dumps(manifest.get("descriptors")))
            matching = [
                value
                for value in descriptors
                if value.qualified_id == request.qualified_id
            ]
            if (
                len(matching) != 1
                or descriptor_revision(matching[0]) != request.revision
            ):
                raise ValueError("installed contract changed or unavailable")
            raw = matching[0].model_dump_json()
            if len(raw.encode()) > MAX_MANAGED_DESCRIPTOR_BYTES:
                raise ValueError("installed contract exceeds read bound")
            return {
                "plugin_id": identifier,
                "selected_digest": selection.runtime_digest,
                "descriptor": _OBJECT.validate_json(raw),
                "revision": request.revision,
            }
        if isinstance(request, InstallRecoveryRequest):
            return (
                await self.downloads[identifier].recover(
                    request.operation_id, request.expected_source_revision
                )
            ).model_dump(mode="json")
        if isinstance(request, SourceRegistration):
            # The owner's own source and trust now govern the installation;
            # the same record write ends any following of the store's trust.
            return (
                await self.downloads[identifier].configure(request.request)
            ).model_dump(mode="json")
        if isinstance(request, ReleaseRequest):
            downloads = self.downloads[identifier]
            if request.action == "source_status":
                return downloads.source_status().model_dump(mode="json")
            if request.action == "inspect_release":
                raise ValueError("release inspection requires independent dispatch")
            operation = downloads.current()
            return {
                "operation": operation.model_dump(mode="json") if operation else None
            }
        if isinstance(request, InstallSubmission):
            return (
                await self.downloads[identifier].submit(request.request)
            ).model_dump(mode="json")
        if isinstance(request, InstallationRequest) and request.action == "purge":
            await self._purge(identifier, controller)
            return {"plugin_id": identifier, "purged": True}
        if isinstance(request, InstallationRequest):
            selection = controller.selector.current()
            return {
                "installation": self._summary(identifier),
                "selection": selection.model_dump(mode="json") if selection else None,
            }
        if isinstance(request, SubmitRequest):
            return (await controller.submit(request.request)).model_dump(mode="json")
        operation = (
            await controller.recover(request.operation_id)
            if request.action == "recover"
            else controller.operation(request.operation_id)
        )
        return operation.model_dump(mode="json")

    async def _purge(self, identifier: str, controller: RuntimeController) -> None:
        """Remove an uninstalled installation and its retained state; held under the guard.

        Uninstall keeps records, generations, credentials and cleanup state so
        a verified select or activate can reinstall. Purge is the explicit end
        of that: the installation leaves the inventory and its directory goes.
        A live installation, or one with work under way, is refused unchanged.
        """
        selection = controller.selector.current()
        if selection is not None and not controller.is_uninstalled(selection):
            raise ValueError("installation is not uninstalled; uninstall it first")
        if controller.pending.exists() or (
            controller.work is not None and not controller.work.done()
        ):
            raise ValueError("installation has work under way")
        downloads = self.downloads.get(identifier)
        if downloads is not None and (
            downloads.guard.locked()
            or (downloads.work is not None and not downloads.work.done())
        ):
            # A release inspection or download runs outside the manager guard
            # and writes under this installation; purge waits its turn.
            raise ValueError("installation has release work under way")
        root = self.installations / identifier

        async def remove() -> None:
            # Held for the whole removal: an inspection that arrives now finds
            # the source busy, then closed, and never recreates the directory.
            async with (
                downloads.guard if downloads is not None else contextlib.nullcontext()
            ):
                await controller.close()
                if downloads is not None:
                    await downloads.close()
                # The directory goes before the manager forgets the installation:
                # a removal that fails on disk leaves a closed, still-listed
                # installation that the same purge can be asked for again.
                # A purged installation must not retain an old host role seed
                # or consume the native directory's bounded binding inventory.
                binding = self.root / "native-host-bindings" / (identifier + ".json")
                if binding.parent.exists():
                    remove_private(binding)
                await asyncio.to_thread(shutil.rmtree, root)
                sync_directory(self.installations)
                self.controllers.pop(identifier, None)
                self.downloads.pop(identifier, None)
                self.errors.pop(identifier, None)

        # Owned to the end: a caller that gives up mid-removal must not leave a
        # deleting thread racing the next registration of the same identity.
        await finish_runtime_work(asyncio.create_task(remove()))

    def _attachment_settled(self) -> None:
        try:
            attachment = AttachmentJournal.model_validate_json(
                read_private(self.root / "attachment.json")
            )
        except FileNotFoundError:
            return
        if attachment.state == "pending":
            # Registration must not introduce an owner outside the recorded
            # membership while a partially written attachment is unresolved.
            raise ValueError("attachment recovery is required")

    async def _register(self, identifier: str) -> None:
        """Register ``identifier`` if new and load it; held under the manager guard."""
        identifiers = self._identifiers()
        if identifier not in identifiers:
            if len(identifiers) >= 16:
                raise ValueError("installation count exceeds bound")
            root = self.installations / identifier
            private_directory(root)
            write_private(
                root / "owner.json",
                self.settings.owner_binding().model_dump_json().encode(),
            )
        if identifier not in self.controllers:
            await self._load(identifier)

    async def _follow_store_trust(
        self, trust: RuntimeTrust, *, budget: float
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Bring every store-bound installation's trust up to ``trust``.

        Held under the manager guard, like other installation changes. Every
        installation shares one deadline of ``budget`` seconds for its fence:
        an installation that is busy (a download, another source change, or
        a fence held past the deadline) or unreadable is deferred to a retry;
        a failure here never fails the request that triggered it.

        Returns:
            The installations whose trust changed, and those deferred.
        """
        changed: list[str] = []
        deferred: list[str] = []
        deadline = time.monotonic() + budget
        async with self.guard:
            for identifier in self._store_followers():
                downloads = self.downloads[identifier]
                try:
                    if await downloads.follow_trust(
                        trust, wait_seconds=max(0.0, deadline - time.monotonic())
                    ):
                        changed.append(identifier)
                except (OSError, ValueError):
                    deferred.append(identifier)
            # Whoever asked for this follow (the node, the dashboard or a
            # terminal read), the node learns of a deferral from its next
            # inventory read and retries within minutes.
            self.store_trust_retry = bool(deferred)
        return tuple(changed), tuple(deferred)

    def _store_followers(self) -> list[str]:
        """Loaded installations whose trust follows the built-in store."""
        try:
            identifiers = self._identifiers()
        except (OSError, ValueError):
            return []
        return [
            identifier
            for identifier in identifiers
            if identifier in self.downloads
            and self.downloads[identifier].follows_store()
        ]

    async def _measured_host(self) -> QualifiedHost:
        if self.host is None or (self.host.done() and self.host.exception()):
            self.host = asyncio.create_task(asyncio.to_thread(measure_host))
        # A request that times out does not cancel the measurement; the next
        # one reuses the same task instead of starting another tree hash.
        return await asyncio.shield(self.host)

    async def _install_from_catalog(
        self, install: CatalogInstall
    ) -> CatalogInstallation:
        """Bind one installation to a reviewed listing, then inspect its release.

        The listing is taken from the retained catalog under the reviewed
        digest, verified again; its feed becomes the installation's source
        and the discovery trust its publisher trust, with the catalog
        credential only when the feed shares the catalog's origin. The
        release record is then inspected through the ordinary path and must
        be the record the listing names. Staging and activation stay
        separate consents on the existing requests.
        """
        host = await self._measured_host()
        # The accepted listing is read and the source bound under the catalog
        # read lock as well as the manager guard: a concurrent catalog read
        # is refused as busy rather than superseding the reviewed digest
        # between its check and the binding.
        if self.catalog_read.locked():
            raise CatalogRefusedError("catalog_busy", "catalog source is busy")
        async with self.catalog_read, self.guard:
            if self.catalog.on_builtin_store():
                # A periodic renewal may have verified newer store trust since
                # the listing was read; consent is checked against it, never
                # against an older trust it already replaced.
                latest = await self.catalog.builtin_store_trust(offline=True)
                if latest is not None:
                    await self.catalog.apply_store_trust(latest)
            verified = self.catalog.accepted(
                install.catalog_sha256, now=int(time.time())
            )
            entry = verified.entry(
                install.bundle_id, install.sequence, install.runtime_platform
            )
            if entry is None:
                raise ValueError("release is not listed in the accepted catalog")
            discovery = self.catalog.trust()
            # A listing accepted from the current source came from the store
            # exactly when the store is that source.
            from_store = self.catalog.on_builtin_store()
            if (
                entry.publisher not in discovery.publishers
                or entry.publisher in discovery.revoked_publishers
            ):
                raise ValueError(
                    "listed release publisher is not trusted for discovery"
                )
            listing = verified.entry_review(
                entry,
                skulk_version=host.skulk_version,
                skulk_build_sha256=host.skulk_build_sha256,
                platform=host.platform,
            )
            if not listing.matches_host:
                raise ValueError("listed release does not match this host")
            token = self.catalog.credential_for(entry.feed_url)
            self._attachment_settled()
            identifier = (
                install.plugin_id
                if install.plugin_id is not None
                else "managed." + uuid4().hex
            )
            await self._register(identifier)
            controller = self.controllers.get(identifier)
            downloads = self.downloads.get(identifier)
            if controller is None or downloads is None:
                raise ValueError("installation is unavailable")
            selection = controller.selector.current()
            retained = downloads.current()
            if retained is not None and retained.state == "recovery_required":
                raise ValueError(
                    "an interrupted installation needs explicit recovery "
                    "before the source is bound to a listing"
                )
            # The same refusals the guided installer makes before any
            # transfer, here before the source is touched: an existing
            # installation keeps its bundle and never goes back. A retained
            # staged release with no selection counts like the installer's
            # own high-water mark.
            installed = (
                selection.bundle_id
                if selection is not None
                else retained.review.bundle_id
                if retained is not None
                else None
            )
            if installed is not None and installed != entry.bundle_id:
                raise ValueError(
                    "the listed release belongs to another bundle; "
                    "install it as a new installation"
                )
            highest = max(
                selection.highest_sequence if selection is not None else 0,
                retained.review.sequence if retained is not None else 0,
            )
            if entry.sequence < highest:
                raise ValueError(
                    "the listed release is older than the installed one; "
                    "rollback is an explicit lifecycle operation"
                )
            try:
                previous: ReleaseSource | None = downloads.source()
            except FileNotFoundError:
                previous = None
            following = downloads.follows_store()
            # A store binding replaces the trust wholesale; if the listing is
            # then refused, the installation must return to this authority.
            try:
                previous_trust: RuntimeTrust | None = RuntimeTrust.model_validate_json(
                    read_private(downloads.root / "publisher-trust.json")
                )
            except FileNotFoundError:
                previous_trust = None
            # An installation that already took a newer store trust keeps it:
            # a binding never moves it back to the catalog's older view.
            taken = downloads.followed_store_trust() if from_store else None
            keep_newer = taken is not None and taken.revision > discovery.revision
            source = await downloads.configure(
                SourceUpdate(
                    expected_revision=downloads.source_status().revision,
                    base_url=entry.feed_url,
                    metadata_filename="release.json",
                    trust=None
                    if keep_newer
                    else _store_release_trust(
                        downloads, entry.publisher, discovery, following=following
                    )
                    if from_store
                    else _release_trust(
                        downloads, entry.publisher, discovery, now=int(time.time())
                    ),
                    token=SecretStr(token) if token is not None else None,
                    # A credential the installation already holds for this
                    # feed address is kept when the catalog's own cannot be
                    # presented; only a feed elsewhere starts anonymous.
                    clear_token=token is None
                    and not (
                        previous is not None
                        and previous.base_url == entry.feed_url
                        and previous.credential_reference is not None
                    ),
                ),
                # The store's trust applies as published; a private catalog's
                # binding keeps the installation's revocations as before.
                carry_revocations=not from_store,
                follows_store=from_store,
                store_trust=taken
                if keep_newer
                else store_trust_record(discovery)
                if from_store
                else None,
            )
        # Inspection reaches the feed; like inspect_release it runs outside
        # the manager-wide lock so a slow server blocks nothing else.
        try:
            review = await downloads.inspect()
            if not _listing_matches(listing, entry.release_sha256, review, downloads):
                raise ValueError(
                    "the release served at the listed feed differs from the listing"
                )
        except (OSError, ValueError, asyncio.CancelledError):
            # A refused listing (a feed that fails, a record other than the
            # listed one, the installer fence held by another operation, or
            # the request deadline cancelling a slow inspection) leaves an
            # existing installation on the source it had: later plain
            # upgrades and recovery must not read the feed that just failed.
            # A new installation keeps the listed source (nothing is selected
            # there) so the plain path can retry it. The restore is shielded
            # so the cancellation that reached this task cannot cut it short.
            if previous is not None:
                await asyncio.shield(
                    self._restore_source(
                        downloads,
                        previous,
                        source.revision,
                        previous_trust=previous_trust if from_store else None,
                        following=following,
                    )
                )
            raise
        return CatalogInstallation(
            plugin_id=identifier, listing=listing, source=source, review=review
        )

    async def _restore_source(
        self,
        downloads: RuntimeDownloads,
        previous: ReleaseSource,
        revision: int,
        *,
        previous_trust: RuntimeTrust | None,
        following: bool,
    ) -> None:
        """Put an installation's source back after a refused catalog binding.

        The prior credential file is retained by configuration, so the same
        token is supplied again under a fresh reference. A private catalog's
        binding only tightened trust, so its trust is left as raised. A store
        binding replaced the trust wholesale (publishers, expiry,
        revocations), so ``previous_trust`` is given and its content is put
        back at the installation's next trust revision, which the installer's
        trust floor requires to rise. The restored source record carries
        ``following``, the follower status it had, and the store revision it
        had taken. Source and trust go back as one journaled step under the
        manager guard. A restore
        that itself fails is named, so the operator inspects source status
        rather than trusting the refusal alone.
        """
        token: str | None = None
        try:
            if previous.credential_reference is not None:
                token = read_private(
                    downloads.root / "feed-credentials" / previous.credential_reference,
                    8192,
                ).decode("ascii")
            async with self.guard:
                await downloads.configure(
                    SourceUpdate(
                        expected_revision=revision,
                        base_url=previous.base_url,
                        metadata_filename=previous.metadata_filename,
                        token=SecretStr(token) if token is not None else None,
                        clear_token=token is None,
                    ),
                    follows_store=following,
                    store_trust=previous.store_trust,
                    # The earlier trust goes back in the same journaled step as
                    # the source, so no crash leaves the old feed under the
                    # store's trust.
                    restore_trust=previous_trust,
                )
        except (OSError, ValueError):
            raise ValueError(
                "listed feed refused and the prior source could not be restored; "
                "inspect source status"
            ) from None

    async def close(self) -> None:
        """Stop new clients, finish accepted work and close every owned runtime."""
        self.closed = True
        if self.close_task is None:
            self.close_task = asyncio.create_task(self._close())
        await finish_runtime_work(self.close_task)

    async def _close(self) -> None:
        if self.server is not None:
            self.server.close()
        try:
            if self.tasks:
                await finish_runtime_work(asyncio.create_task(self._finish_clients()))
            if self.boot is not None:
                await finish_runtime_work(self.boot)
        finally:
            try:
                results = await asyncio.gather(
                    *(controller.close() for controller in self.controllers.values()),
                    *(downloads.close() for downloads in self.downloads.values()),
                    self.catalog.close(),
                    return_exceptions=True,
                )
                if any(isinstance(result, BaseException) for result in results):
                    raise ValueError("one or more runtime controllers failed to close")
            finally:
                try:
                    if self.server is not None:
                        await self.server.wait_closed()
                    if self.lock is not None:
                        discard(self.path)
                finally:
                    # A failed socket unlink is diagnosable on the next start;
                    # it must not leak manager ownership after all children close.
                    if self.lock is not None:
                        self.lock.close()
                        self.lock = None

    async def _finish_clients(self) -> None:
        await asyncio.gather(*self.tasks)


async def manager_request(root: Path, request: ManagerRequest) -> dict[str, JsonValue]:
    """Call a protected local manager without retrying any failed submission."""
    path = manager_socket(root)
    if not endpoint_is_private(path):
        raise ValueError("manager socket is not protected")
    limit = (
        MAX_MANAGED_DISCOVERY_BYTES
        if isinstance(request, InstalledContractRequest)
        else 262144
    )
    async with asyncio.timeout(35):
        reader, writer = await connect(path, limit=limit + 1)
        try:
            payload = request.model_dump(mode="json")
            if (
                isinstance(request, SourceRegistration | CatalogRegistration)
                and request.request.token is not None
            ):
                # SecretStr redacts diagnostics by default. Only this protected
                # local wire path replaces the redaction with the supplied value.
                payload["request"]["token"] = request.request.token.get_secret_value()
            writer.write(json.dumps(payload).encode() + b"\n")
            await writer.drain()
            payload = await reader.readline()
            if len(payload) > limit:
                raise ValueError("manager response exceeds bound")
            return _OBJECT.validate_json(payload)
        finally:
            writer.close()
            await writer.wait_closed()


async def _serve(root: Path) -> None:
    stopped = asyncio.Event()
    manager = RuntimeManager(root, request_stop=stopped.set)
    with stop_on_signal(stopped):
        try:
            await manager.start()
            await stopped.wait()
        finally:
            await finish_runtime_work(asyncio.create_task(manager.close()))


def main() -> None:
    """Run the fixed service or send one typed JSON request through its local socket."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serve", "call"))
    parser.add_argument("--root", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        root = cast(Path, arguments.root)
        if cast(str, arguments.mode) == "serve":
            asyncio.run(_serve(root))
        else:
            raw = sys.stdin.buffer.read(16385)
            if len(raw) > 16384:
                raise ValueError("manager request exceeds bound")
            result = asyncio.run(
                manager_request(root, MANAGER_REQUEST.validate_json(raw))
            )
            print(json.dumps(result))
            if "error" in result:
                raise SystemExit(1)
    except (OSError, ValueError, TimeoutError):
        print(
            "plugin manager unavailable; inspect local setup and service status",
            file=sys.stderr,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
