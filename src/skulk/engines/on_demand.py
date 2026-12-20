"""Engine packages a node can install when a model needs one.

A node that already holds a package offers it from disk
(``skulk.engines.inventory``). This module covers the step before that: a
package the node does not hold yet but could install. Such a package is
offered the way the built-in on-demand engines are, so a placement can choose
it, the launch says the engine installs first, and the worker installs it
beside the model download.

What a node offers is read from the package list it last verified and kept,
with no network access, so gathering node facts stays quick and works when
the store cannot be reached. Fetching a newer list and installing a package
are the only steps here that use the network, and each is a separate call.

Every gate that stops a built-in engine from being installed on demand stops
a package too: installs are turned off
(``SKULK_NO_ENGINE_AUTOPROVISION=1``), the node does not run models, or
engine packages are turned off (the cluster setting
``engines.packages_enabled``, or ``SKULK_ENGINE_PACKAGES_DISABLE=1`` at
launch).
"""

import os
import platform
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, final

import httpx
import yaml
from loguru import logger
from pydantic import ValidationError

from skulk.engines.inventory import installed_engine_for_backend
from skulk.engines.protocol import PROTOCOL_VERSIONS_SUPPORTED
from skulk.extensions.capability_store import (
    StoreTrustClient,
    StoreTrustUnavailableError,
)
from skulk.extensions.runtime_artifacts import RuntimeTrust, current_platform
from skulk.provisioning.engine_index import (
    ENGINE_STORE_URL,
    EngineChannel,
    EngineIndexClient,
    EngineIndexEntry,
    EngineIndexRefusedError,
    VerifiedEngineIndex,
    installable_engine_packages,
)
from skulk.provisioning.engine_install import (
    ENGINE_PACKAGES_DIR,
    HttpPackageSource,
    InstalledEngine,
    activate_engine_generation,
    install_engine_package,
    installed_engine_generation,
    verify_installed_engine,
)
from skulk.provisioning.engine_packages import (
    MAX_ENGINE_MANIFEST_BYTES,
    EngineHost,
    EngineHostRequirements,
    EngineLane,
    EnginePackageRefusedError,
    check_engine_host,
    engine_host_refusal,
    verify_engine_manifest,
)
from skulk.provisioning.engine_trust import engine_trust_client, load_engine_trust
from skulk.provisioning.llama_server import AUTOPROVISION_OPT_OUT_ENV
from skulk.shared.backends import engine_packages_disabled, package_engine_of
from skulk.shared.models.engine_memory_settings import (
    engine_package_memory_settings,
)
from skulk.shared.types.engine_packages import (
    MAX_NODE_ENGINE_PACKAGES,
    NodeEnginePackage,
)
from skulk.shared.types.engine_pins import EnginePackagePin
from skulk.shared.types.node_facts import NodeFacts
from skulk.shared.types.profiling import NodeResources
from skulk.shared.version import get_skulk_version
from skulk.store.config import (
    SkulkConfig,
    engine_package_channel,
    load_skulk_config,
)

_MANIFEST_NAME: Final = "manifest.json"
_FETCH_SECONDS: Final = 8.0


@final
class EnginePackageInstallError(Exception):
    """An on-demand package install stopped at a named step.

    Attributes:
        step: The step that failed, phrased for an operator.
        detail: The reason, for this node's log.
    """

    def __init__(self, step: str, detail: str) -> None:
        """Record the failed step and its reason."""
        super().__init__(f"{step}: {detail}")
        self.step: Final = step
        self.detail: Final = detail


def followed_channels(
    read_settings: Callable[[], SkulkConfig | None] = load_skulk_config,
) -> frozenset[EngineChannel]:
    """The package channels this node installs from, read from Settings.

    The choice is the cluster setting ``engines.package_channel``. It is read
    from the node's saved settings and never from the launch environment,
    because a packaged Skulk has no environment a person can change. Settings
    that cannot be read mean released builds only: a node must not start
    installing builds that are still being tested because a file is damaged.

    Args:
        read_settings: Reads the node's saved settings, for tests.

    Returns:
        ``stable`` alone, or ``stable`` and ``candidate``.
    """
    try:
        config = read_settings()
    except (ValidationError, yaml.YAMLError, OSError) as error:
        logger.debug(f"Engine packages: Settings could not be read ({error})")
        return frozenset({"stable"})
    if engine_package_channel(config) == "candidate":
        return frozenset({"stable", "candidate"})
    return frozenset({"stable"})


def on_demand_gates_pass(environ: Mapping[str, str] | None = None) -> bool:
    """Whether this node may install an engine package at all.

    The same switches that stop a built-in engine from installing on demand,
    plus the engine-package off switch.
    """
    env = os.environ if environ is None else environ
    return (
        not engine_packages_disabled()
        and env.get(AUTOPROVISION_OPT_OUT_ENV, "").strip() != "1"
        and env.get("SKULK_NODE_PARTICIPATION", "").strip().lower() in ("", "full")
    )


def engine_host_of(
    facts: NodeFacts, *, platform_name: str | None = None
) -> EngineHost | None:
    """Describe this node the way a package's requirements are judged.

    The accelerator classes and exact device targets come from the node's
    observed hardware. An undetected device target is left out, which a
    package's requirements treat as unknown rather than as a mismatch.

    Args:
        facts: The node's observed facts.
        platform_name: The artifact family, for tests; the running host's by
            default.

    Returns:
        The host description, or ``None`` on an operating system no package
        is built for.
    """
    try:
        family = platform_name if platform_name is not None else current_platform()
    except ValueError:
        return None
    nvidia = facts.gpus_of("nvidia")
    amd = facts.gpus_of("amd")
    lanes: set[EngineLane] = {"cpu"}
    if facts.platform == "darwin":
        lanes.add("metal")
    else:
        if nvidia:
            lanes.add("cuda")
        if amd:
            lanes.add("rocm")
        if nvidia or amd or any(gpu.vendor == "intel" for gpu in facts.gpus):
            lanes.add("vulkan")
    targets = {
        gpu.gpu_architecture for gpu in amd if gpu.gpu_architecture is not None
    } | {
        "sm_" + gpu.compute_capability.replace(".", "")
        for gpu in nvidia
        if gpu.compute_capability is not None
    }
    return EngineHost(
        platform=family,
        lanes=frozenset(lanes),
        compute_targets=frozenset(targets),
        skulk_version=get_skulk_version(),
        control_protocols=(
            PROTOCOL_VERSIONS_SUPPORTED[0],
            PROTOCOL_VERSIONS_SUPPORTED[-1],
        ),
        python_version=platform.python_version(),
    )


def retained_engine_trust_or_none(
    trust_client: StoreTrustClient | None = None,
) -> RuntimeTrust | None:
    """Read the retained engine trust without network I/O or expiry failure."""
    reader = trust_client if trust_client is not None else engine_trust_client()
    try:
        return reader.last_known_good(now=0)
    except (StoreTrustUnavailableError, OSError, ValueError):
        return None


def check_installed_build_not_revoked(
    installed: InstalledEngine,
    trust: RuntimeTrust | None,
) -> None:
    """Refuse an installed build whose publisher or artifacts were revoked."""
    if trust is None:
        return
    claims = installed.claims
    if claims.publisher in trust.revoked_publishers:
        raise EnginePackageRefusedError(
            "trust_refused", "the publisher of this engine build has been revoked"
        )
    pinned = {installed.digest, claims.archive.sha256, claims.adapter.sha256} | {
        requirement.sha256 for requirement in claims.external_requirements
    }
    if claims.descriptor is not None:
        pinned.add(claims.descriptor.sha256)
    if pinned & set(trust.revoked_artifacts):
        raise EnginePackageRefusedError(
            "artifact_revoked", "the package or one of its files has been revoked"
        )


def _kept_index(
    trust_client: StoreTrustClient | None,
    index_client: EngineIndexClient | None,
    now: int,
) -> VerifiedEngineIndex | None:
    """The kept package list under the kept engine trust; no network."""
    trust_reader = trust_client if trust_client is not None else engine_trust_client()
    index_reader = index_client if index_client is not None else EngineIndexClient()
    try:
        trust = trust_reader.last_known_good(now=now)
        return index_reader.kept(trust, now=now)
    except (StoreTrustUnavailableError, EngineIndexRefusedError):
        return None


def recommended_engine_packages(
    facts: NodeFacts,
    *,
    environ: Mapping[str, str] | None = None,
    channels: frozenset[EngineChannel] | None = None,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    platform_name: str | None = None,
    now: int | None = None,
) -> dict[str, EngineIndexEntry]:
    """Return the followed-channel recommended build per backend tag from cache.

    Unlike ``engine_package_offers``, this includes backend tags the node
    already holds on disk so update inventory reports newer channel builds
    independently of active and pinned builds (UP1). Never touches the network.
    """
    env = os.environ if environ is None else environ
    if engine_packages_disabled() or env.get(
        "SKULK_NODE_PARTICIPATION", ""
    ).strip().lower() not in ("", "full"):
        return {}
    host = engine_host_of(facts, platform_name=platform_name)
    if host is None:
        return {}
    current = now if now is not None else int(time.time())
    try:
        index = _kept_index(trust_client, index_client, current)
    except (OSError, ValueError):
        return {}
    if index is None:
        return {}
    packaged = bool(getattr(sys, "frozen", False))
    return {
        tag: entry
        for tag, entry in installable_engine_packages(
            index,
            host,
            channels=channels if channels is not None else followed_channels(),
        ).items()
        if not (packaged and entry.adapter_python_requires is not None)
    }


def _staged_entry_for_pin(
    engine_id: str,
    lane: EngineLane,
    digest: str,
    host: EngineHost,
    *,
    packaged: bool,
    trust: RuntimeTrust | None,
    root: Path,
) -> EngineIndexEntry | None:
    """Synthesize an offer entry for a pinned build already staged on disk."""
    try:
        installed = installed_engine_generation(engine_id, lane, digest, root=root)
        check_installed_build_not_revoked(installed, trust)
    except (EnginePackageRefusedError, OSError):
        return None
    claims = installed.claims
    if (
        claims.engine_id != engine_id
        or claims.lane != lane
        or (packaged and claims.adapter.python_requires is not None)
    ):
        return None
    needs = EngineHostRequirements(
        platform=claims.platform,
        lane=claims.lane,
        compute_targets=claims.compute_targets,
        skulk_versions=claims.skulk_versions,
        control_protocol=claims.control_protocol,
        python_requires=claims.adapter.python_requires,
    )
    if engine_host_refusal(needs, host) is not None:
        return None
    total_download = max(
        1,
        claims.archive.size
        + claims.adapter.size
        + sum(req.size for req in claims.external_requirements),
    )
    return EngineIndexEntry(
        engine_id=claims.engine_id,
        engine_version=claims.engine_version,
        generation=claims.generation,
        channel="stable",
        platform=claims.platform,
        lane=claims.lane,
        compute_targets=claims.compute_targets,
        skulk_versions=claims.skulk_versions,
        control_protocol=claims.control_protocol,
        adapter_python_requires=claims.adapter.python_requires,
        manifest_digest=installed.digest,
        directory=f"{claims.engine_id}/{claims.lane}/{installed.digest}",
        download_bytes=total_download,
        conservative_overhead_bytes=claims.conservative_overhead_bytes,
    )


def engine_package_offers(
    facts: NodeFacts,
    *,
    environ: Mapping[str, str] | None = None,
    channels: frozenset[EngineChannel] | None = None,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    platform_name: str | None = None,
    now: int | None = None,
    pinned_builds: Mapping[tuple[str, str], str] | None = None,
    root: Path = ENGINE_PACKAGES_DIR,
) -> dict[str, EngineIndexEntry]:
    """The package builds this node would install on demand, by backend tag.

    Reads only the kept package list (and staged generations on disk when a
    lane is pinned). A tag the node already holds an active package for is not
    offered again: moving an installed engine to a newer build is an explicit
    action, never a side effect of launching a model. When a lane is pinned to
    an exact build ``P``, first-use selection offers ``P`` only and never falls
    back to an unpinned newer recommendation.
    """
    if not on_demand_gates_pass(environ):
        return {}
    host = engine_host_of(facts, platform_name=platform_name)
    if host is None:
        return {}
    current = now if now is not None else int(time.time())
    try:
        index = _kept_index(trust_client, index_client, current)
    except (OSError, ValueError):
        index = None
    if index is None and not pinned_builds:
        return {}
    packaged = bool(getattr(sys, "frozen", False))
    chosen: dict[str, EngineIndexEntry] = (
        {
            tag: entry
            for tag, entry in installable_engine_packages(
                index,
                host,
                channels=channels if channels is not None else followed_channels(),
            ).items()
            if tag not in facts.engine_package_builds
            and not (packaged and entry.adapter_python_requires is not None)
        }
        if index is not None
        else {}
    )
    if not pinned_builds:
        return chosen
    retained_trust = retained_engine_trust_or_none(trust_client)
    for (engine_id, raw_lane), pinned_digest in sorted(pinned_builds.items()):
        if "." not in engine_id:
            continue
        engine_name = engine_id.split(".", 1)[1]
        tag = f"{engine_name}-{raw_lane}"
        existing = chosen.get(tag)
        if existing is not None and (
            existing.engine_id == engine_id and existing.lane == raw_lane
        ):
            chosen.pop(tag, None)
        if (
            tag in facts.engine_package_builds
            or package_engine_of(tag) != engine_name
        ):
            continue
        matched: EngineIndexEntry | None = None
        if index is not None:
            matched = next(
                (
                    candidate
                    for candidate in index.claims.entries
                    if candidate.engine_id == engine_id
                    and candidate.lane == raw_lane
                    and candidate.manifest_digest == pinned_digest
                    and engine_host_refusal(candidate.requirements, host) is None
                    and not (
                        packaged and candidate.adapter_python_requires is not None
                    )
                ),
                None,
            )
        if matched is None and raw_lane in ("metal", "cuda", "rocm", "vulkan", "cpu"):
            matched = _staged_entry_for_pin(
                engine_id,
                raw_lane,
                pinned_digest,
                host,
                packaged=packaged,
                trust=retained_trust,
                root=root,
            )
        if matched is not None:
            chosen[tag] = matched
    return chosen


def _update_is_available(
    package: NodeEnginePackage, recommended: EngineIndexEntry
) -> bool:
    """Whether ``recommended`` represents an available update for ``package``."""
    if package.status == "offered":
        return (
            recommended.manifest_digest != package.build
            and (
                package.generation is None
                or recommended.generation >= package.generation
            )
        )
    if package.status == "active":
        return (
            recommended.manifest_digest != package.build
            and (
                package.generation is None
                or recommended.generation >= package.generation
            )
        )
    if package.status == "staged":
        return recommended.manifest_digest not in package.installed_builds
    return recommended.manifest_digest != package.build


def offered_engine_package_reports(
    offers: Mapping[str, EngineIndexEntry],
    *,
    recommendations: Mapping[str, EngineIndexEntry] | None = None,
) -> tuple[NodeEnginePackage, ...]:
    """Each offered build as the cluster's engines report shows it, by tag."""
    reports: list[NodeEnginePackage] = []
    for tag, entry in sorted(offers.items()):
        rec = (
            recommendations.get(tag)
            if recommendations is not None
            else entry
        )
        if rec is not None and (
            rec.engine_id != entry.engine_id or rec.lane != entry.lane
        ):
            rec = None
        base = NodeEnginePackage(
            engine_id=entry.engine_id,
            lane=entry.lane,
            backend_tag=tag,
            status="offered",
            build=entry.manifest_digest,
            engine_version=entry.engine_version,
            generation=entry.generation,
            channel=entry.channel,
            download_bytes=entry.download_bytes,
            overhead_bytes=entry.conservative_overhead_bytes,
            available_build=None if rec is None else rec.manifest_digest,
            available_engine_version=None if rec is None else rec.engine_version,
            available_generation=None if rec is None else rec.generation,
            available_channel=None if rec is None else rec.channel,
            available_download_bytes=None if rec is None else rec.download_bytes,
        )
        if rec is not None and _update_is_available(base, rec):
            base = base.model_copy(update={"update_available": True})
        reports.append(base)
    return tuple(reports)


def with_available_engine_updates(
    held: Sequence[NodeEnginePackage],
    offers: Mapping[str, EngineIndexEntry],
    recommendations: Mapping[str, EngineIndexEntry] | None = None,
) -> tuple[NodeEnginePackage, ...]:
    """Combine disk-held lanes with first-use offers and channel update truth."""
    recs = recommendations if recommendations is not None else offers
    combined: list[NodeEnginePackage] = []
    held_lanes: set[tuple[str, str]] = set()
    for package in held:
        held_lanes.add((package.engine_id, package.lane))
        rec = recs.get(package.backend_tag)
        if rec is not None and (
            rec.engine_id != package.engine_id or rec.lane != package.lane
        ):
            rec = None
        offer = offers.get(package.backend_tag)
        if offer is not None and (
            offer.engine_id != package.engine_id or offer.lane != package.lane
        ):
            offer = None
        updates: dict[str, object] = {}
        if rec is not None:
            updates["available_build"] = rec.manifest_digest
            updates["available_engine_version"] = rec.engine_version
            updates["available_generation"] = rec.generation
            updates["available_channel"] = rec.channel
            updates["available_download_bytes"] = rec.download_bytes
            updates["update_available"] = _update_is_available(package, rec)
        if (
            package.status == "staged"
            and offer is not None
            and package.overhead_bytes is None
        ):
            updates["overhead_bytes"] = offer.conservative_overhead_bytes
        combined.append(package.model_copy(update=updates) if updates else package)
    for report in offered_engine_package_reports(offers, recommendations=recs):
        if (report.engine_id, report.lane) not in held_lanes:
            combined.append(report)
    combined.sort(key=lambda package: (package.engine_id, package.lane))
    return tuple(combined[:MAX_NODE_ENGINE_PACKAGES])


def _pinned_row(
    row: NodeEnginePackage,
    pin: EnginePackagePin,
    *,
    root: Path,
    facts: NodeFacts | None,
) -> NodeEnginePackage | None:
    """Resolve a pin on the target worker only. Never borrow another build's metadata."""
    from skulk.engines.compatibility_profiles import profile_runtime_ready
    from skulk.engines.inventory import engine_build_fit_refusal
    from skulk.engines.verified_offers import package_requirements

    digest = pin.pinned_build
    if digest is None:
        return row
    if digest not in row.installed_builds:
        return None
    try:
        installed = installed_engine_generation(
            pin.engine_id, pin.lane, digest, root=root
        )
        check_installed_build_not_revoked(installed, retained_engine_trust_or_none())
    except (EnginePackageRefusedError, OSError, ValueError):
        return None
    claims = installed.claims
    if (
        claims.engine_id != pin.engine_id
        or claims.lane != pin.lane
        or installed.digest != digest
        or engine_build_fit_refusal(claims)
    ):
        return None
    if facts is not None:
        host = engine_host_of(facts)
        if (
            host is None
            or engine_host_refusal(package_requirements(claims), host)
            or not profile_runtime_ready(installed.descriptor, claims.lane, facts)
        ):
            return None
    active_lane = row.status == "active"
    if not active_lane and not on_demand_gates_pass():
        return None
    return row.model_copy(
        update={
            "build": digest,
            "status": "active" if active_lane else "offered",
            "publisher": claims.publisher,
            "generation": claims.generation,
            "engine_version": claims.engine_version,
            "channel": None,
            "descriptor": installed.descriptor.model_dump(mode="json")
            if installed.descriptor
            else None,
            "overhead_bytes": claims.conservative_overhead_bytes,
            "download_bytes": None if active_lane else 0,
            "update_available": bool(
                row.available_build
                and row.available_build != digest
                and (row.available_generation or 0) >= claims.generation
            ),
        }
    )


def constrain_resources_to_pins(
    resources: NodeResources,
    pins_for_node: Mapping[str, EnginePackagePin] | None,
    *,
    root: Path | None = None,
    facts: NodeFacts | None = None,
) -> NodeResources:
    """Apply policy locally or check a remote worker's already resolved report.

    Without a worker root, never consult the master's disk or substitute an
    advertised installed digest for missing worker proof. Wait for telemetry
    from the matching pin revision, including an explicit unpin tombstone.
    """
    if not pins_for_node:
        return resources
    packages = list(resources.engine_packages)
    backends = set(resources.backends)
    on_demand = set(resources.on_demand_backends)
    builds = dict(resources.engine_builds)
    offers = dict(resources.installable_engine_builds)
    settings = dict(resources.engine_memory_settings)
    for slot, pin in pins_for_node.items():
        tag = pin.backend_tag
        if package_engine_of(tag) != pin.engine_id.partition(".")[2]:
            continue
        matching = [i for i, item in enumerate(packages) if item.backend_tag == tag]
        row = packages[matching[0]] if len(matching) == 1 else None
        if row and (
            row.engine_id != pin.engine_id
            or row.lane != pin.lane
            or row.status == "unusable"
            or slot != pin.slot
        ):
            row = None
        if row and root is None:
            effective = offers.get(tag) if tag in on_demand else builds.get(tag)
            if (
                row.pin_revision == pin.revision
                and row.pinned_build == pin.pinned_build
                and row.build == effective
                and (pin.pinned_build is None or effective == pin.pinned_build)
                and row.status == ("offered" if tag in on_demand else "active")
            ):
                continue
            row = None
        if row and root is not None:
            if pin.pinned_build is not None:
                if pin.pinned_build in row.installed_builds:
                    row = _pinned_row(row, pin, root=root, facts=facts)
                elif facts is not None:
                    from skulk.engines.offer_store import (
                        discovery_reports,
                        verified_engine_package_offers,
                    )

                    proofs = verified_engine_package_offers(
                        facts.model_copy(update={"engine_package_builds": {}}),
                        pinned_builds={(pin.engine_id, pin.lane): pin.pinned_build},
                    )
                    proof = proofs.get(tag)
                    if proof is None or proof.entry.manifest_digest != pin.pinned_build:
                        row = None
                    else:
                        row = discovery_reports(
                            (
                                row.model_copy(
                                    update={"status": "staged", "publisher": None}
                                ),
                            ),
                            {tag: proof},
                            {},
                        )[0]
                        row = row.model_copy(
                            update={
                                "update_available": bool(
                                    row.available_build
                                    and row.available_build != row.build
                                    and (row.available_generation or 0)
                                    >= (row.generation or 0)
                                )
                            }
                        )
                else:
                    row = None
            elif row.pinned_build is not None:
                # Do not unpin a previous overlay in place. A fresh inventory
                # is needed to recover the actual active pointer.
                row = None
        if not row or row.build is None or row.overhead_bytes is None:
            backends.discard(tag)
            on_demand.discard(tag)
            offers.pop(tag, None)
            builds.pop(tag, None)
            settings.pop(tag, None)
            continue
        packages[matching[0]] = row.model_copy(
            update={
                "pinned_build": pin.pinned_build,
                "pin_revision": pin.revision,
            }
        )
        if pin.pinned_build is None:
            continue
        backends.add(tag)
        if row.status == "active":
            builds[tag] = row.build
            offers.pop(tag, None)
            on_demand.discard(tag)
        else:
            builds.pop(tag, None)
            offers[tag] = row.build
            on_demand.add(tag)
        settings[tag] = engine_package_memory_settings(row.overhead_bytes)
    return resources.model_copy(
        update={
            "backends": frozenset(backends),
            "on_demand_backends": frozenset(on_demand),
            "engine_builds": builds,
            "installable_engine_builds": offers,
            "engine_memory_settings": settings,
            "engine_packages": tuple(packages),
        }
    )


def installable_engine_package_builds(facts: NodeFacts) -> dict[str, str]:
    """Backend tag to build identity for each package offered on demand."""
    return {
        tag: entry.manifest_digest
        for tag, entry in sorted(engine_package_offers(facts).items())
    }


def published_engine_package(
    manifest_digest: str,
    *,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    now: int | None = None,
) -> EngineIndexEntry | None:
    """Look up one published build in the kept package list, by identity.

    Used to quote a download size for a build another node will install. It
    reads this node's kept list, so an unknown build is ``None``, not an
    error.
    """
    current = now if now is not None else int(time.time())
    try:
        index = _kept_index(trust_client, index_client, current)
    except (OSError, ValueError):
        return None
    if index is None:
        return None
    return next(
        (
            entry
            for entry in index.claims.entries
            if entry.manifest_digest == manifest_digest
        ),
        None,
    )


def engine_package_overhead_bytes_for_build(
    backend_tag: str,
    build_digest: str | None,
    *,
    fallback_overheads: Mapping[str, int] | None = None,
    root: Path = ENGINE_PACKAGES_DIR,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    now: int | None = None,
) -> int | None:
    """Resolve ``conservative_overhead_bytes`` for ``(backend_tag, build_digest)``.

    Reads the installed generation's verified manifest on disk first (including
    side-by-side non-active or staged generations), then the kept verified index
    entry for ``build_digest``, and finally falls back to ``fallback_overheads``
    when ``build_digest`` is ``None`` or cannot be found on disk or in the kept
    index.
    """
    if package_engine_of(backend_tag) is None:
        return None
    if (
        build_digest is not None
        and len(build_digest) == 64
        and set(build_digest) <= set("0123456789abcdef")
    ):
        try:
            installed = installed_engine_for_backend(
                backend_tag, build_digest, root=root
            )
        except EnginePackageRefusedError:
            installed = None
        if installed is not None and installed.digest == build_digest:
            return installed.claims.conservative_overhead_bytes
        if not engine_packages_disabled() and root.is_dir() and not root.is_symlink():
            try:
                engine_dirs = sorted(root.iterdir())
            except OSError:
                engine_dirs = []
            for engine_dir in engine_dirs:
                if (
                    not engine_dir.is_dir()
                    or engine_dir.is_symlink()
                    or "." not in engine_dir.name
                ):
                    continue
                try:
                    lane_dirs = sorted(engine_dir.iterdir())
                except OSError:
                    continue
                for lane_dir in lane_dirs:
                    candidate = lane_dir / build_digest
                    if (
                        lane_dir.name not in ("metal", "cuda", "rocm", "vulkan", "cpu")
                        or f"{engine_dir.name.split('.', 1)[1]}-{lane_dir.name}"
                        != backend_tag
                        or not candidate.is_dir()
                        or candidate.is_symlink()
                    ):
                        continue
                    try:
                        staged = verify_installed_engine(candidate, deep=False)
                    except EnginePackageRefusedError:
                        continue
                    if (
                        staged.digest == build_digest
                        and staged.claims.backend_tag == backend_tag
                    ):
                        return staged.claims.conservative_overhead_bytes
        published = published_engine_package(
            build_digest,
            trust_client=trust_client,
            index_client=index_client,
            now=now,
        )
        if published is not None and published.backend_tag == backend_tag:
            return published.conservative_overhead_bytes
    if fallback_overheads is not None:
        return fallback_overheads.get(backend_tag)
    return None


_KNOWN_DOWNLOAD_BYTES: Final[dict[str, int]] = {}
_MAX_KNOWN_DOWNLOADS: Final = 256


def engine_package_download_bytes(manifest_digest: str | None) -> int:
    """Bytes an install of one published build fetches, or zero when unknown.

    A build's size never changes, so a size found once is remembered for the
    life of the process and the kept list is not read again for it.
    """
    if manifest_digest is None:
        return 0
    known = _KNOWN_DOWNLOAD_BYTES.get(manifest_digest)
    if known is not None:
        return known
    entry = published_engine_package(manifest_digest)
    if entry is None:
        return 0
    if len(_KNOWN_DOWNLOAD_BYTES) < _MAX_KNOWN_DOWNLOADS:
        _KNOWN_DOWNLOAD_BYTES[manifest_digest] = entry.download_bytes
    return entry.download_bytes


def refresh_engine_package_list(
    *,
    environ: Mapping[str, str] | None = None,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    now: int | None = None,
) -> bool:
    """Ask for a newer engine trust and package list, and keep them.

    The trust comes from the capability store and the list from the engine
    store; they are different addresses.

    Does nothing on a node that may not install packages. Every failure is
    quiet: the kept copies stay in force and the node offers what it offered
    before.

    Returns:
        True when a verified package list is in force afterwards.

    Side effects:
        Network access to both stores; writes the kept trust and package list.
    """
    if not on_demand_gates_pass(environ):
        return False
    try:
        trust = load_engine_trust(offline=False, now=now, client=trust_client)
        reader = index_client if index_client is not None else EngineIndexClient()
        index = reader.load(trust, offline=False, now=now)
        from skulk.engines.offer_store import refresh_offer_documents

        refresh_offer_documents(reader, index, trust, now=now)
    except (EnginePackageRefusedError, EngineIndexRefusedError, OSError, ValueError):
        return False
    return True


def _fetch_manifest(address: str, transport: httpx.BaseTransport | None) -> bytes:
    """Read one signed manifest, stopping at the manifest size bound."""
    received = bytearray()
    with (
        httpx.Client(
            transport=transport, timeout=_FETCH_SECONDS, follow_redirects=False
        ) as client,
        client.stream("GET", address) as response,
    ):
        if response.status_code != 200:
            raise ValueError(f"the store answered HTTP {response.status_code}")
        for block in response.iter_bytes(65536):
            received.extend(block)
            if len(received) > MAX_ENGINE_MANIFEST_BYTES:
                raise ValueError("the manifest document is too large")
    return bytes(received)


def install_engine_package_on_demand(
    backend_tag: str,
    expected_build: str,
    facts: NodeFacts,
    *,
    stop: threading.Event,
    before_activation: Callable[[InstalledEngine, str | None], None] | None = None,
    environ: Mapping[str, str] | None = None,
    trust_client: StoreTrustClient | None = None,
    index_client: EngineIndexClient | None = None,
    transport: httpx.BaseTransport | None = None,
    store_url: str = ENGINE_STORE_URL,
    root: Path = ENGINE_PACKAGES_DIR,
    platform_name: str | None = None,
    now: int | None = None,
) -> InstalledEngine:
    """Install and activate the exact package build a placement was stamped with.

    The build is found in the package list by its identity, its signed
    manifest is fetched and verified under the engine trust, and the manifest
    must have exactly that identity. Only then are its files fetched, each
    checked against the signed size and digest. The finished generation is
    made the active one, so the node offers the engine from disk afterwards.

    Args:
        backend_tag: The backend the placement resolved to.
        expected_build: The build identity the placement was stamped with.
        facts: The node's observed facts.
        stop: Set to cancel; a partial installation is removed.
        environ: Environment to read switches from; the process's by default.
        trust_client: Engine trust reader, for tests.
        index_client: Package list reader, for tests.
        transport: Network transport, for tests.
        store_url: The engine store directory.
        root: Root of installed engine packages.
        platform_name: Artifact family, for tests.
        now: Unix time for expiry checks; the current time by default.

    Returns:
        The installed, active generation.

    Raises:
        EnginePackageInstallError: Naming the step that failed. Nothing is
            activated in that case, and an engine that was active stays so.

    Side effects:
        Network access to the store; writes under ``root`` and the kept
        trust and package list.
    """
    if not on_demand_gates_pass(environ):
        raise EnginePackageInstallError(
            "the install check", "engine package installs are turned off on this node"
        )
    host = engine_host_of(facts, platform_name=platform_name)
    if host is None:
        raise EnginePackageInstallError(
            "the host check", "no engine package is built for this operating system"
        )
    current = now if now is not None else int(time.time())
    retained_trust = retained_engine_trust_or_none(trust_client)

    def activate(
        build: InstalledEngine, recheck: Callable[[], None] | None = None
    ) -> InstalledEngine:
        from skulk.engines.compatibility_profiles import (
            has_profile_requirement,
            profile_runtime_ready,
        )

        if not profile_runtime_ready(build.descriptor, build.claims.lane, facts):
            raise EnginePackageInstallError(
                "activation", "runtime requirements unproven"
            )

        def guard(active: str | None, digest: str) -> None:
            if stop.is_set() or digest != build.digest:
                raise EnginePackageInstallError(
                    "activation", "installation cancelled or changed"
                )
            check_installed_build_not_revoked(
                build, retained_engine_trust_or_none(trust_client)
            )
            if before_activation is not None:
                before_activation(build, active)
            elif build.descriptor is not None and has_profile_requirement(
                build.descriptor, "chat"
            ):
                raise EnginePackageInstallError(
                    "activation", "profile authorization missing"
                )
            if stop.is_set() or not on_demand_gates_pass(environ):
                raise EnginePackageInstallError(
                    "activation", "installation no longer permitted"
                )
            check_installed_build_not_revoked(
                build, retained_engine_trust_or_none(trust_client)
            )
            if recheck is not None:
                recheck()

        return activate_engine_generation(
            build.claims.engine_id,
            build.claims.lane,
            build.digest,
            root=root,
            before_commit=guard,
        )

    if root.is_dir() and not root.is_symlink():
        for engine_dir in sorted(root.iterdir()):
            if not engine_dir.is_dir() or engine_dir.is_symlink() or "." not in engine_dir.name:
                continue
            for lane_dir in sorted(engine_dir.iterdir()):
                if (
                    lane_dir.name not in ("metal", "cuda", "rocm", "vulkan", "cpu")
                    or f"{engine_dir.name.split('.', 1)[1]}-{lane_dir.name}" != backend_tag
                    or not (lane_dir / expected_build).is_dir()
                ):
                    continue
                try:
                    staged = verify_installed_engine(
                        lane_dir / expected_build, deep=True
                    )
                except EnginePackageRefusedError:
                    continue
                try:
                    check_installed_build_not_revoked(staged, retained_trust)
                    refusal = engine_host_refusal(
                        EngineHostRequirements(
                            platform=staged.claims.platform,
                            lane=staged.claims.lane,
                            compute_targets=staged.claims.compute_targets,
                            skulk_versions=staged.claims.skulk_versions,
                            control_protocol=staged.claims.control_protocol,
                            python_requires=staged.claims.adapter.python_requires,
                        ),
                        host,
                    )
                    if refusal is not None:
                        raise refusal
                except EnginePackageRefusedError as refused:
                    raise EnginePackageInstallError(
                        "the manifest check", f"{refused.code}: {refused}"
                    ) from None
                try:
                    return activate(staged)
                except EnginePackageRefusedError as refused:
                    raise EnginePackageInstallError(
                        "the package download", f"{refused.code}: {refused}"
                    ) from None
    try:
        trust: RuntimeTrust = load_engine_trust(
            offline=False, now=current, client=trust_client
        )
    except EnginePackageRefusedError as refused:
        raise EnginePackageInstallError(
            "the engine trust check", str(refused)
        ) from None
    reader = index_client if index_client is not None else EngineIndexClient()
    try:
        index = reader.load(trust, offline=False, now=current)
    except EngineIndexRefusedError as refused:
        raise EnginePackageInstallError(
            "the package list check", str(refused)
        ) from None
    entry = next(
        (
            candidate
            for candidate in index.claims.entries
            if candidate.manifest_digest == expected_build
            and candidate.backend_tag == backend_tag
        ),
        None,
    )
    if entry is None:
        raise EnginePackageInstallError(
            "the package list check",
            f"the build this placement names for {backend_tag} is no longer published",
        )
    directory = store_url.rstrip("/") + "/" + entry.directory + "/"
    try:
        document = _fetch_manifest(directory + _MANIFEST_NAME, transport)
    except (httpx.HTTPError, OSError, ValueError) as error:
        raise EnginePackageInstallError(
            "the manifest download", f"{type(error).__name__}: {error}"
        ) from None
    try:
        package = verify_engine_manifest(document, trust, now=current)
        if (
            package.digest != expected_build
            or package.claims.backend_tag != backend_tag
            or package.claims.engine_id != entry.engine_id
        ):
            raise EnginePackageInstallError(
                "the manifest check",
                "the store served a manifest that is not the build the placement names",
            )
        if (
            package.claims.conservative_overhead_bytes
            != entry.conservative_overhead_bytes
        ):
            # The launch was admitted on the list's figure.
            raise EnginePackageInstallError(
                "the manifest check",
                "the package list and the manifest state different memory needs "
                "for this build",
            )
        check_engine_host(package, host)
    except EnginePackageRefusedError as refused:
        raise EnginePackageInstallError(
            "the manifest check", f"{refused.code}: {refused}"
        ) from None
    try:
        installed = install_engine_package(
            package,
            HttpPackageSource(directory, transport=transport),
            root=root,
            stop=stop,
        )

        def recheck_offer() -> None:
            # Download and model verification can outlive the original proof.
            # Re-read locally under the pointer lock, never refresh over the network.
            checked_at = now if now is not None else int(time.time())
            try:
                current_trust = (trust_client or engine_trust_client()).last_known_good(
                    now=checked_at
                )
                current_index = reader.kept(current_trust, now=checked_at)
                verified = verify_engine_manifest(
                    document, current_trust, now=checked_at
                )
            except (
                StoreTrustUnavailableError,
                EngineIndexRefusedError,
                EnginePackageRefusedError,
                OSError,
                ValueError,
            ) as error:
                raise EnginePackageInstallError(
                    "activation", "offer proof unavailable"
                ) from error
            if (
                entry not in current_index.claims.entries
                or verified.digest != expected_build
            ):
                raise EnginePackageInstallError("activation", "offer changed")

        return activate(installed, recheck_offer)
    except EnginePackageRefusedError as refused:
        step = (
            "the descriptor check"
            if refused.code == "descriptor_invalid"
            else "the package download"
        )
        raise EnginePackageInstallError(step, f"{refused.code}: {refused}") from None
