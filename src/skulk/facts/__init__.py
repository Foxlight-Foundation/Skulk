"""Node Facts: single probe subsystem every capability consumer reads (#614).

``probe`` gathers one typed :class:`~skulk.shared.types.node_facts.NodeFacts`
record (hardware observed, software observed, configuration declared);
``derive`` turns it into advertised backend tags plus loud
:class:`~skulk.shared.types.node_facts.CapabilityConflict` entries. The
process-wide cached snapshot lives here: facts are gathered once per process
(the same contract as any import-time capability -- installing a dependency or
changing an env var requires a restart to notice), and every consumer
(backend advertisement, ``NodeResources`` telemetry, node health, doctor)
reads the same snapshot so they can never disagree.
"""

from __future__ import annotations

import threading

from loguru import logger

from skulk.facts.derive import BackendDerivation, derive_node_backends
from skulk.facts.inventory import engine_build_inventory, hardware_class_inventory
from skulk.facts.probe import gather_node_facts
from skulk.shared.types.node_facts import CONFLICT_ERROR_CODES, NodeFacts

__all__ = [
    "BackendDerivation",
    "current_backend_derivation",
    "current_node_facts",
    "derive_node_backends",
    "engine_build_inventory",
    "gather_node_facts",
    "hardware_class_inventory",
    "known_node_facts",
    "refresh_node_facts",
]

_lock = threading.Lock()
_refresh_lock = threading.Lock()
"""Serializes refreshes; never held by readers (see refresh_node_facts)."""
_facts: NodeFacts | None = None
_derivation: BackendDerivation | None = None


def _log_derivation(facts: NodeFacts, derivation: BackendDerivation) -> None:
    """Log the node capability summary and every conflict, once per snapshot.

    This is the guaranteed operator-visible surface: it fires on every process
    entry path (worker startup, runner bootstrap fallback, telemetry gather)
    before any serving decision uses the derived tags, so a degraded or
    conflicted node is loud in the log even on a headless node with no
    dashboard.
    """
    gpu_summary = (
        ", ".join(
            f"{gpu.vendor}:{gpu.name}"
            + (
                f" ({gpu.vram_total_bytes / 2**30:.0f} GiB VRAM)"
                if gpu.vram_total_bytes
                else ""
            )
            for gpu in facts.gpus
        )
        or "none"
    )
    # An engine that installs on demand is a normal state, not a warning: it
    # rides the summary line rather than a derivation note.
    on_demand = (
        f" installs on first use={sorted(derivation.on_demand_backends)}"
        if derivation.on_demand_backends
        else ""
    )
    logger.info(
        f"node facts: platform={facts.platform} gpus=[{gpu_summary}] "
        f"backends={sorted(derivation.installed_backends)}{on_demand}"
    )
    for note in derivation.notes:
        logger.warning(f"backend derivation: {note}")
    for conflict in derivation.conflicts:
        log = logger.error if conflict.code in CONFLICT_ERROR_CODES else logger.warning
        log(
            f"capability conflict [{conflict.code}]: {conflict.message} "
            f"Remediation: {conflict.remediation}"
        )


def _with_install_eligibility(facts: NodeFacts) -> NodeFacts:
    """Record which engines this host may install when a model needs them.

    Eligibility reads the host itself (git and uv present, the video
    switch), so it joins the process snapshot here rather than in the
    probe, which tests drive with an injected environment.
    """
    from skulk.engines.inventory import node_engine_package_report
    from skulk.engines.on_demand import (
        engine_package_offers,
        recommended_engine_packages,
        with_available_engine_updates,
    )
    from skulk.provisioning.audio_cpp_speech import (
        installable_audio_cpp_speech_builds,
    )
    from skulk.provisioning.comfy import comfy_on_demand_variants
    from skulk.provisioning.comfy_extension import comfy_extension_inventory
    from skulk.provisioning.mlx_video import installable_video_builds
    from skulk.provisioning.stable_diffusion_cpp import (
        installable_image_builds,
        rehydrate_native_image,
    )
    from skulk.provisioning.vllm_runtime import (
        installable_vllm_builds,
        managed_vllm_variant,
        rehydrate_vllm,
    )

    if rehydrate_vllm(facts) is not None:
        facts = gather_node_facts()
    vllm_builds = installable_vllm_builds(facts)
    variants = tuple(
        variant
        for variant in comfy_on_demand_variants(facts)
        if variant == "cuda" or variant == "rocm"
    )
    classes = hardware_class_inventory(facts)
    if rehydrate_native_image(classes) is not None:
        facts = gather_node_facts()
    image_builds = installable_image_builds(facts, classes)
    extension_offers, extension_installed = comfy_extension_inventory(facts)
    packages = node_engine_package_report()
    facts_with_builds = facts.model_copy(
        update={"engine_package_builds": packages.builds}
    )
    # Read from the package list this node last verified and kept; no network.
    package_offers = engine_package_offers(facts_with_builds)
    package_recommendations = recommended_engine_packages(facts_with_builds)
    return facts.model_copy(update={
        "engine_package_builds": packages.builds,
        "engine_package_installable_builds": {
            tag: entry.manifest_digest for tag, entry in sorted(package_offers.items())
        },
        # A tag is either held or offered, never both, so the two cannot clash.
        "engine_package_overhead_bytes": {
            **{
                tag: entry.conservative_overhead_bytes
                for tag, entry in sorted(package_offers.items())
            },
            **packages.overhead_bytes,
        },
        "engine_package_problems": packages.problems,
        "engine_packages": with_available_engine_updates(
            packages.packages,
            package_offers,
            package_recommendations,
        ),
        "comfy_on_demand_variants": variants,
        "comfy_extension_installable_builds": extension_offers,
        "comfy_extension_installed_builds": extension_installed,
        "vllm_installable_builds": vllm_builds,
        "vllm_managed_variant": managed_vllm_variant(
            facts.vllm_binary.configured_path or ""
        ),
        "stable_diffusion_cpp_installable_builds": image_builds,
        "mlx_video_installable_builds": installable_video_builds(facts),
        "audio_cpp_speech_installable_builds": installable_audio_cpp_speech_builds(
            facts, classes
        ),
    })


def current_node_facts() -> NodeFacts:
    """Return the process-wide facts snapshot, gathering it on first use."""
    global _facts, _derivation
    with _lock:
        if _facts is None:
            _facts = _with_install_eligibility(gather_node_facts())
            _derivation = derive_node_backends(_facts)
            _log_derivation(_facts, _derivation)
        return _facts


def known_node_facts() -> NodeFacts | None:
    """The facts snapshot already gathered, or ``None``; never probes or waits.

    For readers on the event loop. ``current_node_facts`` holds the snapshot
    lock while a refresh probes the host, which can take seconds.
    """
    return _facts


def current_backend_derivation() -> BackendDerivation:
    """Return the derivation (backends + conflicts) for the current snapshot."""
    global _derivation
    current_node_facts()
    assert _derivation is not None  # set together with _facts under the lock
    return _derivation


def refresh_node_facts() -> NodeFacts:
    """Re-gather facts, replacing the process-wide snapshot.

    For ``skulk doctor`` (which wants a fresh audit), a node that installed an
    engine after startup, and tests. Ordinary runtime code should read the
    cached snapshot so all consumers agree.

    The host is probed outside the snapshot lock, and the new snapshot and its
    derivation replace the old ones together under it. A refresh can take
    seconds, and readers on the event loop (resource telemetry) must keep
    getting the previous snapshot meanwhile instead of blocking on the lock.
    """
    global _facts, _derivation
    # Refreshes queue behind each other, gathering through publication, so an
    # older probe (one that had not yet seen a freshly installed engine) can
    # never publish after a newer one. Readers use only ``_lock``.
    with _refresh_lock:
        gathered = _with_install_eligibility(gather_node_facts())
        derivation = derive_node_backends(gathered)
        with _lock:
            _facts = gathered
            _derivation = derivation
    _log_derivation(gathered, derivation)
    return gathered
