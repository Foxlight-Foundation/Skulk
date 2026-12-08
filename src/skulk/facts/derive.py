"""Derivation side of Node Facts: observed facts -> advertised backends.

This is the principle inversion (#614): detection creates capability,
configuration overrides it, and disagreement between the two is always loud.
:func:`derive_node_backends` is a pure function over one
:class:`~skulk.shared.types.node_facts.NodeFacts` record, returning the backend
tags this node should advertise plus a :class:`CapabilityConflict` for every
place where observation and declaration disagree or where the derived result
leaves visible hardware unused. Purity is the point: the entire capability
pipeline is exercised in tests with synthetic facts, no hardware required.

Precedence per engine, most to least authoritative:

1. **Operator declaration** (``SKULK_*_BACKENDS``): honored even when it
   claims hardware the node cannot see (the conflict is loud, the override
   wins), with one exception -- a declared GPU backend for the in-process
   ``llama_cpp`` binding whose build positively reports no GPU offload is
   dropped, because honoring it would silently run GPU-placed work on CPU.
2. **The engine's own report** (``llama-server --list-devices``): ground truth
   for what the build can drive on this machine.
3. **Hardware vendor inference**: an observed NVIDIA device implies ``cuda``,
   an observed AMD device implies ``vulkan`` (llama.cpp's fleet-proven RADV
   path) for the served engine and ``rocm`` for vLLM.
4. **CPU floor**: only when nothing above yields a GPU backend -- and if a
   serving-capable GPU is visible at that point, the CPU floor is a loud
   ``gpu_serving_disabled`` conflict, never a silent default (#609).
"""

from __future__ import annotations

from typing import Final, final

from pydantic import ConfigDict

from skulk.shared.backends import package_engine_of
from skulk.shared.types.node_facts import (
    CapabilityConflict,
    LlamaServerDeviceProbe,
    NodeFacts,
)
from skulk.utils.pydantic_ext import CamelCaseModel

# The compute vocabulary is owned by skulk.shared.backends; the names are
# duplicated here as plain strings to keep the module graph acyclic
# (backends.probe_node_backends delegates into this package). The vocabulary
# test suite pins the two in agreement.
_GPU_COMPUTES = ("vulkan", "rocm", "cuda")
_SERVED_COMPUTES = ("vulkan", "rocm", "cuda", "cpu")
_VLLM_COMPUTES = ("cuda", "rocm")
_COMFY_COMPUTES = ("cuda", "rocm")

_INSTALL_DOCS_HINT = (
    "see website/docs (GPU node setup) or run `skulk doctor` for a full audit"
)


@final
class BackendDerivation(CamelCaseModel):
    """The advertised backends derived from one facts snapshot, plus fallout."""

    model_config = ConfigDict(frozen=True)

    backends: frozenset[str]
    """Backend tags this node should advertise in ``NodeResources.backends``."""

    conflicts: tuple[CapabilityConflict, ...] = ()
    """Loud observation-vs-declaration disagreements (ride node telemetry into
    ``nodeHealth``)."""

    notes: tuple[str, ...] = ()
    """Informational derivation notes worth one warning-level log line each
    (e.g. an unverifiable declaration that was trusted)."""

    on_demand_backends: frozenset[str] = frozenset()
    """The subset of ``backends`` whose engine is not installed yet and is
    installed the first time a model needs it (the video engine)."""

    @property
    def installed_backends(self) -> frozenset[str]:
        """Advertised backends whose engine is installed now."""
        return self.backends - self.on_demand_backends


def _declared_tokens(raw: str | None) -> set[str]:
    """Split a comma-separated backends declaration into its raw tokens."""
    if raw is None:
        return set()
    return {token for piece in raw.split(",") if (token := piece.strip())}


def _hardware_supports(compute: str, facts: NodeFacts) -> bool:
    """Whether observed hardware can plausibly drive one GPU compute backend.

    ``cuda`` needs an NVIDIA device, ``rocm`` an AMD device, and ``vulkan``
    either (llama.cpp's Vulkan backend drives both vendors). Used only to
    detect declaration conflicts; the declaration is honored regardless.
    """
    nvidia = bool(facts.gpus_of("nvidia"))
    amd = bool(facts.gpus_of("amd"))
    if compute == "cuda":
        return nvidia
    if compute == "rocm":
        return amd
    if compute == "vulkan":
        return nvidia or amd or any(gpu.vendor == "intel" for gpu in facts.gpus)
    return True


def _override_conflicts(
    computes: list[str], facts: NodeFacts, *, env_var: str, engine: str
) -> list[CapabilityConflict]:
    """Conflicts for declared GPU computes that no observed hardware supports."""
    unsupported = [
        compute
        for compute in computes
        if compute in _GPU_COMPUTES and not _hardware_supports(compute, facts)
    ]
    if not unsupported:
        return []
    return [
        CapabilityConflict(
            code="backend_override_conflict",
            message=(
                f"{env_var} declares {sorted(unsupported)} for {engine}, but this "
                "node observes no GPU that backend can drive. The declaration is "
                "honored, but serving will fail at engine startup if the "
                "hardware is truly absent."
            ),
            remediation=(
                f"Fix or remove {env_var} so it matches the node's hardware, "
                f"then restart skulk; {_INSTALL_DOCS_HINT}."
            ),
        )
    ]


def _derive_llama_cpp(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Derive in-process ``llama_cpp`` tags from binding + declaration facts."""
    if not facts.llama_cpp_importable:
        return set(), [], []

    conflicts: list[CapabilityConflict] = []
    notes: list[str] = []
    declared = _declared_tokens(facts.declared_llama_cpp_backends)
    # ``metal`` is deliberately absent from _SERVED_COMPUTES: it is MLX-only,
    # never a valid llama.cpp compute backend, even if an operator declares it.
    computes = [cb for cb in _SERVED_COMPUTES if cb in declared]

    if computes:
        gpu_computes = [cb for cb in computes if cb != "cpu"]
        if gpu_computes:
            conflicts.extend(
                _override_conflicts(
                    computes,
                    facts,
                    env_var="SKULK_LLAMA_CPP_BACKENDS",
                    engine="llama_cpp",
                )
            )
            if facts.llama_cpp_gpu_offload is False:
                conflicts.append(
                    CapabilityConflict(
                        code="backend_override_conflict",
                        message=(
                            f"SKULK_LLAMA_CPP_BACKENDS declares GPU backend(s) "
                            f"{sorted(gpu_computes)} but the installed "
                            "llama-cpp-python has no GPU offload compiled in "
                            "(likely a CPU-only wheel that replaced a "
                            "source-built GPU wheel, e.g. after `uv sync`). "
                            "Advertising llama_cpp-cpu only so GPU GGUF work is "
                            "not routed here."
                        ),
                        remediation=(
                            "Rebuild the GPU llama-cpp-python wheel (see "
                            "deployment/rocm) and restart skulk."
                        ),
                    )
                )
                computes = ["cpu"]
            elif facts.llama_cpp_gpu_offload is None:
                notes.append(
                    "could not verify llama.cpp GPU offload support; trusting "
                    f"SKULK_LLAMA_CPP_BACKENDS={sorted(gpu_computes)}"
                )
    elif (
        facts.llama_cpp_gpu_offload is True
        and facts.platform != "darwin"
        and facts.has_serving_gpu
    ):
        # No declaration, but the build positively reports GPU offload and a
        # GPU is visible: derive. The binding runs whatever backend it was
        # compiled with regardless of the tag we advertise, so tag choice only
        # steers placement preference matching -- an NVIDIA device implies a
        # CUDA build; an AMD device could be a Vulkan or ROCm build, so
        # advertise both and let card preferences pick.
        computes = list[str]()
        if facts.gpus_of("nvidia"):
            computes.append("cuda")
        if facts.gpus_of("amd"):
            computes.extend(("vulkan", "rocm"))
        notes.append(
            "llama_cpp binding reports GPU offload with no "
            f"SKULK_LLAMA_CPP_BACKENDS declared; derived {sorted(computes)} "
            "from observed hardware"
        )
    else:
        # No declaration and no positive GPU evidence: the CPU floor, which
        # any llama.cpp build can serve.
        computes = ["cpu"]

    tags = {"llama_cpp"} | {f"llama_cpp-{compute}" for compute in computes}
    return tags, conflicts, notes


def _derive_llama_server(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Derive served ``llama_server`` tags: declaration > binary probe > vendor."""
    binary = facts.llama_server_binary
    if binary.state == "not_configured":
        return set(), [], []
    if binary.state in ("missing", "not_executable"):
        return (
            set(),
            [
                CapabilityConflict(
                    code="invalid_engine_binary",
                    message=(
                        f"{binary.env_var} is set to {binary.configured_path!r} "
                        f"but that path is {binary.state.replace('_', ' ')}; the "
                        "llama_server engine is disabled on this node."
                    ),
                    remediation=(
                        f"Point {binary.env_var} at an executable llama-server "
                        "binary (or unset it) and restart skulk."
                    ),
                )
            ],
            [],
        )

    if facts.platform == "darwin":
        return _derive_macos_llama_server(facts)

    conflicts: list[CapabilityConflict] = []
    notes: list[str] = []
    # Precedence: the SERVER-specific declaration wins; then the binary's own
    # device list (ground truth for THIS binary, so it outranks the llama.cpp
    # declaration, which describes a different build); then the llama.cpp
    # declaration as legacy fallback; then hardware vendor inference. A
    # ``devices`` probe with an empty list is a CPU-only build's truth and
    # deliberately does NOT fall through to weaker evidence.
    declared_server = _declared_tokens(facts.declared_llama_server_backends)
    computes = [cb for cb in _SERVED_COMPUTES if cb in declared_server]

    if computes:
        conflicts.extend(
            _override_conflicts(
                computes,
                facts,
                env_var="SKULK_LLAMA_SERVER_BACKENDS",
                engine="llama_server",
            )
        )
    else:
        probe = facts.llama_server_device_probe
        if probe.outcome == "failed":
            # The binary could not even answer --list-devices (crash, missing
            # shared library, timeout): advertising GPU tags would hand
            # placement a dead engine that only fails at runner startup.
            # Disable the engine loudly; unsupported (an old build without
            # the flag) is the only legitimate fall-through.
            conflicts.append(_failed_device_probe_conflict(probe))
            return set(), conflicts, notes
        if probe.outcome == "devices":
            computes = [cb for cb in _GPU_COMPUTES if cb in probe.computes]
            if computes:
                notes.append(
                    f"llama-server --list-devices reported {sorted(computes)}; "
                    "derived served backends from the binary's own device list"
                )
        else:
            declared_cpp = _declared_tokens(facts.declared_llama_cpp_backends)
            computes = [cb for cb in _SERVED_COMPUTES if cb in declared_cpp]
            if computes:
                conflicts.extend(
                    _override_conflicts(
                        computes,
                        facts,
                        env_var="SKULK_LLAMA_CPP_BACKENDS",
                        engine="llama_server",
                    )
                )
            else:
                if facts.gpus_of("nvidia"):
                    computes.append("cuda")
                if facts.gpus_of("amd"):
                    computes.append("vulkan")
                if computes:
                    notes.append(
                        "derived served backend(s) "
                        f"{sorted(computes)} from observed GPU hardware "
                        f"(--list-devices probe: {probe.outcome})"
                    )

    if not computes:
        computes = ["cpu"]
    if facts.has_serving_gpu and all(compute == "cpu" for compute in computes):
        # The #609 class, made loud: a GPU is visible but the served engine
        # would launch with -ngl 0 and crawl at CPU speed.
        probe = facts.llama_server_device_probe
        cause = (
            "the configured llama-server binary reports no GPU devices "
            "(a CPU-only build)"
            if probe.outcome == "devices" and not probe.computes
            else "the resolved served backend is cpu"
        )
        conflicts.append(
            CapabilityConflict(
                code="gpu_serving_disabled",
                message=(
                    f"A GPU is visible on this node but {cause}; llama_server "
                    "would serve on CPU at a fraction of hardware speed."
                ),
                remediation=(
                    "Use a GPU-enabled llama-server build: on NVIDIA, run "
                    "`skulk doctor --fix` to install the CUDA engine; otherwise set "
                    "SKULK_LLAMA_SERVER_BIN to a GPU build (or "
                    "SKULK_LLAMA_SERVER_BACKENDS to the build's backend) and "
                    f"restart skulk; {_INSTALL_DOCS_HINT}."
                ),
            )
        )

    tags = {"llama_server"} | {f"llama_server-{compute}" for compute in computes}
    return tags, conflicts, notes


def _failed_device_probe_conflict(probe: LlamaServerDeviceProbe) -> CapabilityConflict:
    """The node-health conflict for a llama-server that failed ``--list-devices``."""
    return CapabilityConflict(
        code="invalid_engine_binary",
        message=(
            "The configured llama-server binary failed its device "
            f"probe ({probe.detail or 'no detail'}); the "
            "llama_server engine is disabled on this node."
        ),
        remediation=(
            "Run the binary with --list-devices to reproduce, fix "
            "or replace it (or unset SKULK_LLAMA_SERVER_BIN to "
            "use a managed build), then restart skulk."
        ),
    )


def _derive_macos_llama_server(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Advertise exactly the Metal lane of a macOS llama-server, or nothing.

    MLX owns chat on the Apple GPU; the Metal llama-server serves the embedding
    lane, which placement gates to embedding cards. Neither the bare engine tag
    nor a CPU floor is advertised: a bare-engine or registry-expanded card
    requirement would match either one and land a GGUF chat model on the Mac's
    CPU.
    """
    probe = facts.llama_server_device_probe
    if probe.outcome == "devices" and "metal" in probe.computes:
        return (
            {"llama_server-metal"},
            [],
            ["llama-server --list-devices reported metal; advertising the Metal embedding lane"],
        )
    if probe.outcome == "failed":
        # Same loud disable as Linux: a binary that cannot answer the probe
        # must surface in node health, not just drop the lane.
        return set(), [_failed_device_probe_conflict(probe)], []
    return (
        set(),
        [],
        [
            "llama-server on macOS serves only its Metal embedding lane, and the "
            f"binary's device probe reported no Metal device ({probe.outcome})"
        ],
    )


def _derive_vllm(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Derive ``vllm`` tags: declaration chain > vendor inference; GPU-only."""
    binary = facts.vllm_binary
    if binary.state == "not_configured":
        return set(), [], []
    if binary.state in ("missing", "not_executable"):
        return (
            set(),
            [
                CapabilityConflict(
                    code="invalid_engine_binary",
                    message=(
                        f"{binary.env_var} is set to {binary.configured_path!r} "
                        f"but that path is {binary.state.replace('_', ' ')}; the "
                        "vllm engine is disabled on this node."
                    ),
                    remediation=(
                        f"Point {binary.env_var} at an executable vllm CLI (or "
                        "unset it) and restart skulk."
                    ),
                )
            ],
            [],
        )

    conflicts: list[CapabilityConflict] = []
    notes: list[str] = []
    declared = (
        _declared_tokens(facts.declared_vllm_backends)
        or _declared_tokens(facts.declared_llama_server_backends)
        or _declared_tokens(facts.declared_llama_cpp_backends)
    )
    computes = [cb for cb in _VLLM_COMPUTES if cb in declared]

    if computes:
        conflicts.extend(
            _override_conflicts(
                computes, facts, env_var="SKULK_VLLM_BACKENDS", engine="vllm"
            )
        )
    elif not declared:
        # No declaration anywhere in the chain: derive from hardware. vLLM is
        # GPU-only, so an NVIDIA device implies cuda and an AMD device rocm.
        if facts.gpus_of("nvidia"):
            computes.append("cuda")
        if facts.gpus_of("amd"):
            computes.append("rocm")
        if computes:
            notes.append(
                f"derived vllm backend(s) {sorted(computes)} from observed "
                "GPU hardware (no backends declared)"
            )

    if managed := facts.vllm_managed_variant:
        # A verified managed recipe is stronger evidence than GPU visibility:
        # CUDA and ROCm packages cannot drive each other's visible devices.
        if declared and any(compute != managed for compute in computes):
            conflicts.append(
                CapabilityConflict(
                    code="backend_override_conflict",
                    message=f"The managed vLLM runtime supports {managed}, but its backend declaration requests another compute variant.",
                    remediation="Select a matching managed runtime or configure a separate operator runtime and restart Skulk.",
                )
            )
        computes = [managed] if not declared or managed in computes else []

    if not computes:
        conflicts.append(
            CapabilityConflict(
                code="backend_override_conflict",
                message=(
                    f"{binary.env_var} configures the GPU-only vllm engine but "
                    "no usable GPU backend was declared or observed; vllm is "
                    "disabled on this node."
                ),
                remediation=(
                    "Set SKULK_VLLM_BACKENDS to cuda or rocm on a GPU node, or "
                    f"unset {binary.env_var}, then restart skulk."
                ),
            )
        )
        return set(), conflicts, notes

    tags = {"vllm"} | {f"vllm-{compute}" for compute in computes}
    return tags, conflicts, notes


def _derive_comfy(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Derive ``comfy`` tags: declaration chain > vendor inference; GPU-only.

    The engine is an interpreter plus a checkout, so both ``SKULK_COMFY_BIN``
    and ``SKULK_COMFY_ROOT`` must be valid before the engine advertises; a
    broken half is its own loud conflict rather than a silent absence.
    """
    binary = facts.comfy_binary
    if binary.state == "not_configured":
        if facts.comfy_root is not None:
            return (
                set(),
                [
                    CapabilityConflict(
                        code="invalid_engine_binary",
                        message=(
                            f"SKULK_COMFY_ROOT is set to {facts.comfy_root!r} but "
                            f"{binary.env_var} is not; the comfy video engine needs "
                            "both and is disabled on this node."
                        ),
                        remediation=(
                            f"Set {binary.env_var} to the ComfyUI environment's "
                            "python interpreter (or unset SKULK_COMFY_ROOT) and "
                            "restart skulk."
                        ),
                    )
                ],
                [],
            )
        return set(), [], []
    if binary.state in ("missing", "not_executable"):
        return (
            set(),
            [
                CapabilityConflict(
                    code="invalid_engine_binary",
                    message=(
                        f"{binary.env_var} is set to {binary.configured_path!r} "
                        f"but that path is {binary.state.replace('_', ' ')}; the "
                        "comfy video engine is disabled on this node."
                    ),
                    remediation=(
                        f"Point {binary.env_var} at the ComfyUI environment's "
                        "python interpreter (or unset it) and restart skulk."
                    ),
                )
            ],
            [],
        )
    if facts.comfy_root_state != "ok":
        return (
            set(),
            [
                CapabilityConflict(
                    code="invalid_engine_binary",
                    message=(
                        f"{binary.env_var} is set but SKULK_COMFY_ROOT "
                        f"({facts.comfy_root!r}) does not name a ComfyUI checkout "
                        "holding main.py; the comfy video engine is disabled on "
                        "this node."
                    ),
                    remediation=(
                        "Point SKULK_COMFY_ROOT at the ComfyUI checkout that goes "
                        f"with {binary.env_var} and restart skulk."
                    ),
                )
            ],
            [],
        )

    conflicts: list[CapabilityConflict] = []
    notes: list[str] = []
    declared = _declared_tokens(facts.declared_comfy_backends)
    if not declared:
        # An inherited declaration is only borrowed when it names a compute
        # this engine can use. The documented AMD launch path declares
        # ``SKULK_LLAMA_CPP_BACKENDS=vulkan``, which is meaningless to ComfyUI
        # and must not suppress the ROCm inference from the observed GPU.
        for inherited in (
            facts.declared_vllm_backends,
            facts.declared_llama_server_backends,
            facts.declared_llama_cpp_backends,
        ):
            tokens = _declared_tokens(inherited)
            if any(cb in tokens for cb in _COMFY_COMPUTES):
                declared = tokens
                break
    computes = [cb for cb in _COMFY_COMPUTES if cb in declared]
    if computes:
        conflicts.extend(
            _override_conflicts(
                computes, facts, env_var="SKULK_COMFY_BACKENDS", engine="comfy"
            )
        )
    elif not declared:
        if facts.gpus_of("nvidia"):
            computes.append("cuda")
        if facts.gpus_of("amd"):
            computes.append("rocm")
        if computes:
            notes.append(
                f"derived comfy backend(s) {sorted(computes)} from observed "
                "GPU hardware (no backends declared)"
            )
    if not computes:
        conflicts.append(
            CapabilityConflict(
                code="backend_override_conflict",
                message=(
                    f"{binary.env_var} configures the GPU-only comfy video engine "
                    "but no usable GPU backend was declared or observed; comfy "
                    "is disabled on this node."
                ),
                remediation=(
                    "Set SKULK_COMFY_BACKENDS to cuda or rocm on a GPU node, or "
                    f"unset {binary.env_var}, then restart skulk."
                ),
            )
        )
        return set(), conflicts, notes
    tags = {"comfy"} | {f"comfy-{compute}" for compute in computes}
    return tags, conflicts, notes


def _derive_test_video(facts: NodeFacts) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Advertise the test video engine when the operator asked for it."""

    if not facts.test_video_engine:
        return set(), [], []
    return (
        {"test_video", "test_video-cpu"},
        [],
        [
            "SKULK_TEST_VIDEO_ENGINE advertises the deterministic test video "
            "engine; it renders synthetic clips and serves only the bundled "
            "foxlight/test-video card"
        ],
    )


def _derive_audio_cpp(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Advertise only audio.cpp compute lanes verified by its own device probe."""

    verified: set[str] = set()
    conflicts: list[CapabilityConflict] = []
    for label, binary, probe, required_lane in (
        ("audio.cpp", facts.audio_cpp_binary, facts.audio_cpp_probe, None),
        (
            "audio.cpp Vulkan",
            facts.audio_cpp_vulkan_binary,
            facts.audio_cpp_vulkan_probe,
            "vulkan",
        ),
        (
            "audio.cpp CUDA",
            facts.audio_cpp_cuda_binary,
            facts.audio_cpp_cuda_probe,
            "cuda",
        ),
    ):
        if binary.state == "not_configured":
            continue
        if binary.state != "ok" or probe.outcome != "ready":
            detail = (
                binary.state.replace("_", " ")
                if binary.state != "ok"
                else probe.detail
            )
        elif required_lane is not None and required_lane not in probe.computes:
            detail = f"the pinned build has no usable {required_lane} device"
        else:
            verified.update(
                probe.computes if required_lane is None else (required_lane,)
            )
            continue
        conflicts.append(
            CapabilityConflict(
                code="invalid_engine_binary",
                message=f"{label} is unavailable: {detail}",
                remediation=(
                    "Use the pinned audio.cpp v0.8.2 engine package on this "
                    "architecture, verify its shared libraries and device "
                    "driver, then refresh node resources."
                ),
            )
        )
    declared = _declared_tokens(facts.declared_audio_cpp_backends)
    invalid = declared - verified
    if invalid:
        conflicts.append(
            CapabilityConflict(
                code="backend_override_conflict",
                message=(
                    "SKULK_AUDIO_CPP_BACKENDS names unavailable audio.cpp "
                    f"compute lanes: {sorted(invalid)}"
                ),
                remediation=(
                    "Remove unsupported lanes from SKULK_AUDIO_CPP_BACKENDS or "
                    "install a qualified build and driver that probes them."
                ),
            )
        )
    selected = verified & declared if declared else verified
    if not selected:
        return set(), conflicts, []
    return {"audio_cpp"} | {f"audio_cpp-{compute}" for compute in selected}, conflicts, []


_AUDIO_CPP_SPEECH_COMPUTES: Final = ("cpu", "vulkan", "cuda")


def _derive_audio_cpp_speech(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Advertise the audio.cpp speech lanes each configured server verified.

    The primary (``cpu`` variant) executable serves every lane its probe
    lists; a ``vulkan`` or ``cuda`` executable serves only its own. A node
    with no speech server configured advertises nothing and reports nothing.
    """
    verified: set[str] = set()
    conflicts: list[CapabilityConflict] = []
    for lane in facts.audio_cpp_speech_lanes:
        required = None if lane.variant == "cpu" else lane.variant
        label = "audio.cpp speech" + ("" if required is None else f" ({required})")
        if lane.binary.state != "ok" or lane.probe.outcome != "ready":
            detail = (
                lane.binary.state.replace("_", " ")
                if lane.binary.state != "ok"
                else lane.probe.detail
            )
        elif required is not None and required not in lane.probe.computes:
            detail = f"the build has no usable {required} device"
        else:
            verified.update(
                compute
                for compute in (
                    lane.probe.computes if required is None else (required,)
                )
                if compute in _AUDIO_CPP_SPEECH_COMPUTES
            )
            continue
        conflicts.append(
            CapabilityConflict(
                code="invalid_engine_binary",
                message=f"{label} is unavailable: {detail}",
                remediation=(
                    f"Point {lane.binary.env_var} at an audio.cpp server built "
                    "from the pinned speech revision, with its model specs, "
                    "shared libraries and device driver in place, or unset it "
                    "so the node installs the published package. Then refresh "
                    "node resources."
                ),
            )
        )
    if not verified:
        return set(), conflicts, []
    return (
        {"audio_cpp_speech"} | {f"audio_cpp_speech-{compute}" for compute in verified},
        conflicts,
        [],
    )


def _derive_engine_packages(
    facts: NodeFacts,
) -> tuple[set[str], list[CapabilityConflict], list[str]]:
    """Offer each installed engine package's lane that this hardware can run.

    A package tag is ``<engine name>-<lane>``. Only that compound tag is
    offered, never the bare engine name, so a placement is always stamped
    with a tag the node's package inventory can look up. A node with no
    package offers nothing here and reports no conflict.
    """
    tags: set[str] = set()
    conflicts: list[CapabilityConflict] = []
    for tag in sorted(facts.engine_package_builds):
        lane = tag.rsplit("-", 1)[-1]
        if package_engine_of(tag) is None or lane == tag:
            continue
        runnable = (
            facts.platform == "darwin"
            if lane == "metal"
            else _hardware_supports(lane, facts)
        )
        if runnable:
            tags.add(tag)
            continue
        conflicts.append(
            CapabilityConflict(
                code="invalid_engine_binary",
                message=(
                    f"The installed engine package for backend {tag!r} executes "
                    f"on {lane}, which this node's observed hardware does not "
                    "offer; the backend is not advertised."
                ),
                remediation=(
                    "Remove the package, or install the build for this node's "
                    "accelerator, and restart skulk."
                ),
            )
        )
    conflicts.extend(
        CapabilityConflict(
            code="invalid_engine_binary",
            message=(
                f"An installed engine package cannot be used and its backend "
                f"is not advertised: {problem}."
            ),
            remediation=(
                "Reinstall or roll back the package, or remove it, and "
                "restart skulk."
            ),
        )
        for problem in facts.engine_package_problems
    )
    return tags, conflicts, []


def derive_node_backends(facts: NodeFacts) -> BackendDerivation:
    """Derive the backend tags a node advertises, plus every loud conflict.

    Pure function over one :class:`NodeFacts` record; see the module docstring
    for the per-engine precedence. The returned conflicts are self-contained
    (message + remediation composed against this node's own paths and env) so
    telemetry consumers only render them.

    Args:
        facts: The observed-and-declared record for this node.

    Returns:
        The advertised tags, conflicts, and informational derivation notes.
    """
    tags: set[str] = set()
    conflicts: list[CapabilityConflict] = []
    notes: list[str] = []

    if facts.platform == "darwin":
        tags |= {"mlx", "mlx-metal"}
        if facts.mlx_audio_importable:
            tags |= {"mlx_audio", "mlx_audio-metal"}

    for derive in (
        _derive_llama_cpp,
        _derive_llama_server,
        _derive_vllm,
        _derive_comfy,
        _derive_test_video,
        _derive_audio_cpp,
        _derive_audio_cpp_speech,
        _derive_engine_packages,
    ):
        engine_tags, engine_conflicts, engine_notes = derive(facts)
        tags |= engine_tags
        conflicts.extend(engine_conflicts)
        notes.extend(engine_notes)

    if facts.platform == "darwin" and facts.gpus_of("apple") and facts.mlx_video_build_identity is not None:
        tags.update({"mlx_video", "mlx_video-metal"})

    native_image = facts.stable_diffusion_cpp_probe
    if native_image.outcome == "ready" and len(native_image.devices) == 1:
        from skulk.facts.inventory import hardware_class_inventory
        from skulk.provisioning.stable_diffusion_cpp import (
            native_image_build_hardware_matches,
        )

        if (
            native_image.build_identity is not None
            and native_image_build_hardware_matches(
                native_image.build_identity, hardware_class_inventory(facts)
            )
        ):
            tags.update(
                f"stable_diffusion_cpp-{compute}" for compute in native_image.computes
            )
    elif facts.stable_diffusion_cpp_binary.state != "not_configured":
        conflicts.append(
            CapabilityConflict(
                code="invalid_engine_binary",
                message="The configured native image engine did not verify its source and GPU.",
                remediation="Use a compatible pinned GPU image engine and refresh node resources.",
            )
        )

    # A node that can install the video engine advertises it before the
    # install, so placement can choose it; the worker installs the engine the
    # first time a video model lands here. A configured or wired install
    # already derived its tags above and leaves no install eligibility.
    on_demand: set[str] = set()
    if facts.mlx_video_build_identity is None:
        on_demand.update(facts.mlx_video_installable_builds)
        tags.update(facts.mlx_video_installable_builds)
    if (
        facts.comfy_on_demand_variants
        and facts.comfy_binary.state == "not_configured"
        and facts.comfy_root is None
    ):
        on_demand = {"comfy"} | {
            f"comfy-{variant}" for variant in facts.comfy_on_demand_variants
        }
        tags |= on_demand

    if facts.vllm_installable_builds and facts.vllm_binary.state == "not_configured":
        vllm_tags = {"vllm", *facts.vllm_installable_builds}
        on_demand.update(vllm_tags)
        tags.update(vllm_tags)

    if facts.stable_diffusion_cpp_binary.state == "not_configured":
        on_demand.update(facts.stable_diffusion_cpp_installable_builds)
        tags.update(facts.stable_diffusion_cpp_installable_builds)

    # A speech lane this node could install is offered unless a configured
    # server already serves it. The bare engine tag joins the offer only when
    # no lane is installed, so it never reads as on demand beside a real one.
    speech_offers = set(facts.audio_cpp_speech_installable_builds) - tags
    if speech_offers:
        if "audio_cpp_speech" not in tags:
            speech_offers.add("audio_cpp_speech")
        on_demand.update(speech_offers)
        tags.update(speech_offers)

    # An engine package this node could install is offered the same way. A
    # tag the node already holds a package for was derived above and is never
    # also offered on demand.
    installable_packages = {
        tag
        for tag in facts.engine_package_installable_builds
        if tag not in tags and package_engine_of(tag) is not None
    }
    on_demand.update(installable_packages)
    tags.update(installable_packages)

    if any(gpu.detection_source == "nvidia_device_node" for gpu in facts.gpus):
        # The #612 class: hardware is visibly present but the node cannot read
        # its name or VRAM, so served-context sizing and hardware attribution
        # silently degrade. The cause differs by whether the binding imports:
        # absent binding means an install gap; importable binding with no NVML
        # devices means the driver/library handshake failed.
        if facts.pynvml_importable:
            message = (
                "An NVIDIA GPU is present and nvidia-ml-py is installed, but "
                "NVML failed to enumerate it (likely a driver/library version "
                "mismatch); VRAM detection, served-context sizing, and "
                "hardware attribution are degraded."
            )
            remediation = (
                "Check `nvidia-smi` works and the NVIDIA driver matches the "
                "installed CUDA/NVML libraries, then restart skulk."
            )
        else:
            message = (
                "An NVIDIA GPU is present but nvidia-ml-py (pynvml) is not "
                "importable, so VRAM detection, served-context sizing, and "
                "hardware attribution are degraded."
            )
            remediation = (
                "Install nvidia-ml-py into skulk's environment "
                "(`uv pip install nvidia-ml-py`) and restart skulk."
            )
        conflicts.append(
            CapabilityConflict(
                code="gpu_detection_degraded",
                message=message,
                remediation=remediation,
            )
        )

    rpc = facts.rpc_server_binary
    if rpc.state in ("missing", "not_executable"):
        # #462: an explicit RPC override that cannot be used previously read
        # like the env var was never set when a donor spawn failed.
        conflicts.append(
            CapabilityConflict(
                code="invalid_engine_binary",
                message=(
                    f"{rpc.env_var} is set to {rpc.configured_path!r} but that "
                    f"path is {rpc.state.replace('_', ' ')}; RPC donor spawns "
                    "on this node will fail."
                ),
                remediation=(
                    f"Point {rpc.env_var} at an executable ggml-rpc-server "
                    "binary (or unset it to use the llama-server sibling) and "
                    "restart skulk."
                ),
            )
        )

    # A GPU node whose entire advertised set has no GPU compute tag is serving
    # everything on CPU: loud, unless an engine-specific conflict above already
    # named the cause (the served-engine #609 case emits its own).
    # Only installed engines count: an engine that installs on demand must not
    # hide a GPU node whose installed engines all run on CPU.
    installed_tags = tags - on_demand
    has_gpu_tag = any(
        tag.endswith(("-cuda", "-vulkan", "-rocm", "-metal")) for tag in installed_tags
    )
    already_flagged = any(c.code == "gpu_serving_disabled" for c in conflicts)
    if (
        installed_tags
        and facts.has_serving_gpu
        and not has_gpu_tag
        and not already_flagged
    ):
        conflicts.append(
            CapabilityConflict(
                code="gpu_serving_disabled",
                message=(
                    "A GPU is visible on this node but no inference engine "
                    "resolved a GPU backend; all serving would run on CPU at a "
                    "fraction of hardware speed."
                ),
                remediation=(
                    "Install or configure a GPU-enabled engine (GPU "
                    "llama-cpp-python build, SKULK_LLAMA_SERVER_BIN with a GPU "
                    f"llama-server build, or SKULK_VLLM_BIN); {_INSTALL_DOCS_HINT}."
                ),
            )
        )

    return BackendDerivation(
        backends=frozenset(tags),
        conflicts=tuple(conflicts),
        notes=tuple(notes),
        on_demand_backends=frozenset(on_demand),
    )
