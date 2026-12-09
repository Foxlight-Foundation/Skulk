# pyright: reportPrivateUsage=false
"""Broad package-descriptor compatibility, optional inspect, scoped negative caching, and per-model options.

Explicitly covers acceptance criteria AC02, AC03, AC04, AC05, AC06, AC07, and AC10
using the real EP05 TensorFold and Strata Schema 2 descriptors alongside synthetic
derivative, unlisted-architecture, failed-qualification, untested-hardware, and
alias-byte-change fixtures — with zero qualification fixtures required for success.
"""

from __future__ import annotations

import copy
import json
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import anyio
import pytest
from pydantic import JsonValue

import skulk.shared.models.model_cards as cards_module
from skulk.engines.compatibility import (
    assess_model_package_compatibility,
    evaluate_card_descriptor_compatibility,
    extract_model_artifact_facts,
    inspect_installed_engine_model,
    model_artifact_identity,
    node_conditions_for_backend,
)
from skulk.engines.descriptor import (
    EnginePackageDescriptor,
    canonical_options_digest,
    parse_engine_descriptor,
    resolve_engine_options,
)
from skulk.engines.load_results import (
    NON_CACHEABLE_REFUSAL_CODES,
    EngineLoadResults,
    is_cacheable_incompatibility_code,
    scoped_refusal_matches,
)
from skulk.engines.protocol import ModelIdentity
from skulk.engines.tests.package_fixtures import install_test_package
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.master.main import Master
from skulk.master.placement import (
    PlacementError,
    PlacementSettingsInvalidError,
    place_instance,
)
from skulk.master.tests.conftest import create_node_memory, create_node_network
from skulk.master.tests.test_placement import place_instance_command
from skulk.provisioning.tests.engine_package_fixtures import engine_descriptor_v2
from skulk.routing.router import get_node_id_keypair
from skulk.shared.models.model_cards import (
    ArtifactBundleConfig,
    ArtifactBundleFile,
    ModelCard,
    ModelTask,
    PlacementCardConfig,
    VisionCardConfig,
)
from skulk.shared.models.registry import (
    RegistryCapabilityClaim,
    RegistryEngineSupportClaim,
)
from skulk.shared.topology import Topology
from skulk.shared.types.commands import (
    ForwarderCommand,
    ForwarderDownloadCommand,
    SetModelEngineOptions,
)
from skulk.shared.types.common import ModelId, NodeId, SessionId, SystemId
from skulk.shared.types.engine_options import ModelEngineOptionsMap
from skulk.shared.types.engine_packages import (
    NodeEngineLoadResult,
    NodeEnginePackage,
)
from skulk.shared.types.events import (
    Event,
    GlobalForwarderEvent,
    LocalForwarderEvent,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state_sync import StateSyncMessage
from skulk.shared.types.tasks import LoadModel, Task, TaskId
from skulk.shared.types.telemetry import TelemetryView
from skulk.shared.types.worker.instances import (
    BoundInstance,
    InstanceId,
    MlxRingInstance,
)
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerReady,
    ShardAssignments,
)
from skulk.shared.types.worker.shards import PipelineShardMetadata, ShardMetadata
from skulk.utils.channels import channel, mp_channel
from skulk.worker.runner.engine_package.runner import Runner

NODE = NodeId("node-ep06")
BUILD_A = "a" * 64
BUILD_B = "b" * 64
STRATA_BUILD = "c" * 64

# Real EP05 TensorFold Schema 2 descriptor.
TENSORFOLD_EP05_DESCRIPTOR_DOC: dict[str, JsonValue] = {
    "schema_version": 2,
    "operations": {
        "chat": {
            "interface_version": 1,
            "features": ["text", "usage", "reasoning", "tools"],
        }
    },
    "artifact_formats": ["safetensors"],
    "architectures": [
        "qwen2",
        "qwen3",
        "qwen3_5",
        "qwen3_moe",
        "llama",
        "mistral",
        "gemma3",
        "gemma4",
        "gpt_oss",
        "nemotron",
    ],
    "allow_unlisted_architectures": True,
    "encodings": [],
    "excluded_encodings": [],
    "structural_requirements": [],
    "excluded_structural_features": [],
    "required_components": ["tokenizer"],
    "runtime_requirements": {},
    "options_schema": None,
    "option_defaults": {},
    "inspect": {"supported": False, "timeout_seconds": 10},
    "prepare": {"supported": False, "max_bytes": 2147483648, "timeout_seconds": 300},
}

# Real EP05 Strata Schema 2 descriptor.
STRATA_EP05_DESCRIPTOR_DOC: dict[str, JsonValue] = {
    "schema_version": 2,
    "operations": {
        "chat": {
            "interface_version": 2,
            "features": ["text", "usage", "reasoning", "tools"],
            "max_parallel_streams": 1,
        }
    },
    "artifact_formats": ["gguf", "strata_pack"],
    "architectures": ["qwen3_5", "qwen3_next"],
    "allow_unlisted_architectures": True,
    "encodings": [],
    "excluded_encodings": [],
    "structural_requirements": ["strata_model_manifest"],
    "excluded_structural_features": [],
    "required_components": ["tokenizer"],
    "runtime_requirements": {},
    "options_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "expert_cache": {
                "type": "integer",
                "title": "Expert cache slots",
                "description": "Optional override for resident MoE expert cache slot count.",
                "minimum": 1,
                "maximum": 1024,
            }
        },
    },
    "option_defaults": {},
    "inspect": {"supported": True, "timeout_seconds": 10},
    "prepare": {"supported": False, "max_bytes": 2147483648, "timeout_seconds": 300},
}


def _descriptor(doc: dict[str, JsonValue]) -> EnginePackageDescriptor:
    return parse_engine_descriptor(canonical_json(doc))


def _derivative_card(
    model_id: str = "community/brand-new-qwen3-finetune",
    *,
    family: str = "qwen3",
    registry_architecture: str | None = None,
    registry_artifact_format: str | None = "safetensors",
    quantization: str = "bf16",
    gguf_file: str | None = None,
    source_revision: str = "1" * 40,
    bundle_files: tuple[tuple[str, int, str | None], ...] | None = None,
    compatible_backends: frozenset[str] = frozenset({"mlx"}),
    tasks: list[ModelTask] | None = None,
    vision: VisionCardConfig | None = None,
    registry_card_id: str | None = None,
) -> ModelCard:
    bundle: ArtifactBundleConfig | None = None
    if bundle_files is not None:
        files = tuple(
            ArtifactBundleFile(path=path, size_bytes=size, object_id=obj_id)
            for path, size, obj_id in bundle_files
        )
        bundle = ArtifactBundleConfig(
            bundle_id="bundle_" + "a" * 52,
            files=files,
            download_size=sum(item.size_bytes for item in files),
        )
    return ModelCard(
        model_id=ModelId(model_id),
        source_revision=source_revision,
        storage_size=Memory.from_gb(4),
        n_layers=2,
        hidden_size=64,
        supports_tensor=False,
        tasks=tasks or [ModelTask.TextGeneration],
        family=family,
        quantization=quantization,
        gguf_file=gguf_file,
        artifact_bundle=bundle,
        vision=vision,
        registry_card_id=registry_card_id,
        registry_provenance="foxlight" if registry_card_id is not None else None,
        registry_architecture=registry_architecture,
        registry_artifact_format=registry_artifact_format,
        registry_capability_claims=(
            (
                RegistryCapabilityClaim(
                    capability_id="text.generate",
                    scope="model",
                    status="claimed",
                    source="upstream_structured",
                    confidence=1.0,
                ),
            )
            if registry_card_id is not None
            else ()
        ),
        placement=PlacementCardConfig(compatible_backends=compatible_backends),
    )


def _node_with_packages(
    *packages: tuple[str, str, str, dict[str, JsonValue] | None],
    extra_backends: frozenset[str] = frozenset(),
    hardware_classes: frozenset[str] = frozenset({"amd:gfx1100"}),
    unsupported: tuple[NodeEngineLoadResult, ...] = (),
) -> NodeResources:
    """Construct NodeResources carrying Schema 2 packages bound to exact build digests."""
    pkg_builds: dict[str, str] = {}
    pkg_reports: list[NodeEnginePackage] = []
    for engine_id, tag, build, desc_doc in packages:
        lane = tag.rsplit("-", 1)[-1]
        pkg_builds[tag] = build
        pkg_reports.append(
            NodeEnginePackage(
                engine_id=engine_id,
                lane=lane,
                backend_tag=tag,
                status="active",
                build=build,
                installed_builds=(build,),
                unsupported_models=tuple(
                    item for item in unsupported if item.build == build
                ),
                descriptor=desc_doc,
            )
        )
    return NodeResources(
        backends=frozenset({*pkg_builds, *extra_backends}),
        architecture="x86_64",
        engine_builds=pkg_builds,
        hardware_classes=hardware_classes,
        engine_packages=tuple(pkg_reports),
    )


def _place(
    card: ModelCard,
    resources: NodeResources,
    *,
    model_engine_options: ModelEngineOptionsMap | None = None,
    engine_options: dict[str, JsonValue] | None = None,
    engine_order: list[str] | None = None,
) -> ShardMetadata:
    topology = Topology()
    topology.add_node(NODE)
    command = place_instance_command(card)
    if engine_order is not None:
        command = command.model_copy(update={"engine_order": engine_order})
    placements = place_instance(
        command,
        topology,
        {},
        {NODE: create_node_memory(Memory.from_gb(64).in_bytes)},
        {NODE: create_node_network()},
        node_resources={NODE: resources},
        model_engine_options=model_engine_options,
        engine_options=engine_options,
    )
    instance = next(iter(placements.values()))
    return next(iter(instance.shard_assignments.runner_to_shard.values()))


# --- AC02: Broad descriptor matching for brand-new derivatives ----------------


def test_ac02_brand_new_derivative_matches_tensorfold_and_strata_without_registry_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC02 / BC2 / CM2: A derivative with zero registry engine-support rows matches via descriptor."""
    monkeypatch.setattr(cards_module, "_registry_engine_support", ())

    # Brand-new safetensors Qwen3 fine-tune whose card only declares MLX.
    qwen_derivative = _derivative_card(
        "random-user/qwen3-8b-roleplay-finetune-v9",
        family="qwen3",
        registry_artifact_format="safetensors",
        quantization="bf16",
    )
    tf_resources = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, TENSORFOLD_EP05_DESCRIPTOR_DOC)
    )
    shard = _place(qwen_derivative, tf_resources)
    assert shard.resolved_backend == "tensorfold-rocm"
    assert shard.resolved_engine_build == BUILD_A

    # Extra vision metadata on a chat card must not prevent a text-capable package from serving chat.
    qwen_vlm_derivative = _derivative_card(
        "random-user/qwen3.5-vl-finetune",
        family="qwen3.5",
        registry_artifact_format="safetensors",
        vision=VisionCardConfig(image_token_id=7, model_type="qwen3_5"),
    )
    vlm_shard = _place(qwen_vlm_derivative, tf_resources)
    assert vlm_shard.resolved_backend == "tensorfold-rocm"
    assert vlm_shard.resolved_engine_build == BUILD_A

    # Brand-new Strata pack derivative with strata_model_manifest matches Strata directly.
    strata_derivative = _derivative_card(
        "random-user/qwen3.5-moe-strata-pack",
        family="qwen3_5",
        registry_artifact_format="strata_pack",
        bundle_files=(
            ("model.strata.json", 512, None),
            ("tokenizer.json", 1024, None),
            ("weights.bin", 4096, None),
        ),
    )
    strata_resources = _node_with_packages(
        ("foxlight.strata", "strata-rocm", STRATA_BUILD, STRATA_EP05_DESCRIPTOR_DOC)
    )
    verdict = evaluate_card_descriptor_compatibility(
        strata_derivative, _descriptor(STRATA_EP05_DESCRIPTOR_DOC)
    )
    assert verdict.result == "compatible"
    strata_shard = _place(strata_derivative, strata_resources)
    assert strata_shard.resolved_backend == "strata-rocm"
    assert strata_shard.resolved_engine_build == STRATA_BUILD


def test_cm3_newer_build_descriptor_never_labels_older_build_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CM3: Descriptor matching is bound strictly to the exact selected build digest."""
    monkeypatch.setattr(cards_module, "_registry_engine_support", ())

    card = _derivative_card(
        "community/qwen3-derivative",
        family="qwen3",
        registry_artifact_format="safetensors",
    )
    # Build A is active on the node without a descriptor (Schema 1); build B carries
    # the Schema 2 descriptor as a separate offered/stale entry. Build B's claims
    # MUST NOT make build A eligible.
    resources = NodeResources(
        backends=frozenset({"tensorfold-rocm"}),
        engine_builds={"tensorfold-rocm": BUILD_A},
        engine_packages=(
            NodeEnginePackage(
                engine_id="foxlight.tensorfold",
                lane="rocm",
                backend_tag="tensorfold-rocm",
                status="active",
                build=BUILD_A,
                installed_builds=(BUILD_A, BUILD_B),
                descriptor=None,
            ),
            NodeEnginePackage(
                engine_id="foxlight.tensorfold",
                lane="rocm",
                backend_tag="tensorfold-rocm",
                status="offered",
                build=BUILD_B,
                descriptor=TENSORFOLD_EP05_DESCRIPTOR_DOC,
            ),
        ),
    )
    with pytest.raises(PlacementError):
        _place(card, resources)


# --- AC03 & AC06: Qualification non-veto & untested compatible hardware -------


def test_ac03_and_ac06_failed_missing_or_narrow_qualification_never_vetoes_compatible_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC03, AC06, BC1, BC5: Failed/stale/other-GPU qualification never blocks a compatible match."""
    card_id = "card_" + "q" * 52
    card = _derivative_card(
        "community/qwen3-5-quant",
        family="qwen3_5",
        registry_architecture="qwen3_5",
        registry_artifact_format="safetensors",
        registry_card_id=card_id,
    )
    failed_qual = RegistryEngineSupportClaim.model_validate(
        {
            "engine": "tensorfold",
            "engine_build": BUILD_A,
            "architecture": "qwen3_5",
            "artifact_format": "safetensors",
            "artifact_card_id": card_id,
            "quantization": "bf16",
            "capability_id": "text.generate",
            "status": "unsupported",
            "evidence_kind": "load_qualification",
            "evidence_trust": "foxlight_observed",
            "source_url": "https://example.org/failed-qual",
            "source_sha256": "1" * 64,
            "rationale": "Historical failed qualification run.",
            "hardware_classes": ("amd:gfx1100",),
            "claim_id": "support_" + "a" * 52,
            "recorded_by": "test",
            "created_at": datetime.now(UTC),
        }
    )
    other_gpu_positive_qual = RegistryEngineSupportClaim.model_validate(
        {
            "engine": "tensorfold",
            "engine_build": BUILD_A,
            "architecture": "qwen3_5",
            "artifact_format": "safetensors",
            "artifact_card_id": card_id,
            "quantization": "bf16",
            "capability_id": "text.generate",
            "status": "supported",
            "evidence_kind": "load_qualification",
            "evidence_trust": "foxlight_observed",
            "source_url": "https://example.org/other-gpu-qual",
            "source_sha256": "2" * 64,
            "rationale": "Tested only on gfx1151.",
            "hardware_classes": ("amd:gfx1151",),
            "claim_id": "support_" + "b" * 52,
            "recorded_by": "test",
            "created_at": datetime.now(UTC),
        }
    )
    monkeypatch.setattr(
        cards_module,
        "_registry_engine_support",
        (failed_qual, other_gpu_positive_qual),
    )

    # Node runs an untested compatible GPU (amd:gfx1100) — NOT gfx1151!
    untested_gpu_resources = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, TENSORFOLD_EP05_DESCRIPTOR_DOC),
        hardware_classes=frozenset({"amd:gfx1100"}),
    )

    # Diagnostic view cleanly separates compatibility, readiness, and qualification.
    (assessment,) = assess_model_package_compatibility(card, untested_gpu_resources)
    assert assessment.compatibility == "compatible"
    assert assessment.readiness == "ready"
    assert assessment.qualification == "unqualified"

    # Placement admits the untested compatible device despite failed + narrow-GPU qualifications.
    shard = _place(card, untested_gpu_resources)
    assert shard.resolved_backend == "tensorfold-rocm"
    assert shard.resolved_engine_build == BUILD_A


# --- AC04: Scoped technical Incompatible --------------------------------------


def test_ac04_scoped_technical_incompatibility_explains_and_allows_other_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC04 / BC3: Contradicted technical requirements yield clear Incompatible while other engines work."""
    monkeypatch.setattr(cards_module, "_registry_engine_support", ())

    # 1) Excluded encoding: package A excludes 'nf4', package B allows it -> B succeeds.
    excludes_nf4 = copy.deepcopy(TENSORFOLD_EP05_DESCRIPTOR_DOC)
    excludes_nf4["excluded_encodings"] = ["nf4"]
    nf4_card = _derivative_card(
        "community/qwen3-nf4",
        family="qwen3",
        registry_artifact_format="safetensors",
        quantization="NF4",
    )
    only_a = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, excludes_nf4)
    )
    with pytest.raises(PlacementError, match="encoding_excluded"):
        _place(nf4_card, only_a)

    both = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, excludes_nf4),
        ("foxlight.otherfold", "otherfold-rocm", BUILD_B, TENSORFOLD_EP05_DESCRIPTOR_DOC),
    )
    shard = _place(nf4_card, both)
    assert shard.resolved_backend == "otherfold-rocm"
    assert shard.resolved_engine_build == BUILD_B

    # 2) Unsupported container format: GGUF fails TensorFold (safetensors-only), succeeds on Strata.
    gguf_card = _derivative_card(
        "community/qwen3-5-gguf",
        family="qwen3_5",
        registry_artifact_format="gguf",
        gguf_file="model-q4_k_m.gguf",
        quantization="Q4_K_M",
    )
    tf_only = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, TENSORFOLD_EP05_DESCRIPTOR_DOC)
    )
    with pytest.raises(PlacementError, match="artifact_format_unsupported"):
        _place(gguf_card, tf_only)

    tf_and_strata = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, TENSORFOLD_EP05_DESCRIPTOR_DOC),
        ("foxlight.strata", "strata-rocm", STRATA_BUILD, STRATA_EP05_DESCRIPTOR_DOC),
    )
    strata_shard = _place(gguf_card, tf_and_strata)
    assert strata_shard.resolved_backend == "strata-rocm"

    # 3) Missing required component: bundle explicitly omits tokenizer.
    no_tokenizer_card = _derivative_card(
        "community/qwen3-weights-only",
        family="qwen3",
        registry_artifact_format="safetensors",
        bundle_files=(("config.json", 128, None), ("model.safetensors", 4096, None)),
    )
    with pytest.raises(PlacementError, match="missing_required_component"):
        _place(no_tokenizer_card, tf_only)

    # 4) Unavailable operation: embedding card against chat-only package.
    embed_card = _derivative_card(
        "community/qwen3-embed",
        family="qwen3",
        registry_artifact_format="safetensors",
        tasks=[ModelTask.TextEmbedding],
    )
    with pytest.raises(PlacementError, match="operation_unsupported"):
        _place(embed_card, tf_only)

    # 5) Missing required host feature: chat requires an unimplemented feature.
    req_feature_doc = copy.deepcopy(TENSORFOLD_EP05_DESCRIPTOR_DOC)
    ops = cast("dict[str, dict[str, JsonValue]]", req_feature_doc["operations"])
    ops["chat"] = {
        "interface_version": 2,
        "features": ["text", "future_mandatory_feat"],
        "required_features": ["future_mandatory_feat"],
    }
    req_feat_resources = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, req_feature_doc)
    )
    with pytest.raises(PlacementError, match="feature_unsupported"):
        _place(
            _derivative_card("community/qwen3-plain", family="qwen3"),
            req_feat_resources,
        )


# --- AC05: Unknown compatibility & bounded optional inspect -------------------


def test_ac05_unlisted_architecture_yields_unknown_and_is_not_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC05 / BC4: General format loaders return Unknown for unlisted families and stay eligible."""
    monkeypatch.setattr(cards_module, "_registry_engine_support", ())

    unlisted_card = _derivative_card(
        "community/brand-new-mamba3-7b",
        family="mamba3",
        registry_artifact_format="safetensors",
    )
    verdict = evaluate_card_descriptor_compatibility(
        unlisted_card, _descriptor(TENSORFOLD_EP05_DESCRIPTOR_DOC)
    )
    assert verdict.result == "unknown"
    assert verdict.reason_code == "architecture_unlisted"

    tf_resources = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, TENSORFOLD_EP05_DESCRIPTOR_DOC)
    )
    shard = _place(unlisted_card, tf_resources)
    assert shard.resolved_backend == "tensorfold-rocm"
    assert shard.resolved_engine_build == BUILD_A


def _inspect_adapter_source(mode: str) -> str:
    """Small real protocol-2 adapter answering hello/inspect/load/health/unload/stop."""
    return textwrap.dedent(
        f"""
        import http.server
        import json
        import struct
        import sys
        import threading
        import time

        MODE = {mode!r}

        def read_frame():
            header = sys.stdin.buffer.read(4)
            if not header:
                return None
            length = struct.unpack(">I", header)[0]
            return json.loads(sys.stdin.buffer.read(length).decode("utf-8"))

        def write_frame(obj):
            body = json.dumps(obj).encode("utf-8")
            sys.stdout.buffer.write(struct.pack(">I", len(body)) + body)
            sys.stdout.buffer.flush()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                self.send_response(200)
                self.end_headers()

        server = None
        state_file = None

        while True:
            req = read_frame()
            if req is None:
                break
            base = {{"sequence": req["sequence"], "build_digest": req["build_digest"]}}
            kind = req["type"]
            if kind == "hello":
                write_frame({{**base, "type": "hello", "version": 2}})
            elif kind == "inspect":
                if MODE == "timeout_then_load":
                    marker = req["model"]["directory"] + "/.inspect_timed_out"
                    try:
                        open(marker, "x").close()
                        time.sleep(5.0)
                    except FileExistsError:
                        write_frame({{**base, "type": "inspect", "result": "unknown", "reason_code": "unverified", "detail": "proceed"}})
                elif MODE == "timeout":
                    time.sleep(5.0)
                elif MODE == "incompatible":
                    write_frame({{**base, "type": "inspect", "result": "incompatible", "reason_code": "missing_manifest", "detail": "no strata manifest"}})
                else:
                    write_frame({{**base, "type": "inspect", "result": "compatible", "detail": "ok"}})
            elif kind == "load":
                server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                threading.Thread(target=server.serve_forever, daemon=True).start()
                write_frame({{**base, "type": "load", "endpoint_port": server.server_address[1], "applied": req["settings"]}})
            elif kind == "health":
                write_frame({{**base, "type": "health", "ready": True}})
            elif kind == "unload":
                if server is not None:
                    server.shutdown()
                write_frame({{**base, "type": "unload", "released": True}})
            elif kind == "stop":
                write_frame({{**base, "type": "stop"}})
                break
        """
    )


def test_ac05_inspect_timeout_degrades_to_unknown_and_runner_still_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CM3 / AC05: Bounded inspect timeout leaves verdict Unknown and never invents Incompatible."""
    model_dir = tmp_path / "models" / "mamba3"
    model_dir.mkdir(parents=True)
    desc_doc = copy.deepcopy(STRATA_EP05_DESCRIPTOR_DOC)
    desc_doc["inspect"] = {"supported": True, "timeout_seconds": 1}

    # 1) Direct inspect helper: timeout degrades to unknown (inspect_timeout).
    timeout_pkg = install_test_package(
        tmp_path / "work-timeout",
        tmp_path / "pkg-timeout",
        engine_id="foxlight.strata",
        lane="cpu",
        adapter=_inspect_adapter_source("timeout").encode("utf-8"),
        descriptor=desc_doc,
        protocol=(1, 2),
    )
    model_id = ModelIdentity(
        model_id="community/mamba3-gguf",
        source_revision="2" * 40,
        directory=str(model_dir),
    )
    verdict = inspect_installed_engine_model(
        timeout_pkg, model=model_id, state_root=tmp_path / "state-1"
    )
    assert verdict.result == "unknown"
    assert verdict.reason_code == "inspect_timeout"

    # 2) Direct inspect helper: absent files returns unknown without launching adapter.
    missing_verdict = inspect_installed_engine_model(
        timeout_pkg,
        model=ModelIdentity(
            model_id="community/mamba3-gguf",
            source_revision="2" * 40,
            directory=str(tmp_path / "does-not-exist"),
        ),
        state_root=tmp_path / "state-missing",
    )
    assert missing_verdict.result == "unknown"
    assert missing_verdict.reason_code == "model_files_absent"

    # 3) Direct inspect helper: explicit incompatible is returned cleanly.
    incompat_pkg = install_test_package(
        tmp_path / "work-incompat",
        tmp_path / "pkg-incompat",
        engine_id="foxlight.strata",
        lane="cpu",
        adapter=_inspect_adapter_source("incompatible").encode("utf-8"),
        descriptor=desc_doc,
        protocol=(1, 2),
    )
    incompat_verdict = inspect_installed_engine_model(
        incompat_pkg, model=model_id, state_root=tmp_path / "state-incompat"
    )
    assert incompat_verdict.result == "incompatible"
    assert incompat_verdict.reason_code == "missing_manifest"

    # 4) Runner._load_model: when inspect times out on an unknown card, the runner
    # degrades to unknown (never invents incompatible) and succeeds with load!
    def _fake_model_path(*_args: object, **_kwargs: object) -> Path:
        return model_dir

    monkeypatch.setattr(
        "skulk.worker.runner.engine_package.request.build_model_path",
        _fake_model_path,
    )
    timeout_then_load_pkg = install_test_package(
        tmp_path / "work-runner-timeout",
        tmp_path / "pkg-runner-timeout",
        engine_id="foxlight.strata",
        lane="cpu",
        adapter=_inspect_adapter_source("timeout_then_load").encode("utf-8"),
        descriptor=desc_doc,
        protocol=(1, 2),
    )
    unknown_gguf_card = _derivative_card(
        "community/mamba3-gguf",
        family="mamba3",
        registry_artifact_format="gguf",
        gguf_file="mamba3.gguf",
        compatible_backends=frozenset({"strata"}),
    )
    runner_id = RunnerId("runner-ep06-inspect")
    shard = PipelineShardMetadata(
        model_card=unknown_gguf_card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=2,
        n_layers=2,
        resolved_backend="strata-cpu",
        resolved_engine_build=timeout_then_load_pkg.digest,
    )
    instance = MlxRingInstance(
        instance_id=InstanceId("inst-ep06-inspect"),
        shard_assignments=ShardAssignments(
            model_id=unknown_gguf_card.model_id,
            runner_to_shard={runner_id: shard},
            node_to_runner={NODE: runner_id},
        ),
        hosts_by_node={},
        ephemeral_port=24500,
    )
    bound = BoundInstance(
        instance=instance, bound_runner_id=runner_id, bound_node_id=NODE
    )
    event_sender, _event_receiver = mp_channel[Event]()
    _task_sender, task_receiver = mp_channel[Task]()
    _cancel_sender, cancel_receiver = mp_channel[TaskId]()
    runner = Runner(
        bound,
        event_sender,
        task_receiver,
        cancel_receiver,
        timeout_then_load_pkg,
        context_token_limit=4096,
        state_root=tmp_path / "runner-state",
    )
    try:
        runner._load_model(LoadModel(instance_id=instance.instance_id))
        assert isinstance(runner.current_status, RunnerReady)
    finally:
        runner._teardown_server()

    # 5) Runner._load_model: explicit inspect incompatible emits typed unsupported_model refusal.
    runner_bad = Runner(
        bound,
        event_sender,
        task_receiver,
        cancel_receiver,
        incompat_pkg,
        context_token_limit=4096,
        state_root=tmp_path / "runner-state-bad",
    )
    with pytest.raises(RuntimeError, match="unsupported_model"):
        runner_bad._load_model(LoadModel(instance_id=instance.instance_id))
    assert not isinstance(runner_bad.current_status, RunnerFailed)


# --- AC07: Exact scoped negative result caching (BC6, CM4) --------------------


def test_ac07_exact_scoped_negative_cache_never_poisons_other_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC07 / BC6 / CM4: Scoped refusal blocks ONLY its exact 5-tuple and never caches transient errors."""
    monkeypatch.setattr(cards_module, "_registry_engine_support", ())

    # 1) Transient, memory-pressure, cancellation, timeout, and feature refusals are NEVER cached.
    cache = EngineLoadResults()
    for code in sorted(NON_CACHEABLE_REFUSAL_CODES):
        assert not is_cacheable_incompatibility_code(code)
        cache.record(
            "strata-rocm",
            NodeEngineLoadResult(
                build=STRATA_BUILD,
                outcome="refused",
                code=code,
                model_id="community/qwen3-5-pack",
                at_unix_ms=1000,
                artifact_identity="a" * 64,
                operation="chat",
                options_digest=canonical_options_digest({}),
                node_conditions="cond-a",
            ),
        )
    assert cache.unsupported_for_tag("strata-rocm") == ()

    # 2) Same model_id alias with updated artifact bytes -> distinct artifact_identity.
    card_v1 = _derivative_card(
        "community/qwen3-5-alias",
        family="qwen3_5",
        registry_artifact_format="strata_pack",
        source_revision="1" * 40,
        quantization="Q4_K_M",
        bundle_files=(
            ("model.strata.json", 512, "sha256:" + "1" * 64),
            ("tokenizer.json", 1024, "sha256:" + "2" * 64),
        ),
    )
    card_v2_updated_bytes = _derivative_card(
        "community/qwen3-5-alias",
        family="qwen3_5",
        registry_artifact_format="strata_pack",
        source_revision="2" * 40,
        quantization="Q4_K_M",
        bundle_files=(
            ("model.strata.json", 512, "sha256:" + "9" * 64),
            ("tokenizer.json", 1024, "sha256:" + "2" * 64),
        ),
    )
    card_other_quant = _derivative_card(
        "community/qwen3-5-alias",
        family="qwen3_5",
        registry_artifact_format="strata_pack",
        source_revision="1" * 40,
        quantization="Q8_0",
        bundle_files=(
            ("model.strata.json", 512, "sha256:" + "1" * 64),
            ("tokenizer.json", 1024, "sha256:" + "2" * 64),
        ),
    )
    id_v1 = model_artifact_identity(card_v1)
    id_v2 = model_artifact_identity(card_v2_updated_bytes)
    id_q8 = model_artifact_identity(card_other_quant)
    assert len({id_v1, id_v2, id_q8}) == 3

    opts_default_digest = canonical_options_digest({})
    opts_64_digest = canonical_options_digest({"expert_cache": 64})
    base_node = _node_with_packages(
        ("foxlight.strata", "strata-rocm", STRATA_BUILD, STRATA_EP05_DESCRIPTOR_DOC),
        hardware_classes=frozenset({"amd:gfx1100"}),
    )
    cond_gfx1100 = node_conditions_for_backend(base_node, "strata-rocm")

    refusal_v1_default = NodeEngineLoadResult(
        build=STRATA_BUILD,
        outcome="refused",
        code="unsupported_model",
        model_id=str(card_v1.model_id),
        at_unix_ms=2000,
        artifact_identity=id_v1,
        operation="chat",
        options_digest=opts_default_digest,
        node_conditions=cond_gfx1100,
    )
    cache.record("strata-rocm", refusal_v1_default)

    # Exact 5-tuple matches and is blocked.
    assert cache.is_unsupported(
        "strata-rocm",
        build=STRATA_BUILD,
        model_id=str(card_v1.model_id),
        artifact_identity=id_v1,
        operation="chat",
        options_digest=opts_default_digest,
        node_conditions=cond_gfx1100,
    )
    # Different operation ("embeddings") is NOT poisoned.
    assert not scoped_refusal_matches(
        refusal_v1_default,
        model_id=str(card_v1.model_id),
        build=STRATA_BUILD,
        artifact_identity=id_v1,
        operation="embeddings",
        options_digest=opts_default_digest,
        node_conditions=cond_gfx1100,
    )

    node_with_refusal = _node_with_packages(
        ("foxlight.strata", "strata-rocm", STRATA_BUILD, STRATA_EP05_DESCRIPTOR_DOC),
        hardware_classes=frozenset({"amd:gfx1100"}),
        unsupported=(refusal_v1_default,),
    )

    # Exact refused scope is rejected by placement.
    with pytest.raises(PlacementError, match="refused to load this model as unsupported"):
        _place(card_v1, node_with_refusal)

    # (a) Updated artifact bytes behind the SAME model_id alias -> NOT poisoned!
    assert _place(card_v2_updated_bytes, node_with_refusal).resolved_backend == "strata-rocm"

    # (b) Different quantization -> NOT poisoned!
    assert _place(card_other_quant, node_with_refusal).resolved_backend == "strata-rocm"

    # (c) Changed relevant engine options -> NOT poisoned!
    opts_shard = _place(
        card_v1,
        node_with_refusal,
        model_engine_options={card_v1.model_id: {"strata": {"expert_cache": 64}}},
    )
    assert opts_shard.resolved_backend == "strata-rocm"
    assert opts_shard.engine_options == {"expert_cache": 64}
    assert opts_shard.engine_options_digest == opts_64_digest

    # (d) Newer package build B -> NOT poisoned!
    node_newer_build = _node_with_packages(
        ("foxlight.strata", "strata-rocm", BUILD_B, STRATA_EP05_DESCRIPTOR_DOC),
        hardware_classes=frozenset({"amd:gfx1100"}),
        unsupported=(refusal_v1_default,),
    )
    assert _place(card_v1, node_newer_build).resolved_engine_build == BUILD_B

    # (e) Different relevant node conditions (different GPU class) -> NOT poisoned!
    node_other_gpu = _node_with_packages(
        ("foxlight.strata", "strata-rocm", STRATA_BUILD, STRATA_EP05_DESCRIPTOR_DOC),
        hardware_classes=frozenset({"amd:gfx1151"}),
        unsupported=(refusal_v1_default,),
    )
    assert _place(card_v1, node_other_gpu).resolved_backend == "strata-rocm"


# --- AC10: Per-model engine options storage, layering & settings_invalid ------


def test_ac10_per_model_options_defaults_overrides_and_settings_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC10 / OP1 / OP2: Descriptor defaults -> per-model options -> launch overrides; invalid -> settings_invalid."""
    monkeypatch.setattr(cards_module, "_registry_engine_support", ())

    # Descriptor with property defaults + explicit schema constraints (no Skulk-named fields).
    custom_desc_doc = copy.deepcopy(engine_descriptor_v2())
    card = _derivative_card(
        "community/qwen2-custom-opts",
        family="qwen2",
        registry_artifact_format="safetensors",
    )
    resources = _node_with_packages(
        ("foxlight.tensorfold", "tensorfold-rocm", BUILD_A, custom_desc_doc)
    )
    descriptor = _descriptor(custom_desc_doc)

    # 1) Zero manual setup: ordinary derivative gets valid descriptor defaults automatically.
    default_shard = _place(card, resources)
    expected_default = resolve_engine_options(descriptor)
    assert default_shard.engine_options == expected_default.options
    assert default_shard.engine_options_digest == expected_default.options_digest

    # 2) Stored per-model engine options overlay descriptor defaults.
    per_model = {
        card.model_id: {
            "tensorfold": {"kv_cache_dtype": "fp8", "max_num_seqs": 4},
        }
    }
    model_shard = _place(card, resources, model_engine_options=per_model)
    expected_model = resolve_engine_options(
        descriptor, model_options={"kv_cache_dtype": "fp8", "max_num_seqs": 4}
    )
    assert model_shard.engine_options == expected_model.options
    assert model_shard.engine_options_digest == expected_model.options_digest

    # 3) Per-launch overrides take precedence over per-model options.
    launch_shard = _place(
        card,
        resources,
        model_engine_options=per_model,
        engine_options={"max_num_seqs": 16},
    )
    expected_launch = resolve_engine_options(
        descriptor,
        model_options={"kv_cache_dtype": "fp8", "max_num_seqs": 4},
        launch_overrides={"max_num_seqs": 16},
    )
    assert launch_shard.engine_options == expected_launch.options
    assert launch_shard.engine_options_digest == expected_launch.options_digest

    # 4) Invalid options against Strata's real descriptor fail with typed settings_invalid.
    strata_card = _derivative_card(
        "community/qwen3-5-strata-opts",
        family="qwen3_5",
        registry_artifact_format="strata_pack",
        bundle_files=(
            ("model.strata.json", 512, None),
            ("tokenizer.json", 1024, None),
        ),
    )
    strata_resources = _node_with_packages(
        ("foxlight.strata", "strata-rocm", STRATA_BUILD, STRATA_EP05_DESCRIPTOR_DOC)
    )
    for bad_opts in (
        {"expert_cache": 9999},  # exceeds maximum 1024
        {"expert_cache": "not-an-int"},  # wrong type
        {"invented_option": True},  # unknown option key
    ):
        with pytest.raises(PlacementSettingsInvalidError) as caught:
            _place(
                strata_card,
                strata_resources,
                model_engine_options={strata_card.model_id: {"strata": bad_opts}},
            )
        assert caught.value.code == "settings_invalid"
        assert "settings_invalid" in str(caught.value)


async def test_ac10_master_orders_set_model_engine_options_command() -> None:
    """Master orders SetModelEngineOptions -> ModelEngineOptionsSet and updates State."""
    keypair = get_node_id_keypair()
    master_node = NodeId(keypair.to_node_id())
    session_id = SessionId(master_node_id=master_node, election_clock=0)
    ge_sender, _ge_recv = channel[GlobalForwarderEvent]()
    command_sender, co_receiver = channel[ForwarderCommand]()
    local_event_sender, le_receiver = channel[LocalForwarderEvent]()
    state_sync_sender, state_sync_receiver = channel[StateSyncMessage]()
    fcds, _fcdr = channel[ForwarderDownloadCommand]()
    ev_send, ev_recv = channel[Event]()

    async def mock_event_router() -> None:
        idx = 0
        origin = SystemId()
        with ev_recv as events:
            async for event in events:
                await local_event_sender.send(
                    LocalForwarderEvent(
                        origin=origin, origin_idx=idx, session=session_id, event=event
                    )
                )
                idx += 1

    master = Master(
        master_node,
        session_id,
        event_sender=ev_send,
        global_event_sender=ge_sender,
        local_event_receiver=le_receiver,
        command_receiver=co_receiver,
        state_sync_receiver=state_sync_receiver,
        state_sync_sender=state_sync_sender,
        download_command_sender=fcds,
        telemetry_view=TelemetryView(),
    )
    model_id = ModelId("community/qwen3-5-strata")
    async with anyio.create_task_group() as tg:
        tg.start_soon(master.run)
        tg.start_soon(mock_event_router)
        await command_sender.send(
            ForwarderCommand(
                origin=SystemId("API"),
                command=SetModelEngineOptions(
                    model_id=model_id,
                    backend_key="strata",
                    engine_options={"expert_cache": 128},
                ),
            )
        )
        with anyio.fail_after(5):
            while model_id not in master.state.model_engine_options:
                await anyio.sleep(0.01)
        assert master.state.model_engine_options == {
            model_id: {"strata": {"expert_cache": 128}}
        }
        await command_sender.send(
            ForwarderCommand(
                origin=SystemId("API"),
                command=SetModelEngineOptions(
                    model_id=model_id,
                    backend_key="strata",
                    engine_options=None,
                ),
            )
        )
        with anyio.fail_after(5):
            while model_id in master.state.model_engine_options:
                await anyio.sleep(0.01)
        assert master.state.model_engine_options == {}
        tg.cancel_scope.cancel()


def test_facts_extraction_uses_generic_metadata_never_repo_name() -> None:
    """Verify ModelArtifactFacts ignores repo name and reads verified card fields."""
    card = _derivative_card(
        "totally-unrelated-org/opaque-name-42",
        family="qwen3_5",
        registry_artifact_format="safetensors",
        quantization="FP8",
    )
    facts = extract_model_artifact_facts(card)
    assert facts.artifact_format == "safetensors"
    assert facts.architecture == "qwen3_5"
    assert facts.encoding == "fp8"
    assert facts.available_components == frozenset({"tokenizer"})
    assert len(facts.artifact_identity) == 64
    assert sys.version_info >= (3, 13)
    assert json.loads(canonical_json(TENSORFOLD_EP05_DESCRIPTOR_DOC))["schema_version"] == 2
