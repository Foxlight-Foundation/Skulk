# pyright: reportPrivateUsage=false
"""Tests for signed registry loading and artifact identity separation."""

import asyncio
import base64
import hashlib
import json
import re
import threading
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock

import pytest
from anyio import Path as AsyncPath
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
from tuf.api.exceptions import DownloadHTTPError

import skulk.download.download_utils as download_utils
import skulk.shared.constants as constants_module
import skulk.shared.models.model_cards as model_cards_module
import skulk.shared.models.registry as registry_module
from skulk.security.pq_companion import PqRoot, context_bytes, signed_message
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    load_cached_registry_engine_support,
    registry_model_cards,
    registry_supported_backends_for_node,
)
from skulk.shared.models.registry import (
    RegistryAdvisories,
    RegistryCatalog,
    RegistryEngineSupport,
    RegistryUnavailableError,
    TufRegistryClient,
)
from skulk.shared.models.registry_gguf_metadata import (
    RegistryGgufMetadata,
    parse_registry_gguf_metadata,
)
from skulk.shared.types.common import ModelId
from skulk.shared.types.memory import Memory
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.store.installed_cards import (
    InstalledCardRecord,
    build_installed_card_record,
    write_installed_card,
)


def _catalog_payload() -> bytes:
    return json.dumps(
        {
            "schema_version": 2,
            "snapshot_id": "snapshot_1_test",
            "generated_at": "2026-08-08T12:00:00Z",
            "published_by": "validator@example.com",
            "note": "test",
            "card_metadata": {
                f"card_{'a' * 52}": {
                    "provenance": "foxlight",
                    "architecture": "future_architecture_v1",
                    "capability_claims": [
                        {
                            "capability_id": "text.generate",
                            "scope": "model",
                            "status": "observed",
                            "source": "upstream_structured",
                            "confidence": 1,
                            "evidence_urls": [],
                            "reviewer_model": None,
                            "input_modalities": ["text"],
                            "output_modalities": ["text"],
                            "details": {"pipeline_tag": "text-generation"},
                        }
                    ],
                    "source_links": {
                        "repository_url": "https://huggingface.co/org/multi-gguf",
                        "revision_url": "https://huggingface.co/org/multi-gguf/tree/"
                        + "b" * 40,
                        "artifact_url": "https://huggingface.co/org/multi-gguf/blob/"
                        + "b" * 40
                        + "/model-Q4_K_M.gguf",
                        "download_url": "https://huggingface.co/org/multi-gguf/resolve/"
                        + "b" * 40
                        + "/model-Q4_K_M.gguf",
                    },
                }
            },
            "cards": [
                {
                    "schema_version": 1,
                    "card_id": f"card_{'a' * 52}",
                    "alias": "org/multi-gguf@q4-k-m",
                    "model_ref": "org/multi-gguf@q4-k-m",
                    "artifact": {
                        "repository": "org/multi-gguf",
                        "revision": "b" * 40,
                        "selected_file": "model-Q4_K_M.gguf",
                        "format": "gguf",
                        "quantization": "Q4_K_M",
                    },
                    "card": {
                        "model_id": "org/multi-gguf",
                        "source_revision": "b" * 40,
                        "storage_size": {"in_bytes": 1024},
                        "n_layers": 4,
                        "hidden_size": 64,
                        "supports_tensor": False,
                        "tasks": ["TextGeneration"],
                        "gguf_file": "model-Q4_K_M.gguf",
                        "quantization": "Q4_K_M",
                        "placement": {"compatible_backends": ["llama_server"]},
                    },
                }
            ],
        }
    ).encode()


@pytest.fixture(autouse=True)
def report_every_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip warnings are logged once per process; each test must see its own."""
    monkeypatch.setattr(
        model_cards_module, "_card_floor_warnings", set[tuple[str, str]]()
    )
    monkeypatch.setattr(registry_module, "_skip_warnings", set[str]())


def _load_with_warnings(catalog: RegistryCatalog) -> tuple[list[ModelCard], list[str]]:
    from loguru import logger

    warnings: list[str] = []
    handler = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        loaded = registry_model_cards(catalog)
    finally:
        logger.remove(handler)
    return loaded, warnings


def _assert_card_skipped(
    catalog: RegistryCatalog, reason: str, kept: tuple[str, ...] = ()
) -> None:
    """The faulty card is left out with a warning naming why; the rest load."""
    loaded, warnings = _load_with_warnings(catalog)
    assert tuple(str(card.model_id) for card in loaded) == kept
    assert any("skipped" in line and re.search(reason, line) for line in warnings), (
        warnings
    )


def _advisories_payload() -> bytes:
    """Build one active signed-warning target for cache recovery tests."""

    return json.dumps(
        {
            "schema_version": 1,
            "generated_at": "2026-08-10T12:00:00Z",
            "enforcement": "warn",
            "advisories": [
                {
                    "schema_version": 1,
                    "advisory_id": "FLA-2026-0001",
                    "severity": "critical",
                    "title": "Test model warning",
                    "description": "Retain this warning during a registry outage.",
                    "affected_card_ids": (f"card_{'a' * 52}",),
                    "affected_model_aliases": (),
                    "active": True,
                    "created_at": "2026-08-10T12:00:00Z",
                    "updated_at": "2026-08-10T12:00:00Z",
                    "enforcement": "warn",
                }
            ],
        }
    ).encode()


def _engine_support_payload() -> bytes:
    """Build signed support history with one active exact-build decision."""
    base: dict[str, object] = {
        "engine": "llama_server",
        "engine_build": "llama.cpp@sha256:" + "1" * 64,
        "architecture": "future_architecture_v1",
        "artifact_format": "gguf",
        "artifact_card_id": "card_" + "a" * 52,
        "quantization": "Q4_K_M",
        "capability_id": "text.generate",
        "evidence_kind": "feature_qualification",
        "evidence_trust": "foxlight_observed",
        "source_url": "https://evidence.example/test",
        "rationale": "Qualified exact artifact and engine build.",
        "hardware_classes": list[str](),
        "recorded_by": "operator@example.com",
        "created_at": "2026-08-16T12:00:00Z",
    }
    return json.dumps(
        {
            "schema_version": 1,
            "matrix_version": 7,
            "generated_at": "2026-08-16T12:00:00Z",
            "claims": [
                {
                    **base,
                    "claim_id": "support_" + "a" * 52,
                    "status": "experimental",
                    "source_sha256": "2" * 64,
                    "supersedes_claim_id": None,
                },
                {
                    **base,
                    "claim_id": "support_" + "b" * 52,
                    "status": "supported",
                    "source_sha256": "3" * 64,
                    "supersedes_claim_id": "support_" + "a" * 52,
                },
            ],
        }
    ).encode()


def test_registry_alias_is_separate_from_artifact_repository() -> None:
    """Two quants can use distinct runtime ids while sharing one Hub repo."""
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)

    card = registry_model_cards(catalog)[0]

    assert str(card.model_id) == "org/multi-gguf@q4-k-m"
    assert str(card.artifact_repository) == "org/multi-gguf"
    assert card.gguf_file == "model-Q4_K_M.gguf"
    assert card.registry_snapshot_id == "snapshot_1_test"
    assert card.registry_provenance == "foxlight"
    assert card.registry_architecture == "future_architecture_v1"
    assert card.registry_artifact_format == "gguf"
    assert card.registry_capability_claims[0].capability_id == "text.generate"


def test_registry_v2_bundle_round_trips_to_runtime_card() -> None:
    """The signed envelope and runtime card must agree on exact bundle truth."""

    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    cards = cast("list[dict[str, object]]", payload["cards"])
    envelope = cards[0]
    envelope["schema_version"] = 2
    artifact = cast("dict[str, object]", envelope["artifact"])
    bundle = {
        "bundle_id": f"bundle_{'b' * 52}",
        "root": None,
        "files": [
            {
                "path": "model-Q4_K_M.gguf",
                "size_bytes": 1024,
                "object_id": f"sha256:{'c' * 64}",
            }
        ],
        "download_size": 1024,
        "alternate_locations": [
            {"root": "duplicate", "paths": ["duplicate/model-Q4_K_M.gguf"]}
        ],
    }
    artifact["bundle"] = bundle
    card_payload = cast("dict[str, object]", envelope["card"])
    card_payload["artifact_bundle"] = {
        key: value for key, value in bundle.items() if key != "alternate_locations"
    }

    card = registry_model_cards(RegistryCatalog.model_validate(payload, strict=False))[
        0
    ]

    assert card.artifact_bundle is not None
    assert card.artifact_bundle.bundle_id == f"bundle_{'b' * 52}"
    assert card.artifact_bundle.files[0].path == "model-Q4_K_M.gguf"


def _with_second_card(
    payload: dict[str, object], card_id: str, alias: str, **card_fields: object
) -> dict[str, object]:
    """Copy the fixture's card into a second envelope and metadata entry."""
    cards = cast("list[dict[str, object]]", payload["cards"])
    metadata = cast("dict[str, object]", payload["card_metadata"])
    second = cast("dict[str, object]", json.loads(json.dumps(cards[0])))
    second["card_id"] = card_id
    second["alias"] = alias
    second["model_ref"] = alias
    second_card = cast("dict[str, object]", second["card"])
    second_card["model_id"] = alias
    second_card.update(card_fields)
    cards.append(second)
    metadata[card_id] = cast(
        "dict[str, object]", json.loads(json.dumps(metadata[f"card_{'a' * 52}"]))
    )
    return payload


def test_registry_skips_a_card_whose_vocabulary_this_build_lacks() -> None:
    """A card with a section or task this build does not know is skipped.

    The registry publishes new card classes ahead of the Skulk builds that
    read them; one such card must not take the whole signed catalog away
    from an older node. A malformed card is skipped too, never the catalog."""
    from loguru import logger

    payload = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'z' * 52}",
        "org/future-modality",
        holograms={"modes": ["t2h"]},
        tasks=["TextToHologram"],
    )
    warnings: list[str] = []
    handler = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        loaded = registry_model_cards(
            RegistryCatalog.model_validate(payload, strict=False)
        )
    finally:
        logger.remove(handler)
    assert [str(card.model_id) for card in loaded] == ["org/multi-gguf@q4-k-m"]
    assert any(
        "card_" + "z" * 52 in line and "holograms" in line and "tasks" in line
        for line in warnings
    )
    malformed = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'y' * 52}",
        "org/malformed",
        n_layers="not-an-integer",
    )
    _assert_card_skipped(
        RegistryCatalog.model_validate(malformed, strict=False),
        "n_layers",
        kept=("org/multi-gguf@q4-k-m",),
    )
    # A task of the wrong shape is malformed, not a newer vocabulary.
    wrong_shape = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'x' * 52}",
        "org/wrong-shape",
        tasks=[123],
    )
    _assert_card_skipped(
        RegistryCatalog.model_validate(wrong_shape, strict=False),
        "tasks",
        kept=("org/multi-gguf@q4-k-m",),
    )


def test_registry_skips_a_card_this_release_is_too_old_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A signed card whose min_skulk_version is above this build is skipped.

    Like unknown vocabulary, it must not take the rest of the signed catalog
    away; a card whose floor this build meets loads as usual."""
    from loguru import logger

    def this_release() -> str:
        return "2.0.3"

    monkeypatch.setattr(model_cards_module, "get_skulk_version", this_release)
    monkeypatch.setattr(
        model_cards_module, "_card_floor_warnings", set[tuple[str, str]]()
    )
    payload = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'w' * 52}",
        "org/needs-newer",
        min_skulk_version="9.0",
    )
    payload = _with_second_card(
        payload,
        f"card_{'v' * 52}",
        "org/needs-this-release",
        min_skulk_version="2.0.3",
    )
    warnings: list[str] = []
    handler = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        loaded = registry_model_cards(
            RegistryCatalog.model_validate(payload, strict=False)
        )
    finally:
        logger.remove(handler)
    assert sorted(str(card.model_id) for card in loaded) == [
        "org/multi-gguf@q4-k-m",
        "org/needs-this-release",
    ]
    assert any(
        "card_" + "w" * 52 in line and "requires Skulk 9.0 or newer" in line
        for line in warnings
    )


def test_installed_card_this_release_is_too_old_for_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An installed record needing a newer release is neither cached nor served."""

    def this_release() -> str:
        return "2.0.3"

    monkeypatch.setattr(model_cards_module, "get_skulk_version", this_release)
    monkeypatch.setattr(
        model_cards_module, "_card_floor_warnings", set[tuple[str, str]]()
    )
    served = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    floored = served.model_copy(update={"min_skulk_version": "9.0"})
    artifact = tmp_path / served.model_id.normalize()
    artifact.mkdir()
    (artifact / "model-Q4_K_M.gguf").write_bytes(b"weights")
    for name in (
        "_card_cache",
        "_installed_card_cache",
        "_installed_current_registry_ids",
        "_installed_card_mutation_versions",
    ):
        monkeypatch.setattr(model_cards_module, name, {})

    model_cards_module._apply_installed_card_snapshot(
        [build_installed_card_record(artifact, floored)], 0
    )
    assert model_cards_module.get_installed_card_record(served.model_id) is None
    assert model_cards_module.get_card(served.model_id) is None

    # The same record without a floor is served, so the skip above is the floor.
    model_cards_module._apply_installed_card_snapshot(
        [build_installed_card_record(artifact, served)], 0
    )
    assert model_cards_module.get_card(served.model_id) == served


def test_registry_checks_bundle_agreement_before_skipping_unknown_vocabulary() -> None:
    """A card this build cannot read still cannot carry a mismatched bundle."""
    payload = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'w' * 52}",
        "org/future-modality",
        holograms={"modes": ["t2h"]},
    )
    cards = cast("list[dict[str, object]]", payload["cards"])
    second = cards[1]
    second["schema_version"] = 2
    artifact = cast("dict[str, object]", second["artifact"])
    artifact["bundle"] = {
        "bundle_id": f"bundle_{'b' * 52}",
        "root": None,
        "files": [{"path": "model-Q4_K_M.gguf", "size_bytes": 1024}],
        "download_size": 1024,
    }
    second_card = cast("dict[str, object]", second["card"])
    second_card["artifact_bundle"] = {
        "bundle_id": f"bundle_{'d' * 52}",
        "root": None,
        "files": [{"path": "model-Q4_K_M.gguf", "size_bytes": 1024}],
        "download_size": 1024,
    }
    _assert_card_skipped(
        RegistryCatalog.model_validate(payload, strict=False),
        "bundle disagrees",
        kept=("org/multi-gguf@q4-k-m",),
    )


def test_registry_v2_skips_card_envelope_bundle_disagreement() -> None:
    """A signed envelope cannot select different bytes from the runtime card."""

    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    cards = cast("list[dict[str, object]]", payload["cards"])
    envelope = cards[0]
    envelope["schema_version"] = 2
    artifact = cast("dict[str, object]", envelope["artifact"])
    artifact["bundle"] = {
        "bundle_id": f"bundle_{'b' * 52}",
        "root": None,
        "files": [{"path": "model-Q4_K_M.gguf", "size_bytes": 1024}],
        "download_size": 1024,
    }
    card_payload = cast("dict[str, object]", envelope["card"])
    card_payload["artifact_bundle"] = {
        "bundle_id": f"bundle_{'d' * 52}",
        "root": None,
        "files": [{"path": "model-Q4_K_M.gguf", "size_bytes": 1024}],
        "download_size": 1024,
    }
    catalog = RegistryCatalog.model_validate(payload, strict=False)

    _assert_card_skipped(catalog, "bundle disagrees")


def test_signed_support_expands_only_exact_node_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A positive active claim adds a backend without rewriting card identity."""
    card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    support = RegistryEngineSupport.model_validate_json(
        _engine_support_payload(), strict=False
    )
    monkeypatch.setattr(
        model_cards_module, "_registry_engine_support", support.active_claims()
    )

    exact = registry_supported_backends_for_node(
        card,
        node_backends=frozenset({"llama_server", "llama_server-vulkan"}),
        engine_builds={
            "llama_server": "llama.cpp@sha256:" + "1" * 64,
            "llama_server-vulkan": "llama.cpp@sha256:" + "1" * 64,
        },
        hardware_classes=frozenset({"amd"}),
    )
    stale = registry_supported_backends_for_node(
        card,
        node_backends=frozenset({"llama_server-vulkan"}),
        engine_builds={"llama_server-vulkan": "llama.cpp@sha256:" + "9" * 64},
        hardware_classes=frozenset({"amd"}),
    )

    assert exact == frozenset({"llama_server", "llama_server-vulkan"})
    assert stale == frozenset()


def test_runner_process_restores_signed_support_from_verified_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unstamped child fallback recovers support not inherited from its parent."""
    card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    support = RegistryEngineSupport.model_validate_json(
        _engine_support_payload(), strict=False
    )
    monkeypatch.setattr(model_cards_module, "_registry_engine_support", ())
    monkeypatch.setattr(
        model_cards_module._registry_client,
        "load_cached_engine_support",
        lambda: support,
    )

    assert load_cached_registry_engine_support() is True
    assert registry_supported_backends_for_node(
        card,
        node_backends=frozenset({"llama_server-vulkan"}),
        engine_builds={"llama_server-vulkan": "llama.cpp@sha256:" + "1" * 64},
        hardware_classes=frozenset({"amd"}),
    ) == frozenset({"llama_server-vulkan"})


def test_signed_support_requires_positive_complete_artifact_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact qualification needs positive evidence for every artifact capability."""
    card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    support = RegistryEngineSupport.model_validate_json(
        _engine_support_payload(), strict=False
    )
    monkeypatch.setattr(
        model_cards_module, "_registry_engine_support", support.active_claims()
    )
    other_artifact = card.model_copy(update={"registry_card_id": "card_" + "c" * 52})
    incomplete_claims = card.registry_capability_claims + (
        card.registry_capability_claims[0].model_copy(
            update={"scope": "artifact", "status": "incomplete"}
        ),
    )
    incomplete_artifact = card.model_copy(
        update={"registry_capability_claims": incomplete_claims}
    )
    unknown_artifact = card.model_copy(
        update={
            "registry_capability_claims": (
                card.registry_capability_claims[0].model_copy(
                    update={"status": "unknown"}
                ),
            )
        }
    )
    second_capability = card.registry_capability_claims[0].model_copy(
        update={"capability_id": "vision.generate"}
    )
    multi_capability_artifact = card.model_copy(
        update={
            "registry_capability_claims": (
                *card.registry_capability_claims,
                second_capability,
            )
        }
    )

    assert (
        registry_supported_backends_for_node(
            other_artifact,
            node_backends=frozenset({"llama_server-vulkan"}),
            engine_builds={"llama_server-vulkan": "llama.cpp@sha256:" + "1" * 64},
            hardware_classes=frozenset({"amd"}),
        )
        == frozenset()
    )
    assert (
        registry_supported_backends_for_node(
            incomplete_artifact,
            node_backends=frozenset({"llama_server-vulkan"}),
            engine_builds={"llama_server-vulkan": "llama.cpp@sha256:" + "1" * 64},
            hardware_classes=frozenset({"amd"}),
        )
        == frozenset()
    )
    assert (
        registry_supported_backends_for_node(
            unknown_artifact,
            node_backends=frozenset({"llama_server-vulkan"}),
            engine_builds={"llama_server-vulkan": "llama.cpp@sha256:" + "1" * 64},
            hardware_classes=frozenset({"amd"}),
        )
        == frozenset()
    )
    assert (
        registry_supported_backends_for_node(
            multi_capability_artifact,
            node_backends=frozenset({"llama_server-vulkan"}),
            engine_builds={"llama_server-vulkan": "llama.cpp@sha256:" + "1" * 64},
            hardware_classes=frozenset({"amd"}),
        )
        == frozenset()
    )

    complete_support = support.claims[0].model_copy(
        update={
            "claim_id": "support_" + "d" * 52,
            "capability_id": "vision.generate",
            "status": "supported",
        }
    )
    monkeypatch.setattr(
        model_cards_module,
        "_registry_engine_support",
        (*support.active_claims(), complete_support),
    )
    assert registry_supported_backends_for_node(
        multi_capability_artifact,
        node_backends=frozenset({"llama_server-vulkan"}),
        engine_builds={"llama_server-vulkan": "llama.cpp@sha256:" + "1" * 64},
        hardware_classes=frozenset({"amd"}),
    ) == frozenset({"llama_server-vulkan"})


@pytest.mark.asyncio
async def test_registry_refresh_swaps_engine_support_after_verified_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent placement retains the prior support projection during refresh."""
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    refreshed_support = RegistryEngineSupport.model_validate_json(
        _engine_support_payload(), strict=False
    )
    prior_support = refreshed_support.claims[0].model_copy(
        update={"engine_build": "llama.cpp@sha256:" + "0" * 64}
    )
    prior_card = registry_model_cards(catalog)[0]
    load_started = threading.Event()
    allow_load = threading.Event()

    class BlockingClient:
        def load_catalog(self, _catalog_validator: object = None) -> RegistryCatalog:
            load_started.set()
            if not allow_load.wait(timeout=5):
                raise TimeoutError("test did not release catalog load")
            return catalog

        def load_advisories(self) -> RegistryAdvisories:
            return RegistryAdvisories.model_validate_json(
                _advisories_payload(), strict=False
            )

        def load_engine_support(self) -> RegistryEngineSupport:
            return refreshed_support

    original_support = model_cards_module._registry_engine_support
    original_current_cards = dict(model_cards_module._registry_current_cards)
    original_card_cache = dict(model_cards_module._card_cache)
    model_cards_module._registry_engine_support = (prior_support,)
    model_cards_module._registry_current_cards.clear()
    model_cards_module._registry_current_cards[prior_card.model_id] = prior_card
    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: True)
    monkeypatch.setattr(model_cards_module, "_registry_client", BlockingClient())
    refresh = asyncio.create_task(model_cards_module._load_cards_from_registry())
    try:
        assert await asyncio.to_thread(load_started.wait, 2)
        assert model_cards_module._registry_engine_support == (prior_support,)
        assert (
            model_cards_module._registry_current_cards[prior_card.model_id]
            == prior_card
        )
        allow_load.set()
        assert await refresh
        assert model_cards_module._registry_engine_support == (
            refreshed_support.active_claims()
        )
    finally:
        allow_load.set()
        if not refresh.done():
            await refresh
        model_cards_module._registry_engine_support = original_support
        model_cards_module._registry_current_cards.clear()
        model_cards_module._registry_current_cards.update(original_current_cards)
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_card_cache)


def test_engine_support_rejects_cross_key_supersession() -> None:
    """A signed target cannot hide one compatibility key with another."""
    payload = cast("dict[str, object]", json.loads(_engine_support_payload()))
    claims = cast("list[dict[str, object]]", payload["claims"])
    claims[1]["architecture"] = "different_architecture"

    with pytest.raises(ValueError, match="supersedes a different key"):
        RegistryEngineSupport.model_validate(payload, strict=False)


def test_engine_support_rejects_supersession_cycles() -> None:
    """A signed replacement history cannot erase every active decision."""
    payload = cast("dict[str, object]", json.loads(_engine_support_payload()))
    claims = cast("list[dict[str, object]]", payload["claims"])
    claims[0]["supersedes_claim_id"] = claims[1]["claim_id"]

    with pytest.raises(ValueError, match="supersession cycle"):
        RegistryEngineSupport.model_validate(payload, strict=False)


@pytest.mark.parametrize("location", ["catalog", "card"])
def test_registry_rejects_unknown_schema_versions(location: str) -> None:
    """A client never interprets a future signed schema with v1 semantics."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    if location == "catalog":
        payload["schema_version"] = 3
    else:
        cards = cast("list[dict[str, object]]", payload["cards"])
        cards[0]["schema_version"] = 2

    with pytest.raises(ValueError, match="schema_version"):
        RegistryCatalog.model_validate(payload, strict=False)


@pytest.mark.parametrize("alias", [".", "..", "org/..", "../model", "org\\model"])
def test_registry_rejects_path_like_aliases(alias: str) -> None:
    """Signed aliases can never address a staging root or its parent."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    cards = cast("list[dict[str, object]]", payload["cards"])
    cards[0]["alias"] = alias

    with pytest.raises(ValueError, match="safe repository identifier"):
        RegistryCatalog.model_validate(payload, strict=False)


def test_registry_forces_signed_cards_to_non_custom() -> None:
    """Signed payload content cannot acquire local override semantics."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    cards = cast("list[dict[str, object]]", payload["cards"])
    card_payload = cast("dict[str, object]", cards[0]["card"])
    card_payload["is_custom"] = True
    catalog = RegistryCatalog.model_validate(payload, strict=False)

    assert not registry_model_cards(catalog)[0].is_custom


def test_registry_skips_envelope_card_quantization_mismatch() -> None:
    """Support evidence cannot join a card to a different artifact quantization."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    cards = cast("list[dict[str, object]]", payload["cards"])
    artifact = cast("dict[str, object]", cards[0]["artifact"])
    artifact["quantization"] = "Q8_0"
    catalog = RegistryCatalog.model_validate(payload, strict=False)

    _assert_card_skipped(catalog, "envelope quantization disagrees")


def test_registry_skips_unpinned_separate_processor_repository() -> None:
    """A signed card cannot approve code that remains mutable upstream."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    cards = cast("list[dict[str, object]]", payload["cards"])
    card_payload = cast("dict[str, object]", cards[0]["card"])
    card_payload["vision"] = {
        "model_type": "test_vlm",
        "processor_repo": "org/processor",
    }
    catalog = RegistryCatalog.model_validate(payload, strict=False)

    _assert_card_skipped(catalog, "processor_revision")


@pytest.mark.parametrize(
    ("section", "expected_field"),
    [
        (
            {"vision": {"model_type": "vlm", "weights_repo": "org/vision"}},
            "vision.weights_repo",
        ),
        (
            {"runtime": {"mtp_heads": True, "mtp_sidecar_repo": "org/mtp"}},
            "runtime.mtp_sidecar_repo",
        ),
        (
            {"runtime": {"assistant_model_repo": "org/assistant"}},
            "runtime.assistant_model_repo",
        ),
        (
            {
                "runtime": {
                    "served_spec_draft_repo": "org/draft",
                    "served_spec_draft_file": "draft.gguf",
                }
            },
            "runtime.served_spec_draft_repo",
        ),
        (
            {
                "runtime": {
                    "vllm_spec_method": "dflash",
                    "vllm_spec_draft_repo": "org/dflash",
                }
            },
            "runtime.vllm_spec_draft_repo",
        ),
    ],
)
def test_registry_skips_unpinned_separate_companion_repository(
    section: dict[str, object], expected_field: str
) -> None:
    """Every companion source participates in signed artifact identity."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    cards = cast("list[dict[str, object]]", payload["cards"])
    card_payload = cast("dict[str, object]", cards[0]["card"])
    card_payload.update(section)
    catalog = RegistryCatalog.model_validate(payload, strict=False)

    _assert_card_skipped(catalog, re.escape(expected_field))


def test_registry_skips_a_card_without_provenance() -> None:
    """A published card without its signed provenance record is left out."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    payload["card_metadata"] = {}
    catalog = RegistryCatalog.model_validate(payload, strict=False)

    _assert_card_skipped(catalog, "no provenance")


@pytest.mark.asyncio
async def test_air_gap_restart_loads_installed_card_without_registry_lkg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete installed bytes remain usable after registry cache expiry."""
    card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    artifact = tmp_path / card.model_id.normalize()
    artifact.mkdir()
    (artifact / "model-Q4_K_M.gguf").write_bytes(b"weights")
    (artifact / ".skulk-source-revision").write_text(f"{card.source_revision}\n")
    write_installed_card(
        artifact,
        build_installed_card_record(artifact, card),
    )

    async def _registry_unavailable() -> bool:
        return False

    async def _no_cards(_path: object, *, is_custom: bool) -> None:
        del is_custom

    original_cache = dict(model_cards_module._card_cache)
    original_installed = dict(model_cards_module._installed_card_cache)
    model_cards_module._card_cache.clear()
    monkeypatch.setattr(constants_module, "SKULK_MODELS_DIR", tmp_path)
    monkeypatch.setattr(constants_module, "SKULK_MODELS_PATH", None)
    monkeypatch.setattr(
        model_cards_module, "_load_cards_from_registry", _registry_unavailable
    )
    monkeypatch.setattr(model_cards_module, "_load_cards_from_dir", _no_cards)
    try:
        await model_cards_module._refresh_card_cache()
        assert model_cards_module.get_card(card.model_id) == card
        installed = model_cards_module.get_installed_card_record(card.model_id)
        assert installed is not None
        assert installed.installed_identity == card.registry_card_id
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(original_installed)


def test_completed_stage_converges_installed_cache_without_registry_refresh(
    tmp_path: Path,
) -> None:
    """Offline model metadata changes immediately after durable staging."""

    card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    artifact = tmp_path / card.model_id.normalize()
    artifact.mkdir()
    (artifact / "model-Q4_K_M.gguf").write_bytes(b"weights")
    (artifact / ".skulk-source-revision").write_text(f"{card.source_revision}\n")
    record = build_installed_card_record(artifact, card)

    original_cache = dict(model_cards_module._card_cache)
    original_installed = dict(model_cards_module._installed_card_cache)
    original_installed_current = dict(
        model_cards_module._installed_current_registry_ids
    )
    model_cards_module._card_cache.clear()
    model_cards_module._installed_card_cache.clear()
    model_cards_module._installed_current_registry_ids.clear()
    try:
        model_cards_module.register_installed_card_record(record)

        assert model_cards_module.get_installed_card_record(card.model_id) == record
        assert model_cards_module.get_card(card.model_id) == card
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(original_installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(
            original_installed_current
        )


@pytest.mark.asyncio
async def test_installed_snapshot_preserves_registration_after_scan_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale background scan cannot erase a newly completed installation."""

    card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    artifact = tmp_path / card.model_id.normalize()
    artifact.mkdir()
    (artifact / "model-Q4_K_M.gguf").write_bytes(b"weights")
    record = build_installed_card_record(artifact, card)
    original_cache = dict(model_cards_module._card_cache)
    original_installed = dict(model_cards_module._installed_card_cache)
    original_installed_current = dict(
        model_cards_module._installed_current_registry_ids
    )
    scan_started = asyncio.Event()
    release_scan = threading.Event()
    loop = asyncio.get_running_loop()

    def stale_scan() -> list[InstalledCardRecord]:
        loop.call_soon_threadsafe(scan_started.set)
        release_scan.wait(timeout=5)
        return []

    monkeypatch.setattr(model_cards_module, "_discover_installed_cards", stale_scan)
    model_cards_module._card_cache.clear()
    model_cards_module._installed_card_cache.clear()
    model_cards_module._installed_current_registry_ids.clear()
    try:
        refresh = asyncio.create_task(model_cards_module._refresh_installed_cards())
        await scan_started.wait()
        model_cards_module.register_installed_card_record(record)
        release_scan.set()
        await refresh

        assert model_cards_module.get_installed_card_record(card.model_id) == record
        assert model_cards_module.get_card(card.model_id) == card
    finally:
        release_scan.set()
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(original_installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(
            original_installed_current
        )


def test_artifact_eviction_unregisters_installed_generation(tmp_path: Path) -> None:
    """Deleted local bytes stop being active installed truth immediately."""

    card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    artifact = tmp_path / card.model_id.normalize()
    artifact.mkdir()
    (artifact / "model-Q4_K_M.gguf").write_bytes(b"weights")
    record = build_installed_card_record(artifact, card)

    original_cache = dict(model_cards_module._card_cache)
    original_installed = dict(model_cards_module._installed_card_cache)
    original_installed_current = dict(
        model_cards_module._installed_current_registry_ids
    )
    original_dirty = model_cards_module._card_cache_dirty
    model_cards_module._card_cache.clear()
    model_cards_module._installed_card_cache.clear()
    model_cards_module._installed_current_registry_ids.clear()
    try:
        model_cards_module.register_installed_card_record(record)
        model_cards_module.unregister_installed_card_record(card.model_id)

        assert model_cards_module.get_installed_card_record(card.model_id) is None
        assert model_cards_module.get_card(card.model_id) is None
        assert model_cards_module._card_cache_dirty
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(original_installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(
            original_installed_current
        )
        model_cards_module._card_cache_dirty = original_dirty


def test_client_uses_hash_bound_last_known_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verified catalog survives an outage but not local byte tampering."""
    payload_path = tmp_path / "downloaded.json"
    payload_path.write_bytes(_catalog_payload())
    embedded_root = tmp_path / "embedded-root.json"
    embedded_root.write_text("{}")
    cached_root = tmp_path / "cache/metadata/root.json"
    cached_root.parent.mkdir(parents=True)
    cached_root.write_text('{"attacker":"preseeded"}')
    observed_trusted_roots: list[bytes] = []

    class WorkingUpdater:
        def __init__(self, **kwargs: object) -> None:
            observed_trusted_roots.append(cast("bytes", kwargs["bootstrap"]))

        def refresh(self) -> None:
            pass

        def get_targetinfo(self, target_path: str) -> object | None:
            return object() if target_path == "v1/catalog.json" else None

        def download_target(self, _: object) -> str:
            return str(payload_path)

    monkeypatch.setattr(registry_module, "Updater", WorkingUpdater)
    client = TufRegistryClient(
        base_url="https://registry.example/",
        cache_dir=tmp_path / "cache",
        embedded_root=embedded_root,
        timeout_seconds=1,
        max_stale_days=30,
    )
    assert client.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"
    assert observed_trusted_roots == [embedded_root.read_bytes()]

    malformed_payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    malformed_cards = cast("list[dict[str, object]]", malformed_payload["cards"])
    malformed_card = cast("dict[str, object]", malformed_cards[0]["card"])
    malformed_card["n_layers"] = "not-an-integer"
    malformed_payload["snapshot_id"] = "snapshot_2_unreadable"
    payload_path.write_text(json.dumps(malformed_payload))
    # Every card in the new snapshot is unreadable, so the working catalog
    # stays rather than being replaced by an empty one.
    assert client.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"
    assert (tmp_path / "cache/last-known-good-catalog.json").read_bytes() == (
        _catalog_payload()
    )

    class FailingUpdater(WorkingUpdater):
        def refresh(self) -> None:
            raise OSError("offline")

    monkeypatch.setattr(registry_module, "Updater", FailingUpdater)
    assert client.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"

    (tmp_path / "cache/last-known-good-catalog.json").write_bytes(b"tampered")
    with pytest.raises(RegistryUnavailableError):
        client.load_catalog()


def test_cached_catalog_outlives_the_freshness_window_for_association(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An offline node reads its last verified catalog however old it is.

    The freshness window still refuses the stale catalog for listing and
    download; only the association path reads it without the limit, and
    tampered bytes are refused either way.
    """
    payload_path = tmp_path / "downloaded.json"
    payload_path.write_bytes(_catalog_payload())
    embedded_root = tmp_path / "embedded-root.json"
    embedded_root.write_text("{}")

    class WorkingUpdater:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def refresh(self) -> None:
            pass

        def get_targetinfo(self, target_path: str) -> object | None:
            return object() if target_path == "v1/catalog.json" else None

        def download_target(self, _: object) -> str:
            return str(payload_path)

    monkeypatch.setattr(registry_module, "Updater", WorkingUpdater)
    client = TufRegistryClient(
        base_url="https://registry.example/",
        cache_dir=tmp_path / "cache",
        embedded_root=embedded_root,
        timeout_seconds=1,
        max_stale_days=30,
    )
    assert client.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"

    # Six months offline: the records say the bytes were verified long ago.
    # Every refresh writes the auxiliary GGUF record beside the catalog's, so
    # it ages with it and must not expire the association path either.
    for name in ("last-known-good.json", "last-known-good-gguf-record.json"):
        record_path = tmp_path / "cache" / name
        record = cast("dict[str, object]", json.loads(record_path.read_text()))
        record["verified_at"] = "2026-03-01T00:00:00Z"
        record_path.write_text(json.dumps(record))

    class FailingUpdater(WorkingUpdater):
        def refresh(self) -> None:
            raise OSError("offline")

    monkeypatch.setattr(registry_module, "Updater", FailingUpdater)
    with pytest.raises(RegistryUnavailableError):
        client.load_catalog(registry_model_cards)
    assert (
        client.load_cached_catalog(registry_model_cards).snapshot_id
        == "snapshot_1_test"
    )

    (tmp_path / "cache/last-known-good-catalog.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        client.load_cached_catalog(registry_model_cards)


def test_client_uses_hash_bound_last_known_good_advisories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verified warnings survive restart outages but not cache tampering."""

    payload_path = tmp_path / "advisories.json"
    payload_path.write_bytes(_advisories_payload())
    embedded_root = tmp_path / "embedded-root.json"
    embedded_root.write_text("{}")

    class WorkingUpdater:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def refresh(self) -> None:
            pass

        def get_targetinfo(self, target_path: str) -> object:
            assert target_path == "v1/advisories.json"
            return object()

        def download_target(self, _target: object) -> str:
            return str(payload_path)

    monkeypatch.setattr(registry_module, "Updater", WorkingUpdater)
    client = TufRegistryClient(
        base_url="https://registry.example/",
        cache_dir=tmp_path / "cache",
        embedded_root=embedded_root,
        timeout_seconds=1,
        max_stale_days=30,
    )
    assert client.load_advisories().advisories[0].advisory_id == "FLA-2026-0001"

    class FailingUpdater(WorkingUpdater):
        def refresh(self) -> None:
            raise OSError("offline")

    monkeypatch.setattr(registry_module, "Updater", FailingUpdater)
    assert client.load_advisories().advisories[0].severity == "critical"

    (tmp_path / "cache/last-known-good-advisories.json").write_bytes(b"tampered")
    with pytest.raises(RegistryUnavailableError):
        client.load_advisories()


def test_client_retains_hash_bound_engine_support_for_offline_clusters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verified support survives offline indefinitely but cache tampering fails."""
    payload_path = tmp_path / "engine-support.json"
    payload_path.write_bytes(_engine_support_payload())
    embedded_root = tmp_path / "embedded-root.json"
    embedded_root.write_text("{}")

    class WorkingUpdater:
        def __init__(self, **kwargs: object) -> None:
            self.metadata_dir = Path(cast("str", kwargs["metadata_dir"]))

        def refresh(self) -> None:
            self.metadata_dir.mkdir(parents=True, exist_ok=True)
            (self.metadata_dir / "targets.json").write_text(
                json.dumps(
                    {
                        "signatures": [],
                        "signed": {
                            "_type": "targets",
                            "spec_version": "1.0.31",
                            "version": 7,
                            "expires": "2030-01-01T00:00:00Z",
                            "targets": {},
                        },
                    }
                )
            )

        def get_targetinfo(self, target_path: str) -> object:
            assert target_path == "v1/engine-support.json"
            return object()

        def download_target(self, _target: object) -> str:
            return str(payload_path)

    monkeypatch.setattr(registry_module, "Updater", WorkingUpdater)
    client = TufRegistryClient(
        base_url="https://registry.example/",
        cache_dir=tmp_path / "cache",
        embedded_root=embedded_root,
        timeout_seconds=1,
        max_stale_days=0,
    )
    assert client.load_engine_support().matrix_version == 7
    assert client.load_cached_engine_support().active_claims()[0].status == "supported"

    (tmp_path / "cache/last-known-good-engine-support.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        client.load_cached_engine_support()


def test_embedded_roots_match_release_resources() -> None:
    """Package and frozen-app trust anchors cannot drift independently."""
    resources = Path(__file__).parents[5] / "resources/model_registry"
    assert (
        registry_module.EMBEDDED_REGISTRY_ROOT.read_bytes()
        == (resources / "root.json").read_bytes()
    )
    assert (
        registry_module.REGISTRY_PROOF_ANCHOR.read_bytes()
        == (resources / "1.root.json").read_bytes()
    )


def test_shipped_root_history_is_a_consecutive_signed_chain() -> None:
    """Every shipped root is signed by its predecessor and itself; the newest starts refreshes."""
    from tuf.api.metadata import (
        Metadata,
        Root,  # pyright: ignore[reportPrivateImportUsage]
    )

    history = [
        Metadata[Root].from_bytes(path.read_bytes())
        for path in registry_module.EMBEDDED_REGISTRY_ROOT_HISTORY
    ]
    assert [item.signed.version for item in history] == list(range(1, len(history) + 1))
    for previous, successor in zip(history, history[1:], strict=False):
        previous.signed.verify_delegate(
            "root", successor.signed_bytes, successor.signatures
        )
        successor.signed.verify_delegate(
            "root", successor.signed_bytes, successor.signatures
        )
    assert (
        registry_module.EMBEDDED_REGISTRY_ROOT_HISTORY[-1]
        is registry_module.EMBEDDED_REGISTRY_ROOT
    )
    assert (
        registry_module.EMBEDDED_REGISTRY_ROOT_HISTORY[0]
        is registry_module.REGISTRY_PROOF_ANCHOR
    )
    assert sorted(registry_module.shipped_registry_roots()) == list(
        range(1, len(history) + 1)
    )


def test_a_root_chain_cannot_substitute_a_shipped_root() -> None:
    """A retired root key's alternative successor is refused; newer roots pass."""
    shipped = registry_module.shipped_registry_roots()
    newest = max(shipped)
    registry_module.check_root_chain_against_shipped(shipped.values())
    document = cast(dict[str, dict[str, object]], json.loads(shipped[newest]))
    document["signed"]["expires"] = "2099-01-01T00:00:00Z"
    forged = json.dumps(document).encode()
    with pytest.raises(ValueError, match="differs from the root this release ships"):
        registry_module.check_root_chain_against_shipped((forged,))
    document["signed"]["version"] = newest + 1
    registry_module.check_root_chain_against_shipped((json.dumps(document).encode(),))
    with pytest.raises(ValueError, match="integer version"):
        registry_module.check_root_chain_against_shipped((b'{"signed": {}}',))


@pytest.mark.asyncio
async def test_failed_refresh_removes_previous_registry_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An expired in-memory catalog cannot outlive the configured LKG bound."""
    registry_card = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    bundled_card = registry_card.model_copy(
        update={
            "model_id": ModelId("org/bundled"),
            "source_repository": None,
            "registry_card_id": None,
            "registry_snapshot_id": None,
        }
    )

    class FailingClient:
        def load_catalog(self, _catalog_validator: object = None) -> RegistryCatalog:
            raise OSError("registry offline and LKG expired")

    original_cache = dict(model_cards_module._card_cache)
    model_cards_module._card_cache.clear()
    model_cards_module._card_cache[registry_card.model_id] = registry_card
    model_cards_module._card_cache[bundled_card.model_id] = bundled_card
    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: True)
    monkeypatch.setattr(model_cards_module, "_registry_client", FailingClient())
    try:
        await model_cards_module._load_cards_from_registry()
        assert registry_card.model_id not in model_cards_module._card_cache
        assert model_cards_module._card_cache[bundled_card.model_id] == bundled_card
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)


@pytest.mark.asyncio
async def test_successful_refresh_excludes_unlisted_bundled_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A signed snapshot can revoke a card that the distribution once bundled."""
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    registry_card = registry_model_cards(catalog)[0]
    bundled_card = registry_card.model_copy(
        update={
            "model_id": ModelId("org/revoked-bundled"),
            "source_repository": None,
            "registry_card_id": None,
            "registry_snapshot_id": None,
            "registry_provenance": None,
        }
    )
    custom_card = bundled_card.model_copy(
        update={"model_id": ModelId("org/custom"), "is_custom": True}
    )

    class WorkingClient:
        def load_catalog(self, _catalog_validator: object = None) -> RegistryCatalog:
            return catalog

    original_cache = dict(model_cards_module._card_cache)
    model_cards_module._card_cache.clear()
    model_cards_module._card_cache[bundled_card.model_id] = bundled_card
    model_cards_module._card_cache[custom_card.model_id] = custom_card
    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: True)
    monkeypatch.setattr(model_cards_module, "_registry_client", WorkingClient())
    try:
        assert await model_cards_module._load_cards_from_registry()
        assert bundled_card.model_id not in model_cards_module._card_cache
        assert model_cards_module._card_cache[registry_card.model_id] == registry_card
        assert model_cards_module._card_cache[custom_card.model_id] == custom_card
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)


@pytest.mark.asyncio
async def test_current_custom_file_supersedes_retained_custom_sidecar(
    tmp_path: Path,
) -> None:
    """Operator edits remain authoritative after installed-card recovery."""

    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    base = registry_model_cards(catalog)[0].model_copy(
        update={
            "registry_card_id": None,
            "registry_snapshot_id": None,
            "registry_provenance": None,
            "is_custom": True,
        }
    )
    retained = base.model_copy(update={"hidden_size": 64})
    edited = base.model_copy(update={"hidden_size": 128})
    custom_directory = AsyncPath(tmp_path)
    await edited.save(custom_directory / "edited.toml")

    original_cache = dict(model_cards_module._card_cache)
    model_cards_module._card_cache.clear()
    model_cards_module._card_cache[retained.model_id] = retained
    try:
        await model_cards_module._load_cards_from_dir(
            custom_directory,
            is_custom=True,
        )

        selected = model_cards_module._card_cache[retained.model_id]
        assert selected.hidden_size == 128
        assert selected.is_custom
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)


@pytest.mark.asyncio
async def test_complete_catalog_is_available_without_image_ui_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Store authority can resolve signed image cards on a non-image host."""
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    text_card = registry_model_cards(catalog)[0]
    image_card = text_card.model_copy(
        update={
            "model_id": ModelId("org/image"),
            "tasks": [model_cards_module.ModelTask.TextToImage],
        }
    )
    original_cache = dict(model_cards_module._card_cache)
    model_cards_module._card_cache.clear()
    model_cards_module._card_cache[text_card.model_id] = text_card
    model_cards_module._card_cache[image_card.model_id] = image_card
    monkeypatch.setattr(model_cards_module, "SKULK_ENABLE_IMAGE_MODELS", False)
    monkeypatch.setattr(model_cards_module, "_last_registry_refresh", 100.0)
    monkeypatch.setattr(model_cards_module.time, "monotonic", lambda: 101.0)
    try:
        assert await model_cards_module.get_all_model_cards() == [
            text_card,
            image_card,
        ]
        assert await model_cards_module.get_model_cards() == [text_card]
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)


@pytest.mark.asyncio
async def test_registry_refresh_helper_throttles_repeated_cache_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown model requests cannot refresh TUF more than once per interval."""
    refreshes = 0

    async def refresh() -> None:
        nonlocal refreshes
        refreshes += 1
        monkeypatch.setattr(model_cards_module, "_last_registry_refresh", 100.0)

    original_cache = dict(model_cards_module._card_cache)
    model_cards_module._card_cache.clear()
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    card = registry_model_cards(catalog)[0]
    model_cards_module._card_cache[card.model_id] = card
    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: True)
    monkeypatch.setattr(model_cards_module, "_last_registry_refresh", 0.0)
    monkeypatch.setattr(model_cards_module.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(model_cards_module, "_refresh_card_cache", refresh)
    try:
        await model_cards_module._refresh_card_cache_if_due()
        await model_cards_module._refresh_card_cache_if_due()
        assert refreshes == 1
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)


@pytest.mark.asyncio
async def test_known_card_loads_check_registry_refresh_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Known aliases still observe the throttled signed-registry deadline."""
    refresh = AsyncMock()
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    card = registry_model_cards(catalog)[0]

    monkeypatch.setitem(model_cards_module._card_cache, card.model_id, card)
    monkeypatch.setattr(
        model_cards_module,
        "_refresh_card_cache_if_due",
        refresh,
    )

    assert await ModelCard.load(card.model_id) == card
    assert await ModelCard.load_or_fetch_from_hf(card.model_id) == card
    assert refresh.await_count == 2


@pytest.mark.asyncio
async def test_registry_id_miss_forces_one_serialized_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store can bridge snapshot skew without allowing refresh storms."""
    refreshes = 0
    requested_id = f"card_{'z' * 52}"

    async def refresh() -> None:
        nonlocal refreshes
        refreshes += 1

    original_cache = dict(model_cards_module._card_cache)
    model_cards_module._card_cache.clear()
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    model_cards_module._card_cache.update(
        {card.model_id: card for card in registry_model_cards(catalog)}
    )
    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: True)
    monkeypatch.setattr(model_cards_module, "_last_registry_refresh", 100.0)
    monkeypatch.setattr(model_cards_module, "_last_registry_miss_refresh", 0.0)
    monkeypatch.setattr(model_cards_module.time, "monotonic", lambda: 101.0)
    monkeypatch.setattr(model_cards_module, "_refresh_card_cache", refresh)
    try:
        assert (
            await model_cards_module.get_registry_card_by_id(
                requested_id,
                refresh_on_miss=True,
            )
            is None
        )
        assert (
            await model_cards_module.get_registry_card_by_id(
                requested_id,
                refresh_on_miss=True,
            )
            is None
        )
        assert refreshes == 1
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)


@pytest.mark.asyncio
async def test_current_registry_id_is_visible_behind_installed_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Store authorization can resolve an update hidden by installed alias truth."""

    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    current = registry_model_cards(catalog)[0]
    installed = current.model_copy(update={"registry_card_id": f"card_{'z' * 52}"})
    original_cache = dict(model_cards_module._card_cache)
    original_current = dict(model_cards_module._registry_current_cards)
    model_cards_module._card_cache.clear()
    model_cards_module._registry_current_cards.clear()
    model_cards_module._card_cache[current.model_id] = installed
    model_cards_module._registry_current_cards[current.model_id] = current
    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: False)
    try:
        assert (
            await model_cards_module.get_registry_card_by_id(
                str(current.registry_card_id)
            )
            == current
        )
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._registry_current_cards.clear()
        model_cards_module._registry_current_cards.update(original_current)


async def test_installed_startup_selects_current_generation_deterministically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directory order cannot replace current installed truth with stale bytes."""

    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    current = registry_model_cards(catalog)[0]
    stale = current.model_copy(update={"registry_card_id": f"card_{'z' * 52}"})
    for directory_name, card in (("aaa-current", current), ("zzz-stale", stale)):
        artifact = tmp_path / directory_name
        artifact.mkdir()
        (artifact / "model-Q4_K_M.gguf").write_bytes(directory_name.encode())
        (artifact / ".skulk-source-revision").write_text(f"{card.source_revision}\n")
        write_installed_card(artifact, build_installed_card_record(artifact, card))

    original_cache = dict(model_cards_module._card_cache)
    original_installed = dict(model_cards_module._installed_card_cache)
    original_installed_current = dict(
        model_cards_module._installed_current_registry_ids
    )
    original_current = dict(model_cards_module._registry_current_cards)
    model_cards_module._card_cache.clear()
    model_cards_module._installed_card_cache.clear()
    model_cards_module._installed_current_registry_ids.clear()
    model_cards_module._registry_current_cards.clear()
    model_cards_module._registry_current_cards[current.model_id] = current
    monkeypatch.setattr(constants_module, "SKULK_MODELS_DIR", tmp_path)
    monkeypatch.setattr(constants_module, "SKULK_MODELS_PATH", None)
    try:
        await model_cards_module._refresh_installed_cards()

        assert model_cards_module.get_card(current.model_id) == current
        installed = model_cards_module.get_installed_card_record(current.model_id)
        assert installed is not None
        assert installed.installed_identity == current.registry_card_id
        assert (
            model_cards_module.get_current_registry_card_id(current.model_id)
            == current.registry_card_id
        )
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(original_installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(
            original_installed_current
        )
        model_cards_module._registry_current_cards.clear()
        model_cards_module._registry_current_cards.update(original_current)


def test_installed_custom_card_does_not_restore_deleted_catalog_authority(
    tmp_path: Path,
) -> None:
    """A retained custom sidecar cannot resurrect its deleted catalog card."""
    card = ModelCard(
        model_id=ModelId("org/custom-installed"),
        source_revision="b" * 40,
        storage_size=Memory.from_bytes(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        is_custom=True,
    )
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.safetensors").write_bytes(b"weights")
    record = build_installed_card_record(artifact, card)
    original_cache = dict(model_cards_module._card_cache)
    original_installed = dict(model_cards_module._installed_card_cache)
    original_current = dict(model_cards_module._installed_current_registry_ids)
    model_cards_module._card_cache.clear()
    model_cards_module._installed_card_cache.clear()
    model_cards_module._installed_current_registry_ids.clear()
    model_cards_module._card_cache[card.model_id] = card
    try:
        model_cards_module._apply_installed_card_snapshot([record], 0)

        assert card.model_id not in model_cards_module._card_cache
        assert model_cards_module.get_installed_card_record(card.model_id) == record
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(original_installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(original_current)


def test_late_custom_install_registration_cannot_restore_deleted_card(
    tmp_path: Path,
) -> None:
    """A late staging callback cannot outlive custom-card deletion."""
    card = ModelCard(
        model_id=ModelId("org/custom-late-install"),
        source_revision="b" * 40,
        storage_size=Memory.from_bytes(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        is_custom=True,
    )
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.safetensors").write_bytes(b"weights")
    record = build_installed_card_record(artifact, card)
    original_cache = dict(model_cards_module._card_cache)
    original_installed = dict(model_cards_module._installed_card_cache)
    original_current = dict(model_cards_module._installed_current_registry_ids)
    original_mutations = dict(model_cards_module._installed_card_mutation_versions)
    original_version = cast("int", model_cards_module._installed_card_cache_version)
    model_cards_module._card_cache.clear()
    model_cards_module._installed_card_cache.clear()
    model_cards_module._installed_current_registry_ids.clear()
    model_cards_module._installed_card_mutation_versions.clear()
    try:
        model_cards_module._card_cache[card.model_id] = card
        model_cards_module._card_cache.pop(card.model_id)

        model_cards_module.register_installed_card_record(record)

        assert model_cards_module.get_card(card.model_id) is None
        assert model_cards_module.get_installed_card_record(card.model_id) == record
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(original_cache)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(original_installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(original_current)
        model_cards_module._installed_card_mutation_versions.clear()
        model_cards_module._installed_card_mutation_versions.update(original_mutations)
        model_cards_module._installed_card_cache_version = original_version


@pytest.mark.asyncio
async def test_downloader_fetches_source_repository_under_alias_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Network origin uses artifact truth while local state keeps the alias."""
    observed: list[ModelId] = []

    async def fake_models_dir() -> Path:
        return tmp_path

    async def fake_file_list(
        model_id: ModelId, *_: object, **__: object
    ) -> list[object]:
        observed.append(model_id)
        return []

    async def ignore_progress(*_: object) -> None:
        pass

    monkeypatch.setattr(download_utils, "ensure_models_dir", fake_models_dir)
    monkeypatch.setattr(download_utils, "fetch_file_list_with_cache", fake_file_list)
    card = ModelCard(
        model_id=ModelId("org/multi@q4"),
        source_repository=ModelId("org/multi"),
        source_revision="b" * 40,
        storage_size=Memory.from_bytes(1024),
        n_layers=4,
        hidden_size=64,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    shard = PipelineShardMetadata(
        model_card=card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=4,
        n_layers=4,
    )

    path, _ = await download_utils.download_shard(
        shard,
        ignore_progress,
        skip_download=True,
        skip_internet=True,
        allow_patterns=["config.json"],
    )

    assert observed == [ModelId("org/multi")]
    assert path.name == "org--multi@q4"


def _gguf_metadata_payload() -> bytes:
    return json.dumps(
        {
            "schema_version": 1,
            "snapshot_id": "snapshot_1_test",
            "target_version": 7,
            "generated_at": "2026-09-08T00:00:00Z",
            "artifacts": {
                f"card_{'a' * 52}": {
                    "repository": "org/multi-gguf",
                    "revision": "b" * 40,
                    "selected_file": "model-Q4_K_M.gguf",
                    "header": {
                        "architecture": "qwen35",
                        "scalars": {
                            "block_count": 33,
                            "embedding_length": 4096,
                            "attention.head_count_kv": 4,
                            "attention.key_length": 256,
                            "attention.value_length": 256,
                            "ssm.conv_kernel": 4,
                            "ssm.inner_size": 4096,
                            "ssm.state_size": 128,
                            "ssm.group_count": 16,
                            "nextn_predict_layers": 1,
                        },
                        "has_recurrent_layer_override": False,
                        "metadata_sha256": "c" * 64,
                        "metadata_bytes": 10943341,
                    },
                }
            },
        }
    ).encode()


def test_signed_header_projects_geometry_without_changing_canonical_card() -> None:
    """Auxiliary artifact facts correct runtime dimensions and bind approvals."""
    original = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    metadata = RegistryGgufMetadata.model_validate_json(_gguf_metadata_payload())
    catalog = original.with_gguf_metadata(metadata)
    assert original.gguf_metadata is None
    assert catalog.model_dump_json() == original.model_dump_json()
    card = registry_model_cards(catalog)[0]
    assert card.registry_card_id == original.cards[0].card_id
    assert original.cards[0].card["n_layers"] == 4
    assert card.n_layers == 33
    assert card.hidden_size == 4096
    assert card.gguf_cache_geometry is not None
    assert (
        card.gguf_cache_geometry.recurrent_bytes(parallel_slots=16, rollback_depth=3)
        == 3372220416
    )
    assert card.registry_gguf_metadata is not None
    restored = ModelCard.model_validate_json(card.model_dump_json())
    assert restored == card
    assert model_cards_module.authorized_model_card_digest(
        card
    ) != model_cards_module.authorized_model_card_digest(
        registry_model_cards(original)[0]
    )


_QWEN4_GEOMETRY = {
    "attention_layers": 10,
    "recurrent_layers": 30,
    "nextn_layers": 0,
    "key_width": 768,
    "value_width": 512,
    "convolution_width": 24576,
    "recurrent_width": 524288,
    "extra_state_width": 73728,
}


def _qwen4_catalog() -> RegistryCatalog:
    """A signed card that declares the Qwen 4 geometry its header evidence cannot."""
    document = cast(
        "dict[str, list[dict[str, dict[str, object]]]]", json.loads(_catalog_payload())
    )
    document["cards"][0]["card"] |= {
        "n_layers": 40,
        "hidden_size": 2048,
        "gguf_cache_geometry": _QWEN4_GEOMETRY,
    }
    return RegistryCatalog.model_validate_json(json.dumps(document), strict=False)


def _qwen4_header_metadata() -> RegistryGgufMetadata:
    """The fields the signed evidence format can hold for a Qwen 4 header."""
    document = cast(
        "dict[str, dict[str, dict[str, dict[str, object]]]]",
        json.loads(_gguf_metadata_payload()),
    )
    document["artifacts"][f"card_{'a' * 52}"]["header"] |= {
        "architecture": "qwen4exp",
        "scalars": {
            "block_count": 40,
            "embedding_length": 2048,
            "attention.head_count_kv": 2,
            "attention.key_length": 256,
            "attention.value_length": 256,
            "full_attention_interval": 4,
            "ssm.conv_kernel": 4,
            "ssm.inner_size": 4096,
            "ssm.state_size": 128,
            "ssm.group_count": 16,
        },
        "has_recurrent_layer_override": True,
    }
    return RegistryGgufMetadata.model_validate_json(json.dumps(document))


def test_signed_card_declares_the_geometry_its_header_evidence_cannot() -> None:
    """Qwen 4's layer vector and indexer width are not in the evidence format."""
    catalog = _qwen4_catalog()
    card = registry_model_cards(catalog)[0]
    assert card.gguf_cache_geometry is not None
    assert card.gguf_cache_geometry.model_dump() == _QWEN4_GEOMETRY
    # Evidence that cannot resolve the layout must not erase the declaration.
    with_evidence = registry_model_cards(
        catalog.with_gguf_metadata(_qwen4_header_metadata())
    )[0]
    assert with_evidence.registry_gguf_metadata is not None
    assert with_evidence.gguf_cache_geometry == card.gguf_cache_geometry
    assert with_evidence.n_layers == 40
    assert ModelCard.model_validate_json(with_evidence.model_dump_json()) == (
        with_evidence
    )


def test_resolvable_header_evidence_still_overrides_a_card_declaration() -> None:
    """Where the evidence resolves a layout, it decides, as before."""
    document = cast(
        "dict[str, list[dict[str, dict[str, object]]]]", json.loads(_catalog_payload())
    )
    document["cards"][0]["card"]["gguf_cache_geometry"] = _QWEN4_GEOMETRY | {
        "attention_layers": 2,
        "recurrent_layers": 2,
        "extra_state_width": 0,
    }
    catalog = RegistryCatalog.model_validate_json(json.dumps(document), strict=False)
    metadata = RegistryGgufMetadata.model_validate_json(_gguf_metadata_payload())
    card = registry_model_cards(catalog.with_gguf_metadata(metadata))[0]
    assert card.gguf_cache_geometry is not None
    assert card.gguf_cache_geometry.attention_layers == 8
    assert card.gguf_cache_geometry.recurrent_layers == 24
    with pytest.raises(ValueError, match="disagrees with signed header evidence"):
        ModelCard.model_validate(
            card.model_dump()
            | {
                "gguf_cache_geometry": card.gguf_cache_geometry.model_copy(
                    update={"key_width": 1}
                )
            }
        )


@pytest.mark.parametrize("field", ["repository", "revision", "selected_file"])
def test_header_metadata_ignores_cross_artifact_binding(field: str) -> None:
    """A same-name artifact or copied card ID cannot supply another file's geometry.

    The mismatched entry is dropped; the catalog and the card still load,
    without header-derived geometry."""
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    metadata = RegistryGgufMetadata.model_validate_json(_gguf_metadata_payload())
    key = catalog.cards[0].card_id
    changed = metadata.artifacts[key].model_copy(
        update={field: "d" * 40 if field == "revision" else "other/file"}
    )
    bound = catalog.with_gguf_metadata(
        metadata.model_copy(update={"artifacts": {key: changed}})
    )
    assert bound.gguf_metadata is not None
    assert bound.gguf_metadata.artifacts == {}
    (card,) = registry_model_cards(bound)
    assert card.registry_gguf_metadata is None


def test_header_metadata_ignores_cross_snapshot_and_numeric_coercion() -> None:
    """Even signed metadata must match the exact snapshot and strict scalar types."""
    catalog = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    metadata = RegistryGgufMetadata.model_validate_json(_gguf_metadata_payload())
    assert (
        catalog.with_gguf_metadata(
            metadata.model_copy(update={"snapshot_id": "other"})
        ).gguf_metadata
        is None
    )
    payload = _gguf_metadata_payload().replace(
        b'"block_count": 33', b'"block_count": true'
    )
    with pytest.raises(ValueError):
        RegistryGgufMetadata.model_validate_json(payload)
    parsed, dropped = parse_registry_gguf_metadata(payload)
    assert parsed.artifacts == {}
    assert len(dropped) == 1 and "block_count" in dropped[0]


def test_client_recovers_snapshot_bound_header_cache_and_rejects_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Network loss retains verified dimensions, while bad auxiliary bytes fail closed."""
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_bytes(_catalog_payload())
    header_path = tmp_path / "gguf-metadata.json"
    header_path.write_bytes(_gguf_metadata_payload())
    root = tmp_path / "root.json"
    root.write_text("{}")
    offline = False

    class MetadataUpdater:
        def __init__(self, **kwargs: object) -> None:
            self.metadata_dir = Path(cast("str", kwargs["metadata_dir"]))

        def refresh(self) -> None:
            if offline:
                raise OSError("offline")
            (self.metadata_dir / "targets.json").write_text('{"signed":{"version":7}}')

        def get_targetinfo(self, path: str) -> str | None:
            if path == "v2/gguf-metadata.json":
                return None
            return str(header_path if path == "v1/gguf-metadata.json" else catalog_path)

        def download_target(self, target: str) -> str:
            return target

    monkeypatch.setattr(registry_module, "Updater", MetadataUpdater)
    client = TufRegistryClient(
        base_url="https://registry.example/",
        cache_dir=tmp_path / "cache",
        embedded_root=root,
        timeout_seconds=1,
        max_stale_days=30,
    )
    first = client.load_catalog(registry_model_cards)
    assert first.gguf_metadata is not None
    # Facts whose version disagrees with the signed targets are ignored; the
    # catalog still refreshes, and its cards fall back to card geometry.
    header_path.write_bytes(
        _gguf_metadata_payload().replace(b'"target_version": 7', b'"target_version": 8')
    )
    ignored = client.load_catalog(registry_model_cards)
    assert ignored.gguf_metadata is None
    assert registry_model_cards(ignored)[0].registry_gguf_metadata is None
    header_path.write_bytes(_gguf_metadata_payload())
    assert (
        client.load_catalog(registry_model_cards).gguf_metadata == first.gguf_metadata
    )
    offline = True
    recovered = client.load_catalog(registry_model_cards)
    assert registry_model_cards(recovered)[0] == registry_model_cards(first)[0]
    (tmp_path / "cache/last-known-good-gguf-metadata.json").write_text("tampered")
    with pytest.raises(RegistryUnavailableError):
        client.load_catalog(registry_model_cards)


def test_installed_same_card_keeps_current_signed_geometry(tmp_path: Path) -> None:
    """An older installed sidecar cannot hide newly verified same-artifact metadata."""
    original = RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    metadata = RegistryGgufMetadata.model_validate_json(_gguf_metadata_payload())
    old_card = registry_model_cards(original)[0]
    current = registry_model_cards(original.with_gguf_metadata(metadata))[0]
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"weights")
    (tmp_path / ".skulk-source-revision").write_text(f"{old_card.source_revision}\n")
    record = build_installed_card_record(tmp_path, old_card)
    assert record.verification == "registry_verified"
    prior_cache = dict(model_cards_module._card_cache)
    prior_current = dict(model_cards_module._registry_current_cards)
    prior_installed = dict(model_cards_module._installed_card_cache)
    prior_current_ids = dict(model_cards_module._installed_current_registry_ids)
    try:
        model_cards_module._card_cache[current.model_id] = current
        model_cards_module._registry_current_cards[current.model_id] = current
        model_cards_module._apply_installed_card_snapshot([record], scan_version=10**9)
        assert model_cards_module._card_cache[current.model_id] == current
    finally:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(prior_cache)
        model_cards_module._registry_current_cards.clear()
        model_cards_module._registry_current_cards.update(prior_current)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(prior_installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(prior_current_ids)


def _plain_card(model_id: str) -> ModelCard:
    return ModelCard(
        model_id=ModelId(model_id),
        source_revision="c" * 40,
        storage_size=Memory.from_bytes(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )


async def test_offline_association_uses_the_cached_catalog_without_listing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline, installed artifacts can still reach their signed card.

    The last verified catalog's cards are offered to association only; the
    listing is unchanged, and a listed card wins over a cached one.
    """
    listed = _plain_card("org/listed")
    cached_only = _plain_card("org/cached-only")
    cached_copy_of_listed = _plain_card("org/listed").model_copy(
        update={"source_revision": "d" * 40}
    )
    sentinel = object()

    class CachedClient:
        def load_cached_catalog(self, _validator: object) -> object:
            return sentinel

    def cards_from(catalog: object) -> list[ModelCard]:
        assert catalog is sentinel
        return [cached_only, cached_copy_of_listed]

    async def no_refresh() -> None:
        return None

    monkeypatch.setenv("SKULK_TESTS", "0")
    monkeypatch.setattr(model_cards_module, "_registry_client", CachedClient())
    monkeypatch.setattr(model_cards_module, "registry_model_cards", cards_from)
    monkeypatch.setattr(model_cards_module, "_refresh_card_cache_if_due", no_refresh)
    monkeypatch.setattr(model_cards_module, "_card_cache", {listed.model_id: listed})
    monkeypatch.setattr(model_cards_module, "_offline_catalog_cards", {})

    await model_cards_module._load_offline_catalog_cards()

    association = await model_cards_module.get_association_cards()
    assert association == [listed, cached_only]
    assert await model_cards_module.get_all_model_cards() == [listed]

    class EmptyCache:
        def load_cached_catalog(self, _validator: object) -> object:
            raise FileNotFoundError("never cached")

    monkeypatch.setattr(model_cards_module, "_registry_client", EmptyCache())
    await model_cards_module._load_offline_catalog_cards()
    assert await model_cards_module.get_association_cards() == [listed]


class _CatalogState:
    """The model_cards caches a test changes, captured to restore afterwards."""

    def __init__(self) -> None:
        self.cards = dict(model_cards_module._card_cache)
        self.installed = dict(model_cards_module._installed_card_cache)
        self.installed_current = dict(
            model_cards_module._installed_current_registry_ids
        )
        self.current = dict(model_cards_module._registry_current_cards)
        self.store = dict(model_cards_module._store_installed_cards)
        self.dirty = model_cards_module._card_cache_dirty

    @classmethod
    def capture(cls) -> "_CatalogState":
        return cls()

    @classmethod
    def capture_and_clear(cls) -> "_CatalogState":
        """Capture the caches and leave them empty for one test."""
        saved = cls()
        model_cards_module._card_cache.clear()
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._registry_current_cards.clear()
        model_cards_module._store_installed_cards.clear()
        return saved

    def restore(self) -> None:
        model_cards_module._card_cache.clear()
        model_cards_module._card_cache.update(self.cards)
        model_cards_module._installed_card_cache.clear()
        model_cards_module._installed_card_cache.update(self.installed)
        model_cards_module._installed_current_registry_ids.clear()
        model_cards_module._installed_current_registry_ids.update(
            self.installed_current
        )
        model_cards_module._registry_current_cards.clear()
        model_cards_module._registry_current_cards.update(self.current)
        model_cards_module._store_installed_cards.clear()
        model_cards_module._store_installed_cards.update(self.store)
        model_cards_module._card_cache_dirty = self.dirty


def _installed_copy(tmp_path: Path, name: str, card: ModelCard) -> InstalledCardRecord:
    """Write one complete copy of ``card`` and return its installed record."""
    artifact = tmp_path / name
    artifact.mkdir()
    (artifact / "model-Q4_K_M.gguf").write_bytes(b"weights")
    if card.source_revision is not None:
        (artifact / ".skulk-source-revision").write_text(f"{card.source_revision}\n")
    return build_installed_card_record(artifact, card)


def _stale_and_current(
    tmp_path: Path,
) -> tuple[ModelCard, ModelCard, InstalledCardRecord]:
    current = registry_model_cards(
        RegistryCatalog.model_validate_json(_catalog_payload(), strict=False)
    )[0]
    stale = current.model_copy(update={"registry_card_id": f"card_{'z' * 52}"})
    return current, stale, _installed_copy(tmp_path, "staged-stale", stale)


@pytest.mark.parametrize("store_holds", ["current", "stale", "nothing"])
def test_an_update_the_store_committed_supersedes_a_stale_staged_copy(
    tmp_path: Path, store_holds: str
) -> None:
    """A node's staged copy from before an update cannot keep the old card active.

    The store is the cluster's installed truth: once it holds the current
    signed generation, placement must carry that card, or every node without
    the old copy is refused by the store. A store that still holds the old
    generation (or none) leaves the node's own installed generation active.
    """
    current, stale, record = _stale_and_current(tmp_path)
    saved = _CatalogState.capture_and_clear()
    model_cards_module._registry_current_cards[current.model_id] = current
    model_cards_module._card_cache[current.model_id] = current
    held = {"current": current, "stale": stale, "nothing": None}[store_holds]
    try:
        if held is not None:
            model_cards_module.record_store_installed_cards(
                {current.model_id: _installed_copy(tmp_path, "store", held)}
            )
        # The node's inventory pass re-registers the staged copy it finds.
        model_cards_module.register_installed_card_record(record)

        expected = current if store_holds == "current" else stale
        assert model_cards_module.get_card(current.model_id) == expected
        # The staged copy is still known as installed on this node.
        assert model_cards_module.get_installed_card_record(current.model_id) == record
    finally:
        saved.restore()


def test_a_node_with_no_copy_places_with_the_card_the_store_holds(
    tmp_path: Path,
) -> None:
    """Every node uses the store's generation, not only nodes that hold a copy.

    The registry published a newer card for a model the store already holds.
    A node with no copy of its own used the newer card while the store host
    used the store's, and the master refused every launch between the two.
    """
    current, stale, _ = _stale_and_current(tmp_path)
    store_record = _installed_copy(tmp_path, "store", stale)
    saved = _CatalogState.capture_and_clear()
    model_cards_module._registry_current_cards[current.model_id] = current
    model_cards_module._card_cache[current.model_id] = current
    try:
        model_cards_module.record_store_installed_cards(
            {current.model_id: store_record}
        )
        # Applied at once, and again by the rebuild the read asks for.
        assert model_cards_module.get_card(current.model_id) == stale
        assert model_cards_module._card_cache_dirty is True
        # The newer signed card stays known as the update on offer.
        assert model_cards_module.get_current_registry_card(current.model_id) == current

        # The store takes the update: the node follows it.
        model_cards_module.record_store_installed_cards(
            {current.model_id: _installed_copy(tmp_path, "store-new", current)}
        )
        assert model_cards_module.get_card(current.model_id) == current

        # The store drops the model: the registry's card is the card again.
        model_cards_module.record_store_installed_cards(
            {current.model_id: store_record}
        )
        assert model_cards_module.get_card(current.model_id) == stale
        model_cards_module.record_store_installed_cards({})
        assert model_cards_module.get_card(current.model_id) == current
    finally:
        saved.restore()


def test_a_staged_copy_of_another_generation_does_not_outrank_the_store(
    tmp_path: Path,
) -> None:
    """A node's copy that is newer than the store's does not win either."""
    current, stale, _ = _stale_and_current(tmp_path)
    own_copy = _installed_copy(tmp_path, "staged-current", current)
    saved = _CatalogState.capture_and_clear()
    model_cards_module._registry_current_cards[current.model_id] = current
    try:
        model_cards_module.register_installed_card_record(own_copy)
        assert model_cards_module.get_card(current.model_id) == current

        model_cards_module.record_store_installed_cards(
            {current.model_id: _installed_copy(tmp_path, "store", stale)}
        )
        assert model_cards_module.get_card(current.model_id) == stale
        # A later registration of the same copy changes nothing.
        model_cards_module.register_installed_card_record(own_copy)
        assert model_cards_module.get_card(current.model_id) == stale

        # When the store drops the model the node's own copy is active again.
        model_cards_module.record_store_installed_cards({})
        assert model_cards_module.get_card(current.model_id) == current
    finally:
        saved.restore()


def test_a_custom_card_outranks_the_store_and_a_custom_store_copy_is_ignored(
    tmp_path: Path,
) -> None:
    """The store never replaces an operator's override or supplies one."""
    current, stale, _ = _stale_and_current(tmp_path)
    override = current.model_copy(
        update={
            "is_custom": True,
            "registry_card_id": None,
            "registry_snapshot_id": None,
            "registry_provenance": None,
        }
    )
    other = ModelId("org/custom-only")
    custom_store_card = override.model_copy(update={"model_id": other})
    custom_store_copy = _installed_copy(tmp_path, "store-custom", custom_store_card)
    assert custom_store_copy.verification == "custom"
    saved = _CatalogState.capture_and_clear()
    model_cards_module._registry_current_cards[current.model_id] = current
    model_cards_module._card_cache[current.model_id] = override
    try:
        model_cards_module.record_store_installed_cards(
            {
                current.model_id: _installed_copy(tmp_path, "store", stale),
                other: custom_store_copy,
            }
        )
        assert model_cards_module.get_card(current.model_id) == override
        assert model_cards_module.get_card(other) is None
    finally:
        saved.restore()


def test_a_store_card_this_build_is_too_old_for_is_not_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A node below a card's release floor does not take that card from the store."""
    current, stale, _ = _stale_and_current(tmp_path)

    def too_new(card: ModelCard) -> str | None:
        return "needs a newer release" if card == stale else None

    monkeypatch.setattr(model_cards_module, "card_requires_newer_skulk", too_new)
    saved = _CatalogState.capture_and_clear()
    model_cards_module._registry_current_cards[current.model_id] = current
    model_cards_module._card_cache[current.model_id] = current
    try:
        model_cards_module.record_store_installed_cards(
            {current.model_id: _installed_copy(tmp_path, "store", stale)}
        )
        assert model_cards_module.get_card(current.model_id) == current
    finally:
        saved.restore()


async def test_startup_scan_follows_the_store_over_a_stale_installed_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The directory scan applies the same rule as a live registration."""
    current, stale, record = _stale_and_current(tmp_path)
    write_installed_card(tmp_path / "staged-stale", record)
    store_root = tmp_path.parent / f"{tmp_path.name}-store"
    store_root.mkdir()
    other = current.model_copy(
        update={
            "model_id": ModelId("org/store-only"),
            "registry_card_id": f"card_{'y' * 52}",
        }
    )
    saved = _CatalogState.capture_and_clear()
    model_cards_module._registry_current_cards[current.model_id] = current
    monkeypatch.setattr(constants_module, "SKULK_MODELS_DIR", tmp_path)
    monkeypatch.setattr(constants_module, "SKULK_MODELS_PATH", None)
    try:
        await model_cards_module._refresh_installed_cards()
        assert model_cards_module.get_card(current.model_id) == stale

        model_cards_module.record_store_installed_cards(
            {
                current.model_id: _installed_copy(store_root, "store", current),
                other.model_id: _installed_copy(store_root, "store-only", other),
            }
        )
        # A rebuild starts from the signed cards alone; the scan puts the
        # store's generations back, the one this node holds no copy of too.
        model_cards_module._card_cache.clear()
        await model_cards_module._refresh_installed_cards()
        assert model_cards_module.get_card(current.model_id) == current
        assert model_cards_module.get_card(other.model_id) == other
    finally:
        saved.restore()


def test_registry_metadata_carries_a_licence_and_tolerates_new_fields() -> None:
    """A licence is optional metadata; a field this build lacks is ignored."""
    payload = cast("dict[str, object]", json.loads(_catalog_payload()))
    metadata = cast("dict[str, dict[str, object]]", payload["card_metadata"])
    entry = metadata[f"card_{'a' * 52}"]
    entry["license"] = "apache-2.0"
    entry["a_field_from_a_newer_registry"] = {"anything": True}
    catalog = RegistryCatalog.model_validate_json(json.dumps(payload))
    parsed = catalog.card_metadata[f"card_{'a' * 52}"]
    assert parsed.license == "apache-2.0"
    assert registry_model_cards(catalog)

    entry["license"] = "Not An Identifier"
    with pytest.raises(ValueError):
        RegistryCatalog.model_validate_json(json.dumps(payload))


async def test_failed_refresh_keeps_the_last_verified_engine_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node that cannot read the registry keeps its verified support claims.

    The support matrix is what makes an installed engine package eligible for
    an installed model whose card does not name it, so losing it on a failed
    refresh would stop that model launching though both are still installed.
    """
    support = RegistryEngineSupport.model_validate_json(
        _engine_support_payload(), strict=False
    )

    class UnreachableClient:
        def load_catalog(self, _catalog_validator: object = None) -> RegistryCatalog:
            raise ConnectionError("registry unreachable")

        def load_cached_engine_support(self) -> RegistryEngineSupport:
            return support

    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: True)
    monkeypatch.setattr(model_cards_module, "_registry_client", UnreachableClient())
    monkeypatch.setattr(model_cards_module, "_registry_engine_support", ())
    monkeypatch.setattr(model_cards_module, "_registry_current_cards", {})
    monkeypatch.setattr(model_cards_module, "_card_cache", {})
    monkeypatch.delenv("SKULK_TESTS", raising=False)

    assert await model_cards_module._load_cards_from_registry() is False
    assert model_cards_module._registry_engine_support == support.active_claims()


async def test_failed_refresh_without_a_verified_cache_has_no_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no verified copy on disk, a failed refresh leaves no support claims."""

    class UnreachableClient:
        def load_catalog(self, _catalog_validator: object = None) -> RegistryCatalog:
            raise ConnectionError("registry unreachable")

        def load_cached_engine_support(self) -> RegistryEngineSupport:
            raise FileNotFoundError("no verified engine support cache")

    monkeypatch.setattr(model_cards_module, "_registry_enabled", lambda: True)
    monkeypatch.setattr(model_cards_module, "_registry_client", UnreachableClient())
    monkeypatch.setattr(model_cards_module, "_registry_current_cards", {})
    monkeypatch.setattr(model_cards_module, "_card_cache", {})
    monkeypatch.delenv("SKULK_TESTS", raising=False)

    assert await model_cards_module._load_cards_from_registry() is False
    assert model_cards_module._registry_engine_support == ()


def _header_payload_with(**header_updates: object) -> bytes:
    payload = cast("dict[str, object]", json.loads(_gguf_metadata_payload()))
    artifacts = cast("dict[str, dict[str, object]]", payload["artifacts"])
    header = cast("dict[str, object]", artifacts[f"card_{'a' * 52}"]["header"])
    header.update(header_updates)
    return json.dumps(payload).encode()


@pytest.mark.parametrize("metadata_bytes", [19_188_449, 512 * 1024 * 1024, 2**40])
def test_header_facts_accept_metadata_areas_of_any_size(metadata_bytes: int) -> None:
    """Large vocabularies put real GGUF headers far past 16 MiB.

    The size is descriptive evidence Skulk never allocates from, so it must
    never make a model unlistable. NemoChonk's published headers are about
    19 MB; the earlier 16 MiB cap emptied the catalog of every fresh install.
    """
    metadata = RegistryGgufMetadata.model_validate_json(
        _header_payload_with(metadata_bytes=metadata_bytes)
    )
    catalog = RegistryCatalog.model_validate_json(
        _catalog_payload(), strict=False
    ).with_gguf_metadata(metadata)
    (card,) = registry_model_cards(catalog)
    assert card.registry_gguf_metadata is not None
    assert card.registry_gguf_metadata.header.metadata_bytes == metadata_bytes


def test_one_unreadable_header_entry_is_dropped_alone() -> None:
    """An entry this build cannot read costs only that card's header facts."""
    payload = cast("dict[str, object]", json.loads(_gguf_metadata_payload()))
    artifacts = cast("dict[str, object]", payload["artifacts"])
    artifacts[f"card_{'q' * 52}"] = {"repository": "org/other", "header": "garbage"}
    artifacts["not-a-card-id"] = artifacts[f"card_{'a' * 52}"]
    payload["a_field_a_newer_registry_adds"] = {"anything": True}

    metadata, dropped = parse_registry_gguf_metadata(json.dumps(payload).encode())

    assert set(metadata.artifacts) == {f"card_{'a' * 52}"}
    assert len(dropped) == 2


def test_catalog_skips_bad_cards_and_ignores_new_top_level_fields() -> None:
    """Only the file's shape can refuse a snapshot; each card stands alone."""
    payload = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'r' * 52}",
        "org/second",
    )
    payload = _with_second_card(payload, f"card_{'s' * 52}", "org/bad-envelope")
    payload = _with_second_card(payload, f"card_{'t' * 52}", "org/no-provenance")
    payload = _with_second_card(payload, f"card_{'u' * 52}", "org/second")
    cards = cast("list[dict[str, object]]", payload["cards"])
    cards[2]["alias"] = "../escape"
    del cast("dict[str, object]", payload["card_metadata"])[f"card_{'t' * 52}"]
    cards.append(cards[0])
    payload["a_field_a_newer_registry_adds"] = [1, 2, 3]

    catalog = registry_module.parse_signed_catalog(json.dumps(payload).encode())
    loaded, warnings = _load_with_warnings(catalog)

    # The duplicate alias keeps its first card; the repeated card ID, the
    # unsafe alias and the card without provenance are each left out.
    assert [str(card.model_id) for card in loaded] == [
        "org/multi-gguf@q4-k-m",
        "org/second",
    ]
    assert any("already uses the alias org/second" in line for line in warnings)
    with pytest.raises(ValueError, match="cards must be a list"):
        registry_module.parse_signed_catalog(
            json.dumps({**payload, "cards": {}}).encode()
        )


class _TargetsUpdater:
    """A stand-in TUF updater serving fixed target files and a targets version."""

    targets: dict[str, Path] = {}
    offline = False

    def __init__(self, **kwargs: object) -> None:
        self.metadata_dir = Path(cast("str", kwargs["metadata_dir"]))

    def refresh(self) -> None:
        if type(self).offline:
            raise OSError("offline")
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        (self.metadata_dir / "targets.json").write_text('{"signed":{"version":7}}')

    def get_targetinfo(self, path: str) -> str | None:
        target = type(self).targets.get(path)
        return None if target is None else str(target)

    def download_target(self, target: str) -> str:
        return target


def _targets_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, targets: dict[str, bytes]
) -> TufRegistryClient:
    served: dict[str, Path] = {}
    for name, payload in targets.items():
        path = tmp_path / "served" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        served[name] = path
    updater = type("Updater", (_TargetsUpdater,), {"targets": served, "offline": False})
    monkeypatch.setattr(registry_module, "Updater", updater)
    root = tmp_path / "root.json"
    root.write_text("{}")
    return TufRegistryClient(
        base_url="https://registry.example/",
        cache_dir=tmp_path / "cache",
        embedded_root=root,
        timeout_seconds=1,
        max_stale_days=30,
    )


def test_client_prefers_v2_header_facts_and_falls_back_to_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v2 carries every entry; v1 stays readable for releases that predate it."""
    large = _header_payload_with(metadata_bytes=19_188_449)
    client = _targets_client(
        tmp_path,
        monkeypatch,
        {
            "v1/catalog.json": _catalog_payload(),
            "v2/gguf-metadata.json": large.replace(
                b'"schema_version": 1', b'"schema_version": 2'
            ),
            "v1/gguf-metadata.json": _gguf_metadata_payload(),
        },
    )
    from_v2 = client.load_catalog(registry_model_cards).gguf_metadata
    assert from_v2 is not None and from_v2.schema_version == 2

    (tmp_path / "served/v2/gguf-metadata.json").write_bytes(b"[]")
    from_v1 = client.load_catalog(registry_model_cards).gguf_metadata
    assert from_v1 is not None and from_v1.schema_version == 1

    (tmp_path / "served/v1/gguf-metadata.json").write_bytes(b'{"artifacts": 7}')
    without = client.load_catalog(registry_model_cards)
    assert without.gguf_metadata is None
    assert [str(card.model_id) for card in registry_model_cards(without)] == [
        "org/multi-gguf@q4-k-m"
    ]


def test_bundle_refresh_streams_every_readable_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production refresh path skips bad entries and keeps the rest."""
    payload = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'r' * 52}",
        "org/second",
        n_layers="not-an-integer",
    )
    payload = _with_second_card(payload, f"card_{'s' * 52}", "org/third")
    cast("list[dict[str, object]]", payload["cards"])[2]["model_ref"] = ""
    client = _targets_client(
        tmp_path,
        monkeypatch,
        {
            "v1/catalog.json": json.dumps(payload).encode(),
            "v2/gguf-metadata.json": _header_payload_with(metadata_bytes=2**40),
        },
    )
    streamed: list[ModelCard] = []

    def consume(snapshot_id: str, entries: object) -> int:
        streamed.extend(
            model_cards_module._iter_streamed_registry_model_cards(
                snapshot_id,
                cast("list[registry_module.StreamedCatalogCard]", entries),
            )
        )
        return len(streamed)

    result = client.load_bundle(consume)

    assert result.snapshot_id == "snapshot_1_test"
    assert [str(card.model_id) for card in streamed] == ["org/multi-gguf@q4-k-m"]
    assert streamed[0].registry_gguf_metadata is not None


def test_bundle_refresh_keeps_last_good_catalog_when_nothing_is_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot this build can read none of never replaces a working one."""
    client = _targets_client(
        tmp_path, monkeypatch, {"v1/catalog.json": _catalog_payload()}
    )

    def consume(snapshot_id: str, entries: object) -> int:
        return len(
            list(
                model_cards_module._iter_streamed_registry_model_cards(
                    snapshot_id,
                    cast("list[registry_module.StreamedCatalogCard]", entries),
                )
            )
        )

    assert client.load_bundle(consume).snapshot_id == "snapshot_1_test"
    unreadable = cast("dict[str, object]", json.loads(_catalog_payload()))
    unreadable["snapshot_id"] = "snapshot_2_unreadable"
    card = cast("list[dict[str, object]]", unreadable["cards"])[0]
    cast("dict[str, object]", card["card"])["n_layers"] = "not-an-integer"
    (tmp_path / "served/v1/catalog.json").write_text(json.dumps(unreadable))

    assert client.load_bundle(consume).snapshot_id == "snapshot_1_test"


def test_unusable_header_facts_cost_only_geometry_not_the_card() -> None:
    """Facts a geometry mapping refuses are dropped; the signed card still loads."""
    metadata = RegistryGgufMetadata.model_validate_json(
        _gguf_metadata_payload().replace(b'"block_count": 33', b'"block_count": 0')
    )
    catalog = RegistryCatalog.model_validate_json(
        _catalog_payload(), strict=False
    ).with_gguf_metadata(metadata)

    loaded, warnings = _load_with_warnings(catalog)

    assert [str(card.model_id) for card in loaded] == ["org/multi-gguf@q4-k-m"]
    assert loaded[0].registry_gguf_metadata is None
    assert any("loads without header-derived geometry" in line for line in warnings)


def test_v2_facts_for_another_snapshot_fall_back_to_matching_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A v2 file bound to another catalog must not hide a matching v1 file."""
    client = _targets_client(
        tmp_path,
        monkeypatch,
        {
            "v1/catalog.json": _catalog_payload(),
            "v2/gguf-metadata.json": _gguf_metadata_payload().replace(
                b'"snapshot_1_test"', b'"snapshot_0_older"'
            ),
            "v1/gguf-metadata.json": _gguf_metadata_payload(),
        },
    )
    loaded = client.load_catalog(registry_model_cards)
    assert loaded.gguf_metadata is not None
    assert loaded.gguf_metadata.snapshot_id == "snapshot_1_test"

    streamed: list[ModelCard] = []

    def consume(snapshot_id: str, entries: object) -> int:
        streamed.extend(
            model_cards_module._iter_streamed_registry_model_cards(
                snapshot_id,
                cast("list[registry_module.StreamedCatalogCard]", entries),
            )
        )
        return len(streamed)

    client.load_bundle(consume)
    assert streamed[0].registry_gguf_metadata is not None


@pytest.mark.parametrize("tasks", [None, 7, "TextGeneration", {"kind": 1}])
def test_a_malformed_tasks_value_skips_only_that_card(tasks: object) -> None:
    """A shape a validator cannot even iterate is still confined to its card."""
    payload = _with_second_card(
        cast("dict[str, object]", json.loads(_catalog_payload())),
        f"card_{'m' * 52}",
        "org/malformed-tasks",
        tasks=tasks,
    )
    payload = _with_second_card(payload, f"card_{'n' * 52}", "org/after-it")

    loaded, warnings = _load_with_warnings(
        RegistryCatalog.model_validate(payload, strict=False)
    )

    assert [str(card.model_id) for card in loaded] == [
        "org/multi-gguf@q4-k-m",
        "org/after-it",
    ]
    assert any("card_" + "m" * 52 in line and "skipped" in line for line in warnings)


# Post-quantum companion checks on the registry feed. Test keys only.
_PQ_BASE = "https://registry.example/"
_PQ_TRUSTED = {
    "root": b'{"signed": {"_type": "root", "version": 2}}',
    "snapshot": b'{"signed": {"_type": "snapshot", "version": 40}}',
    "targets": b'{"signed": {"_type": "targets", "version": 41}}',
    "timestamp": b'{"signed": {"_type": "timestamp", "version": 90}}',
}


def _pq_key(label: str) -> MLDSA65PrivateKey:
    return MLDSA65PrivateKey.from_seed_bytes(
        hashlib.sha256(b"foxlight pq TEST ONLY key: " + label.encode()).digest()
    )


def _pq_kid(key: MLDSA65PrivateKey) -> str:
    return hashlib.sha256(key.public_key().public_bytes_raw()).hexdigest()


def _pq_public(key: MLDSA65PrivateKey) -> str:
    return base64.b64encode(key.public_key().public_bytes_raw()).decode()


def _pq_companion(
    name: str, data: bytes, key: MLDSA65PrivateKey, purpose: str = "companion"
) -> bytes:
    context = context_bytes("policy" if purpose == "policy" else "companion")
    signature = key.sign(signed_message(name, data), context)
    return json.dumps(
        {
            "format": "foxlight-pq-companion-v1",
            "name": name,
            "signatures": [
                {
                    "algorithm": "ml-dsa-65",
                    "keyid": _pq_kid(key),
                    "sig": base64.b64encode(signature).decode(),
                }
            ],
        }
    ).encode()


def _pq_root() -> PqRoot:
    root = _pq_key("root")
    return PqRoot.model_validate(
        {
            "format": "skulk-pq-root-v1",
            "feed": "registry.example",
            "threshold": 1,
            "keys": {
                _pq_kid(root): {"algorithm": "ml-dsa-65", "public": _pq_public(root)}
            },
        }
    )


def _pq_served(
    *, required: bool, version: int = 1, timestamp: bool = False
) -> dict[str, bytes]:
    """A feed's policy and one companion per trusted role, as served."""
    root, online = _pq_key("root"), _pq_key("online")
    role = {"keyids": [_pq_kid(online)], "threshold": 1}
    roles: dict[str, object] = {
        "root": {"keyids": [_pq_kid(root)], "threshold": 1},
        "targets": role,
        "snapshot": role,
    }
    if timestamp:
        roles["timestamp"] = role
    policy = json.dumps(
        {
            "format": "foxlight-pq-policy-v1",
            "feed": "registry.example",
            "version": version,
            "expires": "2031-01-01T00:00:00Z",
            "required": required,
            "keys": {
                _pq_kid(root): {"algorithm": "ml-dsa-65", "public": _pq_public(root)},
                _pq_kid(online): {
                    "algorithm": "ml-dsa-65",
                    "public": _pq_public(online),
                },
            },
            "roles": roles,
        }
    ).encode()
    served = {
        f"{_PQ_BASE}pq/policy.json": policy,
        f"{_PQ_BASE}pq/policy.json.mldsa": _pq_companion(
            "pq/policy.json", policy, root, "policy"
        ),
    }
    names = {
        "root": "2.root.json",
        "snapshot": "40.snapshot.json",
        "targets": "41.targets.json",
        "timestamp": "90.timestamp.json",
    }
    for role_name, name in names.items():
        signer = root if role_name == "root" else online
        served[f"{_PQ_BASE}metadata/{name}.mldsa"] = _pq_companion(
            name, _PQ_TRUSTED[role_name], signer
        )
    return served


def _pq_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, served: dict[str, bytes]
) -> tuple[TufRegistryClient, list[str]]:
    payload_path = tmp_path / "downloaded.json"
    payload_path.write_bytes(_catalog_payload())
    metadata_dir = tmp_path / "cache" / "metadata"
    fetched: list[str] = []

    class TrustedUpdater:
        def __init__(self, **_: object) -> None:
            pass

        def refresh(self) -> None:
            metadata_dir.mkdir(parents=True, exist_ok=True)
            for role, data in _PQ_TRUSTED.items():
                (metadata_dir / f"{role}.json").write_bytes(data)

        def get_targetinfo(self, target_path: str) -> object | None:
            return object() if target_path == "v1/catalog.json" else None

        def download_target(self, _: object) -> str:
            return str(payload_path)

    class ServedFetcher:
        def __init__(self, **_: object) -> None:
            pass

        def download_bytes(self, url: str, max_length: int) -> bytes:
            fetched.append(url)
            data = served.get(url)
            if data is None:
                raise DownloadHTTPError("not found", 404)
            assert len(data) <= max_length
            return data

    monkeypatch.setattr(registry_module, "Updater", TrustedUpdater)
    monkeypatch.setattr(registry_module, "Urllib3Fetcher", ServedFetcher)
    root = tmp_path / "root.json"
    root.write_text("{}")
    client = TufRegistryClient(
        base_url=_PQ_BASE,
        cache_dir=tmp_path / "cache",
        embedded_root=root,
        timeout_seconds=1,
        max_stale_days=30,
        pq_root=_pq_root(),
    )
    return client, fetched


def test_registry_loads_without_a_policy_while_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, fetched = _pq_client(tmp_path, monkeypatch, {})
    assert client.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"
    # No usable policy: no companion is fetched at all.
    assert fetched == [f"{_PQ_BASE}pq/policy.json", f"{_PQ_BASE}pq/policy.json.mldsa"]


def test_registry_verifies_companions_when_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, fetched = _pq_client(tmp_path, monkeypatch, _pq_served(required=True))
    assert client.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"
    assert f"{_PQ_BASE}metadata/41.targets.json.mldsa" in fetched
    # The timestamp role is unassigned, so its companion is never fetched.
    assert f"{_PQ_BASE}metadata/90.timestamp.json.mldsa" not in fetched
    # A second refresh of the same bytes reuses the verified companions.
    fetched.clear()
    client.load_catalog(registry_model_cards)
    assert not [url for url in fetched if url.startswith(f"{_PQ_BASE}metadata/")]


def test_registry_refuses_a_missing_companion_once_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _pq_served(required=True)
    del served[f"{_PQ_BASE}metadata/41.targets.json.mldsa"]
    client, _ = _pq_client(tmp_path, monkeypatch, served)
    with pytest.raises(RegistryUnavailableError):
        client.load_catalog(registry_model_cards)


def test_registry_reports_a_missing_companion_while_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _pq_served(required=False)
    del served[f"{_PQ_BASE}metadata/41.targets.json.mldsa"]
    client, _ = _pq_client(tmp_path, monkeypatch, served)
    assert client.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"


def test_registry_keeps_requiring_after_the_policy_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _pq_served(required=True)
    client, _ = _pq_client(tmp_path, monkeypatch, served)
    client.load_catalog(registry_model_cards)
    served.clear()
    restarted, _ = _pq_client(tmp_path, monkeypatch, served)
    # The verified copy stays readable; no new metadata is accepted.
    assert restarted.load_catalog(registry_model_cards).snapshot_id == "snapshot_1_test"
    with pytest.raises(Exception, match="requires post-quantum"):
        restarted._create_refreshed_updater()


def test_registry_checks_the_timestamp_when_the_policy_assigns_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _pq_served(required=True, timestamp=True)
    del served[f"{_PQ_BASE}metadata/90.timestamp.json.mldsa"]
    client, _ = _pq_client(tmp_path, monkeypatch, served)
    with pytest.raises(RegistryUnavailableError):
        client.load_catalog(registry_model_cards)


def test_production_registry_client_carries_the_embedded_pq_root() -> None:
    expected_root = "b48220c12f236b496ebcc1eb9784a190a5b8d2245eca4ea89914c46ebf68d50a"
    if constants_module.SKULK_MODEL_REGISTRY_URL.rstrip("/") != (
        constants_module.FOXLIGHT_MODEL_REGISTRY_URL.rstrip("/")
    ):
        pytest.skip("test environment points at another registry")
    pq_root = model_cards_module._registry_client._pq_root
    assert pq_root is not None
    assert set(pq_root.trusted_keys()) == {expected_root}
