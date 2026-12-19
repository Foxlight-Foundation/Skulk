"""One package can opt into a bounded disk-backed load on a supporting host."""

import hashlib
from pathlib import Path

import pytest
from pydantic import JsonValue

from skulk.engines.descriptor import parse_engine_descriptor
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.master.placement import PlacementError, place_instance
from skulk.master.tests.conftest import create_node_memory, create_node_network
from skulk.master.tests.test_placement import place_instance_command
from skulk.shared.models.engine_memory_settings import engine_package_memory_settings
from skulk.shared.models.memory_estimate import estimate_shard_footprint
from skulk.shared.models.model_cards import (
    ArtifactBundleConfig,
    ArtifactBundleFile,
    ModelCard,
    ModelTask,
    PlacementCardConfig,
)
from skulk.shared.models.package_residency import (
    RESERVATION_READER,
    RESIDENCY_EXTENSION,
    file_reservation,
    inventory_digest,
)
from skulk.shared.topology import Topology
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.engine_packages import NodeEnginePackage
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.worker.shards import ShardMetadata

GIB = 1 << 30
NODE = NodeId("test")
TAG = "sample-metal"
BUILD = "a" * 64
OPTIONS = hashlib.sha256(b"{}").hexdigest()


def _card() -> ModelCard:
    files = tuple(
        ArtifactBundleFile(
            path=name, object_id="sha256:" + digest * 64, size_bytes=size * GIB
        )
        for name, digest, size in [
            ("matrix.bin", "1", 5),
            ("lookups.bin", "2", 7),
            ("metadata", "3", 1),
        ]
    )
    return ModelCard(
        model_id=ModelId("example/test"),
        source_revision="c" * 40,
        n_layers=1,
        hidden_size=32,
        supports_tensor=False,
        storage_size=Memory.from_bytes(12 * GIB),
        tasks=[ModelTask.TextGeneration],
        placement=PlacementCardConfig(compatible_backends=frozenset({"sample"})),
        registry_card_id="card_" + "c" * 52,
        registry_artifact_format="safetensors",
        artifact_bundle=ArtifactBundleConfig(
            bundle_id="bundle_" + "d" * 52, download_size=13 * GIB, files=files
        ),
    )


def _descriptor(card: ModelCard, **changes: JsonValue) -> dict[str, JsonValue]:
    bounds: dict[str, JsonValue] = dict(
        mode="unified_disk_rows",
        inventory=inventory_digest(card),
        weight="2" * 64,
        resident="1" * 64,
        context=8192,
        options=OPTIONS,
        revision="c" * 40,
        load=10 * GIB,
        steady=9 * GIB,
        scratch=GIB,
    )
    bounds.update(changes)
    return {
        "schema_version": 2,
        "operations": {"chat": {"features": ["text"], "max_parallel_streams": 1}},
        "artifact_formats": ["safetensors"],
        "allow_unlisted_architectures": True,
        "extensions": {RESIDENCY_EXTENSION: bounds},
    }


def _place(
    available: int,
    legacy: bool = False,
    management: NodeResources | None = None,
    /,
    **changes: JsonValue,
) -> ShardMetadata:
    card = _card()
    topology = Topology()
    topology.add_node(NODE)
    resources = NodeResources(
        backends=frozenset({TAG}),
        engine_builds={TAG: BUILD},
        hardware_classes=frozenset({"platform:darwin"})
        if legacy
        else frozenset({"platform:darwin", RESERVATION_READER}),
        engine_packages=(
            NodeEnginePackage(
                engine_id="foxlight.sample",
                backend_tag=TAG,
                lane="metal",
                build=BUILD,
                status="active",
                descriptor=_descriptor(card, **changes),
            ),
        ),
        engine_memory_settings={TAG: engine_package_memory_settings(2 * GIB)},
    )
    readers = {NODE: resources}
    if management is not None:
        peer = NodeId("management")
        topology.add_node(peer)
        readers[peer] = management
    cmd = place_instance_command(card).model_copy(
        update={"requested_context_tokens": 8192}
    )
    placements = place_instance(
        cmd,
        topology,
        {},
        {NODE: create_node_memory(available)},
        {NODE: create_node_network()},
        node_resources=readers,
    )
    from skulk.master.placement import add_instance_to_placements
    from skulk.master.placement_utils import reserve_system_ram_usage
    from skulk.shared.types.commands import CreateInstance
    from skulk.shared.types.common import CommandId

    assert resources.engine_memory_settings[TAG].file_reservation is None
    assert "fileReservation" not in resources.model_dump_json(by_alias=True)
    preview = next(iter(placements.values()))
    exact = CreateInstance(command_id=CommandId(), instance=preview)
    exact = CreateInstance.model_validate_json(exact.model_dump_json(by_alias=True))
    assert (
        add_instance_to_placements(
            exact,
            topology,
            {},
            {NODE: create_node_memory(available)},
            node_resources=readers,
        )
        == placements
    )
    if available == 10 * GIB:
        with pytest.raises(PlacementError):
            add_instance_to_placements(
                exact,
                topology,
                {},
                {NODE: create_node_memory(available - 1)},
                node_resources=readers,
            )
        budget = reserve_system_ram_usage(
            {NODE: create_node_memory(available)},
            placements,
            unreflected=set(placements),
        )
        assert budget[NODE].ram_available.in_bytes == 0
    instance = next(iter(placements.values()))
    return next(iter(instance.shard_assignments.runner_to_shard.values()))


def test_management_reader_required_for_preview_and_exact_placement() -> None:
    """An upgraded management peer preserves savings without providing compute."""
    old = NodeResources(participation="management", backends=frozenset())
    with pytest.raises(PlacementError):
        _place(10 * GIB, False, old)
    current = old.model_copy(
        update={"hardware_classes": frozenset({RESERVATION_READER})}
    )
    shard = _place(10 * GIB, False, current)
    assert shard.memory_settings and shard.memory_settings.file_reservation


def test_exact_limit_and_overrun() -> None:
    with pytest.raises(PlacementError, match="disk-backed"):
        _place(10 * GIB - 1)
    for available in (10 * GIB, 10 * GIB + 1):
        shard = _place(available)
        assert shard.memory_settings and shard.memory_settings.file_reservation
        assert shard.memory_settings.file_reservation.eligible == 7 * GIB
        assert shard.model_card.storage_size.in_bytes == 12 * GIB
        limits = shard.memory_settings.file_reservation.profile
        assert limits.covers("host", 10 * GIB, 9 * GIB)
        for load, steady in (
            (None, 1),
            (1, None),
            (1, 0),
            (0, 1),
            (10 * GIB + 1, 1),
            (1, 9 * GIB + 1),
        ):
            assert not limits.covers("host", load, steady)
        assert not limits.covers("gpu", 1, 1)
        assert (
            estimate_shard_footprint(
                shard.model_card,
                1.0,
                4096,
                resolved_backend=TAG,
                memory_settings=shard.memory_settings,
            ).in_bytes
            >= 14 * GIB
        )
        assert (
            estimate_shard_footprint(
                shard.model_card,
                1.0,
                8192,
                resolved_backend=TAG,
                memory_settings=shard.memory_settings,
            ).in_bytes
            == 10 * GIB
        )
    with pytest.raises(PlacementError):
        _place(14 * GIB, steady=15 * GIB)
    with pytest.raises(PlacementError):
        _place(6 * GIB, load=1, steady=1)


def test_only_complete_matching_profile_can_save_memory() -> None:
    card = _card()
    for changes in (
        dict(context=4096),
        dict(mode="mmap"),
        dict(weight="1" * 64),
        dict(weight="3" * 64),
        dict(options="a" * 64),
        dict(revision="d" * 40),
        dict(load=-1),
        dict(load=1 << 61),
        dict(steady=0),
        dict(inventory="1" * 64),
        dict(scratch=-2),
    ):
        with pytest.raises(PlacementError):
            _place(11 * GIB, **changes)
    descriptor = parse_engine_descriptor(canonical_json(_descriptor(card)))
    assert (
        file_reservation(
            descriptor,
            card,
            backend="sample-cuda",
            build=BUILD,
            context=8192,
            options=OPTIONS,
        )
        is None
    )
    assert (
        file_reservation(
            None, card, backend=TAG, build=BUILD, context=8192, options=OPTIONS
        )
        is None
    )


def test_mixed_version_and_disabled_are_conservative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(PlacementError):
        _place(11 * GIB, True)
    monkeypatch.setenv("SKULK_DISABLE_FILE_RESERVATIONS", "1")
    with pytest.raises(PlacementError):
        _place(11 * GIB)
    normal = _place(18 * GIB)
    assert normal.memory_settings and normal.memory_settings.file_reservation is None


def test_local_file_and_scratch_check(tmp_path: Path) -> None:
    from skulk.worker.runner.engine_package.residency import verify_file_inventory

    folder = tmp_path.resolve()
    data = b"model"
    weight = folder / "weights"
    weight.write_bytes(data)
    bundle = ArtifactBundleConfig(
        bundle_id="bundle_" + "d" * 52,
        download_size=len(data),
        files=(
            ArtifactBundleFile(
                path="weights",
                object_id="sha256:" + hashlib.sha256(data).hexdigest(),
                size_bytes=len(data),
            ),
        ),
    )
    verify_file_inventory(bundle, folder, folder, 1)
    with pytest.raises(RuntimeError, match="temporary disk"):
        verify_file_inventory(bundle, folder, folder, 1 << 60)
    weight.write_bytes(b"drift")
    with pytest.raises(RuntimeError, match="verification failed"):
        verify_file_inventory(bundle, folder, folder, 1)
    weight.unlink()
    with pytest.raises(RuntimeError, match="regular local files"):
        verify_file_inventory(bundle, folder, folder, 1)
