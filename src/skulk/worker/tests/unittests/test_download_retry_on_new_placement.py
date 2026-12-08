# pyright: reportPrivateUsage=false
"""A new placement tries a download again after an earlier placement's failure."""

from pathlib import Path

import anyio
import pytest

from skulk.download.tests.test_explicit_retry import (
    _harness as download_harness,
)
from skulk.download.tests.test_explicit_retry import (
    _idle as coordinator_idle,
)
from skulk.download.tests.test_explicit_retry import (
    _terminal as terminal_outcome,
)
from skulk.routing.router import get_node_id_keypair
from skulk.shared.types.commands import (
    ForwarderCommand,
    ForwarderDownloadCommand,
    RetryDownload,
    StartDownload,
)
from skulk.shared.types.common import ModelId, NodeId, SystemId
from skulk.shared.types.events import Event, IndexedEvent
from skulk.shared.types.state import State
from skulk.shared.types.tasks import DownloadModel
from skulk.shared.types.worker.downloads import DownloadCompleted, DownloadFailed
from skulk.shared.types.worker.instances import Instance, InstanceId
from skulk.shared.types.worker.runners import RunnerId
from skulk.shared.types.worker.shards import ShardMetadata
from skulk.store.config import StagingNodeConfig
from skulk.store.model_store_client import ModelStoreClient
from skulk.utils.channels import channel
from skulk.worker.main import Worker, download_start_command
from skulk.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

_MODEL = ModelId("org/model")
_FIRST = InstanceId("instance-first")
_SECOND = InstanceId("instance-second")


def _shard() -> ShardMetadata:
    return get_pipeline_shard_metadata(model_id=_MODEL, device_rank=0, world_size=1)


def _worker(tmp_path: Path, *instance_ids: InstanceId) -> Worker:
    """A worker whose cluster state holds one placement per given instance."""
    _, indexed_receiver = channel[IndexedEvent]()
    event_sender, _ = channel[Event]()
    command_sender, _ = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    worker = Worker(
        node_id=NodeId(get_node_id_keypair().to_node_id()),
        event_receiver=indexed_receiver,
        event_sender=event_sender,
        command_sender=command_sender,
        download_command_sender=download_sender,
        store_client=ModelStoreClient(store_host="store.local"),
        staging_config=StagingNodeConfig(node_cache_path=str(tmp_path)),
    )
    worker.state = State(instances=_placements(worker.node_id, *instance_ids))
    return worker


def _placements(
    node_id: NodeId, *instance_ids: InstanceId
) -> dict[InstanceId, Instance]:
    placements: dict[InstanceId, Instance] = {}
    for instance_id in instance_ids:
        runner_id = RunnerId(f"runner-{instance_id}")
        placements[instance_id] = get_mlx_ring_instance(
            instance_id=instance_id,
            model_id=_MODEL,
            node_to_runner={node_id: runner_id},
            runner_to_shard={runner_id: _shard()},
        )
    return placements


def _task(instance_id: InstanceId, shard: ShardMetadata | None = None) -> DownloadModel:
    return DownloadModel(instance_id=instance_id, shard_metadata=shard or _shard())


def test_only_a_first_request_is_a_retry() -> None:
    """The request kind is decided by whether the placement asked before."""
    node_id = NodeId("node")
    first = download_start_command(node_id, _shard(), first_for_instance=True)
    later = download_start_command(node_id, _shard(), first_for_instance=False)

    assert type(first) is RetryDownload
    assert type(later) is StartDownload
    assert first.target_node_id == later.target_node_id == node_id
    assert first.shard_metadata == later.shard_metadata == _shard()


def test_each_placement_retries_once_then_asks_plainly(tmp_path: Path) -> None:
    """A placement's repeats stay plain starts; another placement retries."""
    worker = _worker(tmp_path, _FIRST, _SECOND)

    assert type(worker._download_request_for(_task(_FIRST))) is RetryDownload
    assert type(worker._download_request_for(_task(_FIRST))) is StartDownload
    assert type(worker._download_request_for(_task(_FIRST))) is StartDownload
    assert type(worker._download_request_for(_task(_SECOND))) is RetryDownload
    assert type(worker._download_request_for(_task(_SECOND))) is StartDownload
    assert type(worker._download_request_for(_task(_FIRST))) is StartDownload


def test_a_placement_that_left_is_forgotten(tmp_path: Path) -> None:
    """The record holds only placements the node still knows."""
    worker = _worker(tmp_path, _FIRST, _SECOND)
    worker._download_request_for(_task(_FIRST))
    worker._download_request_for(_task(_SECOND))
    assert worker._download_requested_instances == {_FIRST, _SECOND}

    worker.state = State(instances=_placements(worker.node_id, _SECOND))
    worker._download_request_for(_task(_SECOND))

    assert worker._download_requested_instances == {_SECOND}


async def test_a_new_launch_downloads_after_an_earlier_launch_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The node's remembered failure fails one placement, not the next one.

    The downloader refuses once (as a full disk does) and then succeeds. The
    first placement's requests go to the real coordinator: its first one
    fails, and its repeats replay that failure without another attempt. The
    second placement's first request downloads.
    """
    harness = download_harness(tmp_path, monkeypatch)
    worker = _worker(tmp_path / "worker", _FIRST, _SECOND)
    worker.node_id = harness.coordinator.node_id

    async def request(instance_id: InstanceId) -> None:
        await harness.commands.send(
            ForwarderDownloadCommand(
                origin=SystemId(),
                command=worker._download_request_for(
                    _task(instance_id, harness.shard)
                ),
            )
        )

    with anyio.fail_after(6):
        async with harness.coordinator._tg:
            harness.coordinator._tg.start_soon(harness.coordinator._command_processor)
            await request(_FIRST)
            failed = await terminal_outcome(harness)
            assert isinstance(failed, DownloadFailed)
            await coordinator_idle(harness)

            for _ in range(3):
                await request(_FIRST)
                assert await terminal_outcome(harness) == failed
            assert harness.downloader.calls == 1

            await request(_SECOND)
            completed = await terminal_outcome(harness)
            assert isinstance(completed, DownloadCompleted)
            assert completed.attempt_id != failed.attempt_id
            assert harness.downloader.calls == 2
            harness.coordinator._tg.cancel_tasks()
