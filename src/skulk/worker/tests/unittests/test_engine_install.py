# pyright: reportPrivateUsage=false
"""On-demand engine installs: one shared job, each waiter released or failed once."""

import sys
import threading
import time
from pathlib import Path
from typing import cast

import anyio
import pytest
from anyio import to_thread

import skulk.facts as facts_module
import skulk.facts.inventory as inventory_module
import skulk.provisioning.audio_cpp_speech as speech_module
import skulk.provisioning.comfy as comfy_module
import skulk.provisioning.mlx_video as mlx_video_module
import skulk.provisioning.stable_diffusion_cpp as image_module
import skulk.provisioning.vllm_runtime as vllm_module
from skulk.facts.derive import BackendDerivation
from skulk.facts.testing import NVIDIA_A40, make_facts
from skulk.routing.router import get_node_id_keypair
from skulk.shared.types.commands import (
    FailInstance,
    ForwarderCommand,
    ForwarderDownloadCommand,
)
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.events import Event, IndexedEvent, TaskStatusUpdated
from skulk.shared.types.state import State
from skulk.shared.types.tasks import InstallEngine, TaskId, TaskStatus
from skulk.shared.types.worker.instances import Instance, InstanceId
from skulk.shared.types.worker.runners import RunnerId
from skulk.store.config import StagingNodeConfig
from skulk.store.model_store_client import ModelStoreClient
from skulk.utils.channels import Receiver, channel
from skulk.utils.task_group import TaskGroup
from skulk.worker.main import Worker, _EngineInstallJob
from skulk.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

_MODEL = ModelId("org/video")
_FIRST = InstanceId("instance-first")
_SECOND = InstanceId("instance-second")


def _worker(
    tmp_path: Path,
) -> tuple[Worker, Receiver[Event], Receiver[ForwarderCommand]]:
    _, indexed_receiver = channel[IndexedEvent]()
    event_sender, event_receiver = channel[Event]()
    command_sender, command_receiver = channel[ForwarderCommand]()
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
    instances: dict[InstanceId, Instance] = {}
    for instance_id in (_FIRST, _SECOND):
        runner_id = RunnerId(f"runner-{instance_id}")
        shard = get_pipeline_shard_metadata(model_id=_MODEL, device_rank=0, world_size=1)
        instances[instance_id] = get_mlx_ring_instance(
            instance_id=instance_id,
            model_id=_MODEL,
            node_to_runner={worker.node_id: runner_id},
            runner_to_shard={runner_id: shard},
        )
    worker.state = State(instances=instances)
    worker._on_demand_backends = frozenset({"comfy", "comfy-cuda"})
    return worker, event_receiver, command_receiver


class _StartRecorder:
    """Records what the worker would start in its task group."""

    def __init__(self) -> None:
        self.started: list[object] = []

    def start_soon(self, function: object, *args: object) -> None:
        self.started.append((function, args))


def _record_starts(worker: Worker) -> _StartRecorder:
    recorder = _StartRecorder()
    worker._tg = cast(TaskGroup, cast(object, recorder))
    return recorder


def _statuses(events: Receiver[Event]) -> list[tuple[TaskId, TaskStatus]]:
    return [
        (event.task_id, event.task_status)
        for event in events.collect()
        if isinstance(event, TaskStatusUpdated)
    ]


def _derivation_after_install(*, installed: bool) -> BackendDerivation:
    tags = frozenset({"comfy", "comfy-cuda"})
    return BackendDerivation(
        backends=tags, on_demand_backends=frozenset() if installed else tags
    )


async def test_native_video_waiters_are_bound_to_exact_build(tmp_path: Path) -> None:
    worker, _, _ = _worker(tmp_path)
    recorder = _record_starts(worker)
    first = InstallEngine(instance_id=_FIRST, engine="mlx_video", resolved_backend="mlx_video-metal", expected_build="build-a")
    second = InstallEngine(instance_id=_SECOND, engine="mlx_video", resolved_backend="mlx_video-metal", expected_build="build-a")
    await worker._start_engine_install(first)
    await worker._start_engine_install(second)
    assert len(recorder.started) == 1
    assert len(worker._engine_install_jobs[("mlx_video", "mlx_video-metal", "build-a")].waiters) == 2
    await worker._start_engine_install(InstallEngine(instance_id=InstanceId("another-build"), engine="mlx_video", resolved_backend="mlx_video-metal", expected_build="build-b"))
    assert len(recorder.started) == 2


@pytest.mark.parametrize("actual_build", ["expected-build", "different-build"])
async def test_native_video_install_publishes_only_verified_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, actual_build: str) -> None:
    worker, events, _ = _worker(tmp_path)
    facts = make_facts(platform="darwin").model_copy(update={"mlx_video_build_identity": actual_build})
    monkeypatch.setattr(facts_module, "current_node_facts", lambda: facts)
    monkeypatch.setattr(facts_module, "refresh_node_facts", lambda: facts)
    monkeypatch.setattr(facts_module, "current_backend_derivation", lambda: BackendDerivation(backends=frozenset({"mlx_video-metal"})))
    installed: list[tuple[str, str]] = []
    def install(backend: str, expected_build: str, *, stop: threading.Event) -> Path:
        installed.append((backend, expected_build))
        return tmp_path
    monkeypatch.setattr(mlx_video_module, "install_mlx_video", install)
    task = TaskId("native-install-task")
    job = _EngineInstallJob(engine="mlx_video", resolved_backend="mlx_video-metal", expected_build="expected-build", waiters={_FIRST: task})
    await worker._run_engine_install(job)
    assert installed == [("mlx_video-metal", "expected-build")]
    assert job.succeeded == (actual_build == "expected-build")
    assert _statuses(events) == [(task, TaskStatus.Complete if job.succeeded else TaskStatus.Failed)]


@pytest.fixture
def node_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = make_facts(gpus=(NVIDIA_A40,), comfy_on_demand_variants=("cuda",))
    monkeypatch.setattr(facts_module, "current_node_facts", lambda: facts)
    monkeypatch.setattr(facts_module, "refresh_node_facts", lambda: facts)


async def test_waiting_instances_share_one_install(tmp_path: Path) -> None:
    worker, events, _ = _worker(tmp_path)
    recorder = _record_starts(worker)
    first = InstallEngine(instance_id=_FIRST, engine="comfy")
    second = InstallEngine(instance_id=_SECOND, engine="comfy")

    await worker._start_engine_install(first)
    await worker._start_engine_install(second)

    assert len(recorder.started) == 1
    job = worker._engine_install_jobs["comfy"]
    assert job.waiters == {_FIRST: first.task_id, _SECOND: second.task_id}
    assert _statuses(events) == [
        (first.task_id, TaskStatus.Running),
        (second.task_id, TaskStatus.Running),
    ]


async def test_vllm_waiters_share_the_same_exact_runtime_job(tmp_path: Path) -> None:
    """Concurrent model placements must not duplicate a multi-gigabyte install."""
    worker, _, _ = _worker(tmp_path)
    recorder = _record_starts(worker)
    first = InstallEngine(instance_id=_FIRST, engine="vllm", resolved_backend="vllm-cuda", expected_build="recipe")
    second = InstallEngine(instance_id=_SECOND, engine="vllm", resolved_backend="vllm-cuda", expected_build="recipe")
    await worker._start_engine_install(first)
    await worker._start_engine_install(second)
    assert len(recorder.started) == 1
    job = worker._engine_install_jobs[("vllm", "vllm-cuda", "recipe")]
    assert job.waiters == {_FIRST: first.task_id, _SECOND: second.task_id}


@pytest.mark.usefixtures("node_facts")
@pytest.mark.parametrize("succeeds", [True, False])
async def test_vllm_install_releases_or_fails_all_waiters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, succeeds: bool
) -> None:
    """Readiness and safe step-specific failures must reach every waiting model."""
    worker, events, commands = _worker(tmp_path)

    def install(_facts: object, *, expected_build: str | None, **_kwargs: object) -> Path:
        assert expected_build == "recipe"
        if not succeeds:
            raise vllm_module.VllmInstallError("the GPU check", "private installer diagnostics")
        return tmp_path

    monkeypatch.setattr(vllm_module, "install_vllm_on_demand", install)
    monkeypatch.setattr(facts_module, "current_backend_derivation", lambda: BackendDerivation(backends=frozenset({"vllm", "vllm-cuda"})))
    first, second = TaskId("task-first"), TaskId("task-second")
    job = _EngineInstallJob(engine="vllm", resolved_backend="vllm-cuda", expected_build="recipe", waiters={_FIRST: first, _SECOND: second})
    await worker._run_engine_install(job)
    status = TaskStatus.Complete if succeeds else TaskStatus.Failed
    assert job.finished and job.succeeded == succeeds
    assert _statuses(events) == [(first, status), (second, status)]
    failures = [forwarded.command for forwarded in commands.collect() if isinstance(forwarded.command, FailInstance)]
    assert len(failures) == (0 if succeeds else 2)
    for failure in failures:
        assert failure.error_code == "engine_install_failed"
        assert "the GPU check failed" in failure.error_message
        assert "private installer diagnostics" not in failure.error_message


@pytest.mark.usefixtures("node_facts")
async def test_a_finished_install_releases_every_waiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, events, commands = _worker(tmp_path)
    install_requests: list[object] = []

    def install(facts: object, **_kwargs: object) -> Path:
        install_requests.append(facts)
        return tmp_path

    monkeypatch.setattr(comfy_module, "install_comfy_on_demand", install)
    monkeypatch.setattr(
        facts_module,
        "current_backend_derivation",
        lambda: _derivation_after_install(installed=True),
    )
    first, second = TaskId("task-first"), TaskId("task-second")
    job = _EngineInstallJob(engine="comfy", waiters={_FIRST: first, _SECOND: second})

    await worker._run_engine_install(job)

    assert job.finished and job.succeeded and len(install_requests) == 1
    assert worker._on_demand_backends == frozenset()
    assert _statuses(events) == [(first, TaskStatus.Complete), (second, TaskStatus.Complete)]
    assert commands.collect() == []

    # A placement that arrives after the install is released at once.
    recorder = _record_starts(worker)
    worker._engine_install_jobs["comfy"] = job
    late = InstallEngine(instance_id=InstanceId("instance-late"), engine="comfy")
    await worker._start_engine_install(late)
    assert recorder.started == []
    assert _statuses(events) == [
        (late.task_id, TaskStatus.Running),
        (late.task_id, TaskStatus.Complete),
    ]


@pytest.mark.usefixtures("node_facts")
async def test_a_failed_install_gives_each_waiter_up_with_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, events, commands = _worker(tmp_path)

    def refuse(_facts: object, **_kwargs: object) -> Path:
        raise comfy_module.ComfyInstallError("the disk-space check", "2.0 GB free")

    monkeypatch.setattr(comfy_module, "install_comfy_on_demand", refuse)
    first, second = TaskId("task-first"), TaskId("task-second")
    job = _EngineInstallJob(engine="comfy", waiters={_FIRST: first, _SECOND: second})

    await worker._run_engine_install(job)

    assert job.finished and not job.succeeded
    assert _statuses(events) == [(first, TaskStatus.Failed), (second, TaskStatus.Failed)]
    failures = [
        forwarded.command
        for forwarded in commands.collect()
        if isinstance(forwarded.command, FailInstance)
    ]
    assert [failure.instance_id for failure in failures] == [_FIRST, _SECOND]
    for failure in failures:
        assert failure.error_code == "engine_install_failed"
        assert "the disk-space check failed" in failure.error_message
        # Installer detail stays in the log; durable state gets guidance only.
        assert "2.0 GB free" not in failure.error_message
    assert worker._on_demand_backends == frozenset({"comfy", "comfy-cuda"})

    # A new placement gets a fresh attempt rather than the old failure.
    recorder = _record_starts(worker)
    worker._engine_install_jobs["comfy"] = job
    await worker._start_engine_install(
        InstallEngine(instance_id=InstanceId("instance-retry"), engine="comfy")
    )
    assert len(recorder.started) == 1
    assert worker._engine_install_jobs["comfy"] is not job


@pytest.mark.usefixtures("node_facts")
async def test_an_install_the_node_does_not_report_as_usable_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, events, commands = _worker(tmp_path)
    def install(_facts: object, **_kwargs: object) -> Path:
        return tmp_path

    monkeypatch.setattr(comfy_module, "install_comfy_on_demand", install)
    monkeypatch.setattr(
        facts_module,
        "current_backend_derivation",
        lambda: _derivation_after_install(installed=False),
    )
    task = TaskId("task-first")
    job = _EngineInstallJob(engine="comfy", waiters={_FIRST: task})

    await worker._run_engine_install(job)

    assert not job.succeeded
    assert _statuses(events) == [(task, TaskStatus.Failed)]
    failures = [forwarded.command for forwarded in commands.collect()]
    assert len(failures) == 1 and isinstance(failures[0], FailInstance)
    assert "the engine check failed" in failures[0].error_message


@pytest.mark.usefixtures("node_facts")
async def test_retained_native_build_can_be_ready_while_default_is_on_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact native preparation, rather than global default facts, releases a waiter."""
    worker, events, commands = _worker(tmp_path)
    prepared: list[tuple[str, str]] = []

    def install(backend: str, build: str, _classes: frozenset[str], *,
                stop: threading.Event) -> Path:
        assert not stop.is_set()
        prepared.append((backend, build))
        return tmp_path / "verified-retained-server"

    backend = "stable_diffusion_cpp-cuda"
    monkeypatch.setattr(image_module, "install_native_image", install)
    monkeypatch.setattr(facts_module, "current_backend_derivation", lambda: BackendDerivation(
        backends=frozenset({backend}), on_demand_backends=frozenset({backend})))
    task = TaskId("retained-install")
    job = _EngineInstallJob(engine="stable_diffusion_cpp", resolved_backend=backend,
                           expected_build="retained-build", waiters={_FIRST: task})
    await worker._run_engine_install(job)
    assert prepared == [(backend, "retained-build")]
    assert job.succeeded and job.finished
    assert _statuses(events) == [(task, TaskStatus.Complete)]
    assert worker._on_demand_backends == frozenset({backend})
    assert commands.collect() == []


def test_a_runner_that_finds_no_engine_is_terminal_for_its_instance() -> None:
    from types import SimpleNamespace

    from skulk.shared.backends import ENGINE_UNAVAILABLE_FAILURE_MARKER
    from skulk.shared.types.worker.runners import RunnerFailed
    from skulk.worker.main import engine_unavailable_live_instances
    from skulk.worker.runner.runner_supervisor import RunnerSupervisor

    def supervisor(instance_id: str, message: str) -> object:
        return SimpleNamespace(
            bound_instance=SimpleNamespace(instance=SimpleNamespace(instance_id=instance_id)),
            shard_metadata=SimpleNamespace(model_card=SimpleNamespace(model_id="org/video")),
            status=RunnerFailed(error_message=message),
        )

    missing = f"{ENGINE_UNAVAILABLE_FAILURE_MARKER}: no managed install"
    runners = cast(
        "dict[RunnerId, RunnerSupervisor]",
        cast(
            object,
            {
                "runner-a": supervisor("instance-a", missing),
                "runner-b": supervisor("instance-b", "ordinary crash"),
                "runner-c": supervisor("instance-gone", missing),
            },
        ),
    )
    assert engine_unavailable_live_instances(
        runners, {InstanceId("instance-a"), InstanceId("instance-b")}
    ) == [("instance-a", "org/video", missing)]


@pytest.mark.usefixtures("node_facts")
async def test_a_worker_shutting_down_ends_the_install_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A master change replaces the worker; the install must not hold that up."""
    worker, events, commands = _worker(tmp_path)
    started = threading.Event()
    finished = threading.Event()
    outcome: list[str] = []

    def install(
        _facts: object, *, run: comfy_module.Runner, **_kwargs: object
    ) -> Path:
        started.set()
        try:
            run(
                [sys.executable, "-c", "import time; time.sleep(120)"],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
                env=None,
            )
            outcome.append("finished")
        except comfy_module.ComfyInstallCancelledError:
            outcome.append("stopped")
            raise
        finally:
            finished.set()
        return tmp_path

    monkeypatch.setattr(comfy_module, "install_comfy_on_demand", install)
    job = _EngineInstallJob(engine="comfy", waiters={_FIRST: TaskId("task-first")})

    began = time.monotonic()
    async with anyio.create_task_group() as group:
        group.start_soon(worker._run_engine_install, job)
        assert await to_thread.run_sync(started.wait, 30)
        group.cancel_scope.cancel()
    assert time.monotonic() - began < 30
    assert await to_thread.run_sync(finished.wait, 30)
    assert outcome == ["stopped"]
    # The waiters are left for the next worker, which plans the install again.
    assert not job.finished
    assert events.collect() == [] and commands.collect() == []


async def test_comfy_overlay_waiters_never_share_different_builds(tmp_path: Path) -> None:
    """Base installation and each exact overlay have separate completion gates."""
    worker, _, _ = _worker(tmp_path)
    recorder = _record_starts(worker)
    first = InstallEngine(instance_id=_FIRST, engine="comfy", resolved_backend="comfy-cuda", expected_build="overlay-a")
    second = InstallEngine(instance_id=_SECOND, engine="comfy", resolved_backend="comfy-cuda", expected_build="overlay-a")
    await worker._start_engine_install(first)
    await worker._start_engine_install(second)
    assert len(recorder.started) == 1
    assert len(worker._engine_install_jobs[("comfy", "comfy-cuda", "overlay-a")].waiters) == 2
    await worker._start_engine_install(InstallEngine(instance_id=InstanceId("other-build"), engine="comfy", resolved_backend="comfy-cuda", expected_build="overlay-b"))
    await worker._start_engine_install(InstallEngine(instance_id=InstanceId("base"), engine="comfy"))
    assert len(recorder.started) == 3


_PACKAGE_TAG = "tensorfold-rocm"
_PACKAGE_BUILD = "d" * 64


def test_an_install_task_names_a_built_in_engine_or_a_package() -> None:
    assert InstallEngine(instance_id=_FIRST, engine="vllm").engine == "vllm"
    assert InstallEngine(instance_id=_FIRST, engine="tensorfold").engine == "tensorfold"
    for bad in ("Tensor Fold", "tensorfold-rocm", "", "x" * 65):
        with pytest.raises(ValueError):
            InstallEngine(instance_id=_FIRST, engine=bad)


def test_a_shard_waits_for_a_package_its_node_has_yet_to_install() -> None:
    from skulk.worker.plan import awaited_engine, awaited_engine_package

    shard = get_pipeline_shard_metadata(
        model_id=_MODEL, device_rank=0, world_size=1
    ).model_copy(update={"resolved_backend": _PACKAGE_TAG})
    built_in = shard.model_copy(update={"resolved_backend": "vllm-cuda"})
    offered = frozenset({_PACKAGE_TAG, "vllm", "vllm-cuda"})

    assert awaited_engine_package(shard, offered) == "tensorfold"
    assert awaited_engine_package(shard, frozenset()) is None
    # Built-in engines keep their own path, and a package never takes it.
    assert awaited_engine_package(built_in, offered) is None
    assert awaited_engine(shard, offered) is None
    assert awaited_engine(built_in, offered) == "vllm"


async def test_package_waiters_are_bound_to_the_exact_build(tmp_path: Path) -> None:
    worker, _, _ = _worker(tmp_path)
    recorder = _record_starts(worker)

    def task(instance: InstanceId, build: str) -> InstallEngine:
        return InstallEngine(
            instance_id=instance,
            engine="tensorfold",
            resolved_backend=_PACKAGE_TAG,
            expected_build=build,
        )

    await worker._start_engine_install(task(_FIRST, _PACKAGE_BUILD))
    await worker._start_engine_install(task(_SECOND, _PACKAGE_BUILD))
    await worker._start_engine_install(task(InstanceId("other-build"), "e" * 64))

    assert len(recorder.started) == 2


@pytest.mark.usefixtures("node_facts")
@pytest.mark.parametrize(
    ("held_build", "installs", "succeeds"),
    [
        (_PACKAGE_BUILD, True, True),
        ("e" * 64, True, False),
        (_PACKAGE_BUILD, False, False),
    ],
)
async def test_a_package_install_releases_or_fails_every_waiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    held_build: str,
    installs: bool,
    succeeds: bool,
) -> None:
    """Success needs the node to hold exactly the build the placement named."""
    import skulk.engines.on_demand as on_demand_module

    worker, events, commands = _worker(tmp_path)
    worker._on_demand_backends = frozenset({_PACKAGE_TAG})
    asked: list[tuple[str, str]] = []

    def install(backend: str, build: str, _facts: object, **_kwargs: object) -> None:
        asked.append((backend, build))
        if not installs:
            raise on_demand_module.EnginePackageInstallError(
                "the package download", "private installer diagnostics"
            )

    monkeypatch.setattr(on_demand_module, "install_engine_package_on_demand", install)
    monkeypatch.setattr(
        facts_module,
        "refresh_node_facts",
        lambda: make_facts(gpus=(NVIDIA_A40,)).model_copy(
            update={"engine_package_builds": {_PACKAGE_TAG: held_build}}
        ),
    )
    monkeypatch.setattr(
        facts_module,
        "current_backend_derivation",
        lambda: BackendDerivation(backends=frozenset({_PACKAGE_TAG})),
    )
    first, second = TaskId("task-first"), TaskId("task-second")
    job = _EngineInstallJob(
        engine="tensorfold",
        resolved_backend=_PACKAGE_TAG,
        expected_build=_PACKAGE_BUILD,
        waiters={_FIRST: first, _SECOND: second},
    )

    await worker._run_engine_install(job)

    assert asked == [(_PACKAGE_TAG, _PACKAGE_BUILD)]
    status = TaskStatus.Complete if succeeds else TaskStatus.Failed
    assert job.finished and job.succeeded == succeeds
    assert _statuses(events) == [(first, status), (second, status)]
    assert worker._on_demand_backends == (
        frozenset() if succeeds else frozenset({_PACKAGE_TAG})
    )
    failures = [
        forwarded.command
        for forwarded in commands.collect()
        if isinstance(forwarded.command, FailInstance)
    ]
    assert len(failures) == (0 if succeeds else 2)
    for failure in failures:
        assert failure.error_code == "engine_install_failed"
        assert "tensorfold engine package" in failure.error_message
        assert "private installer diagnostics" not in failure.error_message


@pytest.mark.usefixtures("node_facts")
async def test_a_package_placement_without_its_build_fails_before_any_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import skulk.engines.on_demand as on_demand_module

    worker, events, _ = _worker(tmp_path)

    def install(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("nothing may be fetched")

    monkeypatch.setattr(on_demand_module, "install_engine_package_on_demand", install)
    first = TaskId("task-first")
    job = _EngineInstallJob(
        engine="tensorfold", resolved_backend=_PACKAGE_TAG, waiters={_FIRST: first}
    )

    await worker._run_engine_install(job)

    assert job.finished and not job.succeeded
    assert _statuses(events) == [(first, TaskStatus.Failed)]


@pytest.mark.parametrize(
    ("installed_build", "install_fails", "expected_step"),
    [
        ("placed-build", False, None),
        ("another-build", False, "the engine check"),
        (None, False, "the engine check"),
        ("placed-build", True, "the download"),
    ],
)
@pytest.mark.usefixtures("node_facts")
async def test_speech_lane_install_is_judged_by_its_own_lane_and_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    installed_build: str | None,
    install_fails: bool,
    expected_step: str | None,
) -> None:
    """Another lane still on offer does not fail the lane that was installed."""
    worker, events, commands = _worker(tmp_path)
    requested: list[tuple[str | None, str | None]] = []

    def install(resolved_backend: str | None, expected_build: str | None) -> Path:
        requested.append((resolved_backend, expected_build))
        if install_fails:
            raise speech_module.AudioCppSpeechInstallError(
                "the download", "private installer diagnostics"
            )
        return tmp_path

    def builds(_backends: object, _facts: object) -> dict[str, str]:
        if installed_build is None:
            return {}
        return {"audio_cpp_speech-vulkan": installed_build}

    monkeypatch.setattr(speech_module, "install_audio_cpp_speech_on_demand", install)
    monkeypatch.setattr(inventory_module, "engine_build_inventory", builds)
    # The CPU lane of the same engine is still only on offer.
    monkeypatch.setattr(
        facts_module,
        "current_backend_derivation",
        lambda: BackendDerivation(
            backends=frozenset(
                {"audio_cpp_speech", "audio_cpp_speech-vulkan", "audio_cpp_speech-cpu"}
            ),
            on_demand_backends=frozenset({"audio_cpp_speech-cpu"}),
        ),
    )
    task = TaskId("speech-install-task")
    job = _EngineInstallJob(
        engine="audio_cpp_speech",
        resolved_backend="audio_cpp_speech-vulkan",
        expected_build="placed-build",
        waiters={_FIRST: task},
    )

    await worker._run_engine_install(job)

    assert requested == [("audio_cpp_speech-vulkan", "placed-build")]
    assert job.succeeded == (expected_step is None)
    assert _statuses(events) == [
        (task, TaskStatus.Complete if expected_step is None else TaskStatus.Failed)
    ]
    failures = [
        forwarded.command
        for forwarded in commands.collect()
        if isinstance(forwarded.command, FailInstance)
    ]
    assert len(failures) == (0 if expected_step is None else 1)
    for failure in failures:
        assert failure.error_code == "engine_install_failed"
        assert "speech engine" in failure.error_message
        assert f"{expected_step} failed" in failure.error_message
        assert "private installer diagnostics" not in failure.error_message
