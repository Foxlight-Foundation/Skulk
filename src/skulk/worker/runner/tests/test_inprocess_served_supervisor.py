"""Tests for zero-pickle local_mp_channel and in-process served runner supervision."""

from __future__ import annotations

import multiprocessing as mp
import threading
from typing import cast

import anyio
import pytest
from anyio import ClosedResourceError, EndOfStream

from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import Event, RunnerStatusUpdated
from skulk.shared.types.memory import Memory
from skulk.shared.types.tasks import Task, TaskId
from skulk.shared.types.worker.instances import (
    BoundInstance,
    InstanceId,
    MlxRingInstance,
)
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerIdle,
    ShardAssignments,
)
from skulk.shared.types.worker.shards import (
    PipelineShardMetadata,
    RpcDonorShardMetadata,
)
from skulk.utils.channels import MpReceiver, MpSender, channel, local_mp_channel
from skulk.worker.runner.runner_supervisor import (
    InProcessRunnerHandle,
    RunnerSupervisor,
    inprocess_served_engine,
)


def _bound_instance(
    resolved_backend: str | None,
    *,
    donor: bool = False,
    tasks: list[ModelTask] | None = None,
) -> BoundInstance:
    runner_id = RunnerId("runner-1")
    node_id = NodeId("node-1")
    resolved_tasks = tasks or [ModelTask.TextGeneration]
    media_task = any(
        t in (ModelTask.TextToMusic, ModelTask.TextToVideo, ModelTask.TextToImage)
        for t in resolved_tasks
    )
    if media_task:
        card = ModelCard.model_construct(
            model_id=ModelId("test/model"),
            storage_size=Memory.from_mb(100),
            n_layers=4,
            hidden_size=256,
            supports_tensor=False,
            tasks=resolved_tasks,
            speech=None,
            music=None,
            video=None,
            image=None,
            separation=None,
        )
        shard = PipelineShardMetadata.model_construct(
            model_card=card,
            device_rank=0,
            world_size=1,
            start_layer=0,
            end_layer=4,
            n_layers=4,
            resolved_backend=resolved_backend,
        )
        instance = MlxRingInstance.model_construct(
            instance_id=InstanceId("inst-1"),
            shard_assignments=ShardAssignments.model_construct(
                model_id=card.model_id,
                runner_to_shard={runner_id: shard},
                node_to_runner={node_id: runner_id},
            ),
            hosts_by_node={},
            ephemeral_port=50000,
        )
        return BoundInstance.model_construct(
            instance=instance,
            bound_runner_id=runner_id,
            bound_node_id=node_id,
        )
    card = ModelCard(
        model_id=ModelId("test/model"),
        storage_size=Memory.from_mb(100),
        n_layers=4,
        hidden_size=256,
        supports_tensor=False,
        tasks=resolved_tasks,
    )
    shard = (
        RpcDonorShardMetadata(
            model_card=card,
            device_rank=1,
            world_size=2,
            start_layer=0,
            end_layer=4,
            n_layers=4,
            resolved_backend=resolved_backend,
        )
        if donor
        else PipelineShardMetadata(
            model_card=card,
            device_rank=0,
            world_size=1,
            start_layer=0,
            end_layer=4,
            n_layers=4,
            resolved_backend=resolved_backend,
        )
    )
    node_id = NodeId("node-1")
    runner_id = RunnerId("runner-1")
    instance = MlxRingInstance(
        instance_id=InstanceId("inst-1"),
        shard_assignments=ShardAssignments(
            model_id=card.model_id,
            runner_to_shard={runner_id: shard},
            node_to_runner={node_id: runner_id},
        ),
        hosts_by_node={},
        ephemeral_port=50000,
    )
    return BoundInstance(
        instance=instance,
        bound_runner_id=runner_id,
        bound_node_id=node_id,
    )


async def test_local_mp_channel_round_trip_and_eof() -> None:
    sender, receiver = local_mp_channel[int](max_buffer_size=8)
    for i in range(5):
        sender.send(i)
    sender.close()
    got: list[int] = []
    with receiver:
        async for item in receiver:
            got.append(item)
    assert got == [0, 1, 2, 3, 4]
    with pytest.raises((ClosedResourceError, EndOfStream)):
        receiver.receive_nowait()


def test_inprocess_served_engine_selection_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-vulkan"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "llama_server"
    )
    assert (
        inprocess_served_engine(
            _bound_instance("vllm-cuda"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "vllm"
    )
    # Embeddings served via llama_server-metal also run in-process.
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-metal", tasks=[ModelTask.TextEmbedding]),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "llama_server"
    )
    # RPC donors, audio_cpp music, stable_diffusion_cpp image, and comfy video also run in-process.
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-vulkan", donor=True),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "rpc_donor"
    )
    assert (
        inprocess_served_engine(
            _bound_instance("audio_cpp-vulkan", tasks=[ModelTask.TextToMusic]),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "audio_cpp"
    )
    assert (
        inprocess_served_engine(
            _bound_instance("comfy-cuda", tasks=[ModelTask.TextToVideo]),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        == "comfy"
    )
    # Native image (file-locked weight repacking), MLX video, MLX, llama_cpp,
    # native music, unstamped shards, and pluggable engines stay on mp.Process.
    assert (
        inprocess_served_engine(
            _bound_instance("stable_diffusion_cpp-cuda", tasks=[ModelTask.TextToImage]),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance("mlx_video-metal", tasks=[ModelTask.TextToVideo]),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance("mlx-metal"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance("llama_cpp-vulkan"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance(None),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    assert (
        inprocess_served_engine(
            _bound_instance("pkg_strata-cuda"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )
    # Operator opt-out disables in-process supervision cleanly.
    monkeypatch.setenv("SKULK_INPROCESS_SERVED_RUNNERS", "0")
    assert (
        inprocess_served_engine(
            _bound_instance("llama_server-vulkan"),
            separation_context=None,
            native_music_context=None,
            engine_package_awaited=False,
        )
        is None
    )


async def test_supervisor_runs_llama_server_in_process_and_tears_down_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RunnerSupervisor uses _InProcessRunnerHandle without spawning mp.Process."""
    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    teardown_called = threading.Event()
    started_thread_id: list[int] = []

    class _FakeLlamaServerRunner:
        def __init__(
            self,
            bound_instance: BoundInstance,
            event_sender: MpSender[Event],
            task_receiver: MpReceiver[Task],
            cancel_receiver: MpReceiver[TaskId],
            context_token_limit: int | None = None,
        ) -> None:
            del cancel_receiver, context_token_limit
            self._bound = bound_instance
            self._events = event_sender
            self._tasks = task_receiver
            self._events.send(
                RunnerStatusUpdated(
                    runner_id=bound_instance.bound_runner_id,
                    runner_status=RunnerIdle(),
                )
            )

        def main(self) -> None:
            started_thread_id.append(threading.get_ident())
            with self._tasks as tasks:
                for _task in tasks:
                    pass

        def _teardown_server(self) -> None:
            teardown_called.set()

    import skulk.worker.runner.llama_server.runner as llama_mod

    monkeypatch.setattr(llama_mod, "Runner", _FakeLlamaServerRunner)
    bound = _bound_instance("llama_server-vulkan")
    ev_send, ev_recv = channel[Event]()
    supervisor = RunnerSupervisor.create(
        bound_instance=bound,
        event_sender=ev_send,
    )
    assert isinstance(supervisor.runner_process, InProcessRunnerHandle)
    assert not isinstance(supervisor.runner_process, mp.Process)

    async with anyio.create_task_group() as tg:
        tg.start_soon(supervisor.run)
        with anyio.fail_after(2.0):
            first_event = await ev_recv.receive()
        assert isinstance(first_event, RunnerStatusUpdated)
        assert isinstance(first_event.runner_status, RunnerIdle)
        supervisor.shutdown()

    assert started_thread_id and started_thread_id[0] != threading.get_ident()
    assert teardown_called.is_set()
    with pytest.raises(ValueError, match="closed"):
        _ = supervisor.runner_process.exitcode


async def test_inprocess_runner_crash_emits_runner_failed_without_crashing_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    teardown_called = threading.Event()

    class _CrashingVllmRunner:
        def __init__(
            self,
            bound_instance: BoundInstance,
            event_sender: MpSender[Event],
            task_receiver: MpReceiver[Task],
            cancel_receiver: MpReceiver[TaskId],
            context_token_limit: int | None = None,
        ) -> None:
            del (
                bound_instance,
                event_sender,
                task_receiver,
                cancel_receiver,
                context_token_limit,
            )

        def main(self) -> None:
            raise RuntimeError("simulated vllm boom")

        def _teardown_server(self) -> None:
            teardown_called.set()

    import skulk.worker.runner.vllm.runner as vllm_mod

    monkeypatch.setattr(vllm_mod, "Runner", _CrashingVllmRunner)
    bound = _bound_instance("vllm-cuda")
    ev_send, ev_recv = channel[Event]()
    supervisor = RunnerSupervisor.create(
        bound_instance=bound,
        event_sender=ev_send,
    )
    assert isinstance(supervisor.runner_process, InProcessRunnerHandle)

    observed: list[Event] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(supervisor.run)
        with anyio.fail_after(2.0):
            while True:
                ev = await ev_recv.receive()
                observed.append(ev)
                if isinstance(ev, RunnerStatusUpdated) and isinstance(
                    ev.runner_status, RunnerFailed
                ):
                    break
        supervisor.shutdown()

    assert teardown_called.is_set()
    failed = [
        e.runner_status
        for e in observed
        if isinstance(e, RunnerStatusUpdated)
        and isinstance(e.runner_status, RunnerFailed)
    ]
    assert failed and "simulated vllm boom" in (failed[0].error_message or "")
    _ = cast(object, supervisor)


def test_inprocess_handle_terminate_is_nonblocking_and_join_awaits_teardown() -> None:
    """Forced terminate() must not block the event loop while waiting on server teardown."""
    import time

    from skulk.shared.types.diagnostics import RunnerDiagnosticUpdate

    teardown_started = threading.Event()
    allow_teardown_exit = threading.Event()
    runner_unblocked = threading.Event()

    class _SlowTeardownRunner:
        def main(self) -> None:
            runner_unblocked.wait(timeout=5.0)

        def _teardown_server(self) -> None:
            teardown_started.set()
            allow_teardown_exit.wait(timeout=5.0)
            runner_unblocked.set()

    ev_send, _ = local_mp_channel[Event]()
    diag_send, _ = local_mp_channel[RunnerDiagnosticUpdate]()
    _, task_recv = local_mp_channel[Task]()
    _, cancel_recv = local_mp_channel[TaskId]()

    handle = InProcessRunnerHandle(
        engine="llama_server",
        bound_instance=_bound_instance("llama_server-vulkan"),
        event_sender=ev_send,
        diagnostic_sender=diag_send,
        task_receiver=task_recv,
        cancel_receiver=cancel_recv,
        context_token_limit=4096,
    )
    handle._runner = _SlowTeardownRunner()  # pyright: ignore[reportPrivateUsage]
    t0 = time.monotonic()
    handle.terminate()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert teardown_started.wait(timeout=2.0)
    assert handle.is_alive()

    allow_teardown_exit.set()
    handle.join(timeout=2.0)
    assert not handle.is_alive()
    handle.close()


def test_served_concurrent_dispatch_propagates_scoped_diagnostics() -> None:
    """Pool worker threads inherit the in-process runner's scoped diagnostic binding."""
    from concurrent.futures import ThreadPoolExecutor

    from skulk.shared.types.diagnostics import (
        RunnerDiagnosticContext,
        RunnerDiagnosticUpdate,
    )
    from skulk.shared.types.worker.runners import RunnerReady
    from skulk.worker.runner.diagnostics import (
        record_runner_phase,
        scoped_runner_diagnostics,
    )
    from skulk.worker.runner.served_concurrency import ServedConcurrentDispatch

    diag_send, diag_recv = local_mp_channel[RunnerDiagnosticUpdate]()
    ev_send, _ = local_mp_channel[Event]()
    bound = _bound_instance("llama_server-vulkan")
    shard = bound.bound_shard
    ctx = RunnerDiagnosticContext(
        instance_id=bound.instance.instance_id,
        runner_id=bound.bound_runner_id,
        node_id=bound.bound_node_id,
        model_id=shard.model_card.model_id,
        rank=0,
        world_size=1,
        start_layer=0,
        end_layer=1,
        n_layers=1,
        pid=1234,
    )

    class _DummyServed(ServedConcurrentDispatch):
        def __init__(self) -> None:
            self.shard_metadata = shard
            self.event_sender = ev_send
            self.current_status = RunnerReady()
            self._init_concurrent_dispatch(2, "test-diag")

        def _generate(self, task: Task) -> None:
            del task
            record_runner_phase("task_submission", event="pool_worker_diag")

        def send_task_status(self, task: Task, status: object) -> None:
            del task, status

        def update_status(self, status: object) -> None:
            del status

    runner = _DummyServed()
    from skulk.shared.types.common import CommandId
    from skulk.shared.types.tasks import TextGeneration
    from skulk.shared.types.text_generation import (
        InputMessage,
        TextGenerationTaskParams,
    )

    task = TextGeneration(
        task_id=TaskId("diag-task-1"),
        command_id=CommandId("cmd-1"),
        instance_id=bound.instance.instance_id,
        task_params=TextGenerationTaskParams(
            model=shard.model_card.model_id,
            input=[InputMessage(role="user", content="hi")],
        ),
    )

    with (
        scoped_runner_diagnostics(diag_send, ctx),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        runner._dispatch_permits.acquire()  # pyright: ignore[reportPrivateUsage]
        runner._dispatch_generation(task, pool)  # pyright: ignore[reportPrivateUsage]
    diag_send.close()
    updates: list[RunnerDiagnosticUpdate] = []
    while True:
        try:
            updates.append(diag_recv.receive_nowait())
        except (ClosedResourceError, EndOfStream):
            break
    assert any(u.event == "pool_worker_diag" for u in updates)


def test_audio_cpp_and_comfy_startup_interruptible_on_teardown(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Teardown during blocking startup interrupts audio.cpp and ComfyUI immediately."""
    import subprocess
    import time
    from pathlib import Path

    from skulk.shared.models.model_cards import (
        MusicCardConfig,
        MusicLyricRequirement,
        MusicModelFamily,
    )
    from skulk.worker.runner.audio_cpp.server import AudioCppServer
    from skulk.worker.runner.comfy.server import ComfyServer

    root = Path(str(tmp_path))

    class _FakeProc:
        pid = 999999
        returncode: int | None = None

        def __init__(self) -> None:
            self.killed = False

        def poll(self) -> int | None:
            return 0 if self.killed else None

        def terminate(self) -> None:
            self.killed = True
            self.returncode = -15

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.killed = True
            return -15

    # 1. AudioCppServer.start() interrupted by teardown() during readiness wait
    audio_proc = _FakeProc()
    audio_spawned = threading.Event()

    def _fake_audio_popen(*args: object, **kwargs: object) -> _FakeProc:
        del args, kwargs
        audio_spawned.set()
        return audio_proc

    def _no_job(_proc: object) -> None:
        return None

    import skulk.worker.runner.audio_cpp.server as audio_server_mod

    monkeypatch.setattr(subprocess, "Popen", _fake_audio_popen)
    monkeypatch.setattr(audio_server_mod, "bind_server_to_runner_lifetime", _no_job)
    audio_srv = AudioCppServer(
        binary=root / "audio-server",
        model_specs=root / "specs.json",
        model_dir=root / "model",
        music=MusicCardConfig(
            family=MusicModelFamily.AceStep15,
            lyrics=MusicLyricRequirement.Optional,
            min_seconds=10,
            max_seconds=60,
        ),
        backend="cpu",
        work_dir=root / "audio_work",
    )
    audio_errors: list[BaseException] = []

    def _run_audio() -> None:
        try:
            audio_srv.start()
        except BaseException as exc:  # noqa: BLE001
            audio_errors.append(exc)

    t_audio = threading.Thread(target=_run_audio, daemon=True)
    t_audio.start()
    assert audio_spawned.wait(timeout=2.0)
    t0 = time.monotonic()
    audio_srv.teardown()
    t_audio.join(timeout=3.0)
    assert not t_audio.is_alive()
    assert time.monotonic() - t0 < 2.5
    assert audio_errors and "cancelled" in str(audio_errors[0]).lower()

    # 2. ComfyServer.start() interrupted by teardown() during health wait
    comfy_proc = _FakeProc()
    comfy_spawned = threading.Event()

    def _fake_comfy_popen(*args: object, **kwargs: object) -> _FakeProc:
        del args, kwargs
        comfy_spawned.set()
        return comfy_proc

    def _fake_signal_group(proc: _FakeProc, _sig: int) -> None:
        proc.terminate()

    import skulk.worker.runner.comfy.server as comfy_server_mod

    monkeypatch.setattr(subprocess, "Popen", _fake_comfy_popen)
    monkeypatch.setattr(comfy_server_mod, "_signal_group", _fake_signal_group)
    comfy_srv = ComfyServer(
        interpreter=root / "python",
        root=root / "comfy",
        extra_model_paths=root / "extra.yaml",
        input_dir=root / "in",
        output_dir=root / "out",
        temp_dir=root / "tmp",
        user_dir=root / "usr",
        log_path=root / "comfy.log",
    )
    comfy_errors: list[BaseException] = []

    def _run_comfy() -> None:
        try:
            comfy_srv.start()
        except BaseException as exc:  # noqa: BLE001
            comfy_errors.append(exc)

    t_comfy = threading.Thread(target=_run_comfy, daemon=True)
    t_comfy.start()
    assert comfy_spawned.wait(timeout=2.0)
    t1 = time.monotonic()
    comfy_srv.teardown()
    t_comfy.join(timeout=3.0)
    assert not t_comfy.is_alive()
    assert time.monotonic() - t1 < 2.5
    assert comfy_proc.killed
    assert comfy_errors and "cancelled" in str(comfy_errors[0]).lower()


def test_native_image_server_startup_interruptible_via_cancel_event(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NativeImageServer.__init__ aborts and cleans up child when cancel_event fires."""
    import subprocess
    import time
    from pathlib import Path

    from skulk.provisioning.stable_diffusion_cpp import NativeImageProbe
    from skulk.worker.runner.stable_diffusion_cpp import server as sd_server_mod

    root = Path(str(tmp_path))
    spawned = threading.Event()
    killed = threading.Event()

    class _FakeProc:
        pid = 999998

        def poll(self) -> int | None:
            return -15 if killed.is_set() else None

        def terminate(self) -> None:
            killed.set()

        def kill(self) -> None:
            killed.set()

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            killed.set()
            return -15

    def _fake_popen(*args: object, **kwargs: object) -> _FakeProc:
        del args, kwargs
        spawned.set()
        return _FakeProc()

    probe = NativeImageProbe(
        source_revision="a" * 40,
        binary_sha256="b" * 64,
        devices=("vulkan0",),
        computes=("vulkan",),
    )

    def _fake_probe(_binary: Path) -> NativeImageProbe:
        return probe

    def _no_job(_proc: object) -> None:
        return None

    monkeypatch.setattr(sd_server_mod, "probe_native_image", _fake_probe)
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(sd_server_mod, "bind_server_to_runner_lifetime", _no_job)

    cancel = threading.Event()
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            sd_server_mod.NativeImageServer(
                root / "sd-server",
                probe.build_identity,
                "stable_diffusion_cpp-vulkan",
                (),
                root / "native.log",
                cancel_event=cancel,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert spawned.wait(timeout=2.0)
    t0 = time.monotonic()
    cancel.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert time.monotonic() - t0 < 2.5
    assert errors and "cancelled" in str(errors[0]).lower()


def test_audio_cpp_startup_port_collision_retries_and_preserves_crash_tail(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup exit without teardown retries port collisions and keeps log tails."""
    import subprocess
    from pathlib import Path

    from skulk.shared.models.model_cards import (
        MusicCardConfig,
        MusicLyricRequirement,
        MusicModelFamily,
    )
    from skulk.worker.runner.audio_cpp import server as audio_server_mod

    root = Path(str(tmp_path))
    work_dir = root / "audio_retry"
    attempts = 0

    class _ExitedProc:
        pid = 999997
        returncode = 1

        def poll(self) -> int:
            return 1

    def _fake_popen(*args: object, **kwargs: object) -> _ExitedProc:
        nonlocal attempts
        del args, kwargs
        attempts += 1
        log_path = work_dir / "server.log"
        if attempts == 1:
            log_path.write_text("bind failed: Address already in use\n")
        else:
            log_path.write_text("fatal: incompatible audio model weights\n")
        return _ExitedProc()

    def _no_job(_proc: object) -> None:
        return None

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(audio_server_mod, "bind_server_to_runner_lifetime", _no_job)
    srv = audio_server_mod.AudioCppServer(
        binary=root / "audio-server",
        model_specs=root / "specs.json",
        model_dir=root / "model",
        music=MusicCardConfig(
            family=MusicModelFamily.AceStep15,
            lyrics=MusicLyricRequirement.Optional,
            min_seconds=10,
            max_seconds=60,
        ),
        backend="cpu",
        work_dir=work_dir,
    )
    with pytest.raises(RuntimeError, match="incompatible audio model weights"):
        srv.start()
    assert attempts == 2


async def test_supervisor_shutdown_does_not_block_on_full_cancel_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown must use nonblocking CANCEL_ALL_TASKS delivery when the cancel queue is full."""
    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    teardown_called = threading.Event()

    class _StalledCancelDrainRunner:
        def __init__(
            self,
            bound_instance: BoundInstance,
            event_sender: MpSender[Event],
            task_receiver: MpReceiver[Task],
            cancel_receiver: MpReceiver[TaskId],
            context_token_limit: int | None = None,
        ) -> None:
            del cancel_receiver, context_token_limit
            self._events = event_sender
            self._tasks = task_receiver
            self._events.send(
                RunnerStatusUpdated(
                    runner_id=bound_instance.bound_runner_id,
                    runner_status=RunnerIdle(),
                )
            )

        def main(self) -> None:
            with self._tasks as tasks:
                for _task in tasks:
                    pass

        def _teardown_server(self) -> None:
            teardown_called.set()

    import skulk.worker.runner.llama_server.runner as llama_mod

    monkeypatch.setattr(llama_mod, "Runner", _StalledCancelDrainRunner)
    bound = _bound_instance("llama_server-vulkan")
    ev_send, ev_recv = channel[Event]()
    supervisor = RunnerSupervisor.create(
        bound_instance=bound,
        event_sender=ev_send,
    )
    # Replace the cancel queue with a capacity-1 full queue that nobody drains.
    full_cancel_sender, _full_cancel_recv = local_mp_channel[TaskId](max_buffer_size=1)
    full_cancel_sender.send_nowait(TaskId("already-queued"))
    supervisor._cancel_sender = full_cancel_sender  # pyright: ignore[reportPrivateUsage]

    async with anyio.create_task_group() as tg:
        tg.start_soon(supervisor.run)
        with anyio.fail_after(2.0):
            first_event = await ev_recv.receive()
        assert isinstance(first_event, RunnerStatusUpdated)
        with anyio.fail_after(3.0):
            supervisor.shutdown()

    assert teardown_called.is_set()


async def test_llama_startup_diagnosis_survives_exit_without_raw_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real health wait and its exit-code follow-up report the same cause."""
    from unittest.mock import Mock

    import skulk.worker.runner.llama_server.runner as llama
    from skulk.shared.load_failure import LoadFailure

    monkeypatch.delenv("SKULK_INPROCESS_SERVED_RUNNERS", raising=False)
    runner = object.__new__(llama.Runner)
    runner.server_proc = Mock(returncode=1, poll=Mock(return_value=1))
    runner.base_url = "http://127.0.0.1:1"
    monkeypatch.setattr(
        runner,
        "_server_log_tail",
        lambda: (
            "mtmd_init_from_file: error: load_hparams: unknown projector type: muse-glimmer-1.5\n"
            "failed to load /private/user/model.gguf"
        ),
    )
    monkeypatch.setattr(runner, "main", runner._await_health)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(runner, "_teardown_server", lambda: None)
    monkeypatch.setattr(llama, "Runner", Mock(return_value=runner))
    event_sender, events = channel[Event]()
    supervisor = RunnerSupervisor.create(
        bound_instance=_bound_instance("llama_server-vulkan"),
        event_sender=event_sender,
    )
    async with anyio.create_task_group() as group:
        group.start_soon(supervisor.run)
        with anyio.fail_after(6):
            for _ in range(2):
                update = await events.receive()
                assert isinstance(update, RunnerStatusUpdated)
                assert isinstance(update.runner_status, RunnerFailed)
                assert (
                    update.runner_status.error_message == LoadFailure.PROJECTOR.message
                )
        supervisor.shutdown()
