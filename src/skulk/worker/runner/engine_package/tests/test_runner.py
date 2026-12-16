# pyright: reportPrivateUsage=false
"""The generic engine-package runner against a really installed package.

The package's adapter below is a standard-library program that also plays the
engine: it serves the pinned chat dialect from its own loopback port. The
runner is driven through its real load, generation, health and teardown code
over real pipes, processes and HTTP.
"""

import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import httpx
import psutil
import pytest

from skulk.engines.tests.package_fixtures import install_test_package
from skulk.provisioning.engine_install import InstalledEngine
from skulk.shared.backends import (
    ENGINE_LOAD_REFUSED_FAILURE_MARKER,
    ENGINE_UNAVAILABLE_FAILURE_MARKER,
    engine_load_refusal_code,
)
from skulk.shared.constants import CONTEXT_LENGTH_EXCEEDED_PREFIX
from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.chunks import ErrorChunk, TokenChunk, ToolCallChunk
from skulk.shared.types.common import CommandId, NodeId
from skulk.shared.types.events import (
    ChunkGenerated,
    Event,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.tasks import (
    LoadModel,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from skulk.shared.types.text_generation import (
    InputMessage,
    TextGenerationTaskParams,
)
from skulk.shared.types.worker.instances import BoundInstance, InstanceId
from skulk.shared.types.worker.runners import RunnerFailed, RunnerId, RunnerReady
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.utils.channels import MpSender, mp_channel
from skulk.worker.plan import _retried_on_failure
from skulk.worker.runner import bootstrap
from skulk.worker.runner.engine_package import request as request_module
from skulk.worker.runner.engine_package import runner as runner_module
from skulk.worker.runner.engine_package.runner import (
    Runner,
    chat_request_body,
    raise_for_engine_status,
    raise_for_stream_error,
    response_id,
    unsupported_request_reason,
)
from skulk.worker.runner.generation_stats import engine_usage
from skulk.worker.runner.llama_cpp.runner import serving_n_ctx
from skulk.worker.tests.unittests.conftest import get_mlx_ring_instance

NODE = NodeId("node-a")
RUNNER = RunnerId("runner-a")
MODEL = ModelId("org/model")
INSTANCE = InstanceId("instance-a")

ENGINE_ADAPTER = rb"""
import json, os, socket, socketserver, struct, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _LoopbackHTTPServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

digest = os.environ["SKULK_ENGINE_BUILD_DIGEST"]
config = {"mode": "normal", "record": None}
cancelled = threading.Event()
work_active = threading.Event()
record_lock = threading.Lock()


def record(entry):
    if config["record"] is None:
        return
    with record_lock, open(config["record"], "a") as handle:
        handle.write(json.dumps(entry) + "\n")


def event(payload):
    return ("data: " + json.dumps(payload) + "\n\n").encode()


class Engine(BaseHTTPRequestHandler):
    def log_message(self, *_arguments):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        record({"request": body})
        if config["mode"] == "overflow":
            payload = json.dumps({"error": {"message": "the prompt is too long",
                                            "type": "context_length_exceeded"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def piece(delta, finish=None):
            return event({"id": "chat-1", "choices": [{"delta": delta, "finish_reason": finish}]})

        try:
            if config["mode"] == "stream-overflow":
                # Some engines open the stream and then refuse inside it.
                self.wfile.write(event({"id": "chat-1", "error": {
                    "message": "the prompt is too long", "type": "invalid_request_error",
                    "code": "context_length_exceeded", "param": "messages"}}))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if config["mode"] == "stream-failure":
                self.wfile.write(piece({"content": "Hel"}))
                self.wfile.write(event({"error": {"message": "the decoder failed",
                                                  "type": "server_error"}}))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if config["mode"] == "partial-eof-active" and body["messages"][-1]["content"] != "patient":
                work_active.set()
                self.wfile.write(piece({"content": "partial"}))
                self.wfile.flush()
                record({"work_active": True})
                self.connection.shutdown(socket.SHUT_WR)
                deadline = time.monotonic() + 20
                while not cancelled.is_set() and time.monotonic() < deadline:
                    time.sleep(0.005)
                work_active.clear()
                record({"work_released": True})
                return
            if config["mode"] in ("empty-eof", "partial-eof", "finish-without-done", "done-without-finish"):
                if config["mode"] != "empty-eof":
                    self.wfile.write(piece({"content": "partial"}))
                if config["mode"] == "finish-without-done":
                    self.wfile.write(piece({}, "stop"))
                if config["mode"] == "done-without-finish":
                    self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if config["mode"] in ("silent", "silent-keeps-open", "silent-before-id", "cancel-unconfirmed", "cancel-wrong-id") and body["messages"][-1]["content"] != "patient":
                if config["mode"] != "silent-before-id":
                    self.wfile.write(piece({"content": "tick "}))
                self.wfile.flush()
                record({"silent": True})
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    if cancelled.is_set() and config["mode"] != "silent-keeps-open":
                        break
                    time.sleep(0.02)
                return
            if config["mode"] == "slow" and body["messages"][-1]["content"] != "patient":
                deadline = time.monotonic() + 20
                while not cancelled.is_set() and time.monotonic() < deadline:
                    self.wfile.write(piece({"content": "tick "}))
                    self.wfile.flush()
                    time.sleep(0.02)
                return
            self.wfile.write(piece({"reasoning_content": "thinking"}))
            self.wfile.write(piece({"content": "Hello"}))
            self.wfile.write(piece({"content": " world"}))
            self.wfile.write(piece({}, "stop"))
            self.wfile.write(event({"id": "chat-1", "choices": [], "usage": {
                "prompt_tokens": 11, "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 1}}}))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def read_frame():
    head = sys.stdin.buffer.read(4)
    if not head:
        return None
    (length,) = struct.unpack(">I", head)
    return json.loads(sys.stdin.buffer.read(length))


def send(message):
    body = json.dumps(message, separators=(",", ":")).encode()
    sys.stdout.buffer.write(struct.pack(">I", len(body)) + body)
    sys.stdout.buffer.flush()


server = None
while True:
    request = read_frame()
    if request is None:
        break
    kind = request["type"]
    base = {"type": kind, "sequence": request["sequence"], "build_digest": digest}
    if kind == "hello":
        send({**base, "version": max(request["versions"])})
    elif kind == "load":
        with open(os.path.join(request["model"]["directory"], "mode.json")) as handle:
            config.update(json.load(handle))
        record({"load": request})
        if config["mode"] == "slow-unload":
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            record({"engine_child": child.pid})
        if config["mode"] == "refuse":
            send({**base, "type": "error", "code": "load_refused",
                  "message": "cannot map /private/weights/layer.bin"})
            continue
        applied = dict(request["settings"])
        if config["mode"] == "shrink":
            applied["context_tokens"] //= 2
        if config["mode"] == "drift-options":
            applied["options"] = {"kv_cache_dtype": "fp16"}
        server = _LoopbackHTTPServer(("127.0.0.1", 0), Engine)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        send({**base, "endpoint_port": server.server_address[1], "applied": applied})
    elif kind == "health":
        send({**base, "ready": config["mode"] != "unhealthy"})
    elif kind == "cancel":
        record({"cancel": request["request_id"]})
        cancelled.set()
        deadline = time.monotonic() + 2
        while work_active.is_set() and time.monotonic() < deadline:
            time.sleep(0.005)
        send({**base, "request_id": "wrong-id" if config["mode"] == "cancel-wrong-id" else request["request_id"],
              "acknowledged": config["mode"] != "cancel-unconfirmed" and not work_active.is_set()})
    elif kind == "unload":
        record({"unload": request["instance_id"]})
        if config["mode"] == "slow-unload":
            time.sleep(60)
        send({**base, "released": True})
    elif kind == "stop":
        record({"stop": True})
        send(base)
        break
"""


def _bound(task: ModelTask = ModelTask.TextGeneration) -> BoundInstance:
    shard = PipelineShardMetadata(
        model_card=ModelCard(
            model_id=MODEL,
            storage_size=Memory.from_mb(1000),
            n_layers=4,
            hidden_size=64,
            supports_tensor=False,
            tasks=[task],
        ),
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=4,
        n_layers=4,
        resolved_backend="tensorfold-rocm",
    )
    instance = get_mlx_ring_instance(INSTANCE, MODEL, {NODE: RUNNER}, {RUNNER: shard})
    return BoundInstance(instance=instance, bound_runner_id=RUNNER, bound_node_id=NODE)


class _Harness:
    """A real runner over a real installed package, with its events captured."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
        *,
        task: ModelTask = ModelTask.TextGeneration,
        installing: bool = False,
        drafting: bool = False,
    ) -> None:
        self.model_directory = tmp_path / "model"
        self.model_directory.mkdir()
        self.record_path = tmp_path / "record.jsonl"
        (self.model_directory / "mode.json").write_text(
            json.dumps({"mode": mode, "record": str(self.record_path)})
        )
        self.installed: InstalledEngine = install_test_package(
            tmp_path, tmp_path / "packages", adapter=ENGINE_ADAPTER, drafting=drafting
        )
        self.state_root = tmp_path / "state"
        self.events: list[Event] = []
        events_lock = threading.Lock()

        def capture(event: Event) -> None:
            with events_lock:
                self.events.append(event)

        event_sender, self._event_receiver = mp_channel[Event]()
        self._task_sender, task_receiver = mp_channel[Task]()
        self.cancel_sender, cancel_receiver = mp_channel[TaskId]()
        monkeypatch.setattr(event_sender, "send", capture)

        def model_path(*_arguments: object, **_keywords: object) -> Path:
            return self.model_directory

        monkeypatch.setattr(request_module, "build_model_path", model_path)
        self._senders: tuple[MpSender[Event], MpSender[Task], MpSender[TaskId]] = (
            event_sender,
            self._task_sender,
            self.cancel_sender,
        )
        # ``installing`` is a runner the worker started before the package was
        # on disk: it is handed no package and finds it when asked to load.
        self.on_disk: InstalledEngine | None = None if installing else self.installed
        self.runner = Runner(
            _bound(task),
            event_sender,
            task_receiver,
            cancel_receiver,
            None if installing else self.installed,
            context_token_limit=8192,
            find_installed=lambda: self.on_disk,
            state_root=self.state_root,
        )

    def load(self) -> None:
        self.runner.handle_task(LoadModel(instance_id=INSTANCE))

    def record(self) -> list[dict[str, object]]:
        if not self.record_path.exists():
            return []
        return [
            cast("dict[str, object]", json.loads(line))
            for line in self.record_path.read_text().splitlines()
        ]

    def chunks(self) -> list[TokenChunk | ErrorChunk]:
        return [
            event.chunk
            for event in list(self.events)
            if isinstance(event, ChunkGenerated)
            and isinstance(event.chunk, (TokenChunk, ErrorChunk))
        ]

    def adapter_pid(self) -> int:
        session = self.runner._session
        assert session is not None and session.process_id is not None
        return session.process_id

    def close(self) -> None:
        self.runner._teardown_server()
        for sender in self._senders:
            sender.close()


def _generation(**overrides: object) -> TextGeneration:
    fields: dict[str, object] = {
        "model": MODEL,
        "input": [InputMessage(role="user", content="Say hello")],
    }
    fields.update(overrides)
    return TextGeneration(
        command_id=CommandId(),
        task_params=TextGenerationTaskParams.model_validate(fields),
        instance_id=INSTANCE,
    )


def _gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def test_interrupted_unload_still_stops_the_owned_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A supervisor's SIGTERM during unload must not skip owned-group cleanup."""
    harness = _Harness(tmp_path, monkeypatch, "slow-unload")
    harness.load()
    pid = harness.adapter_pid()
    child_pid = cast(
        int,
        next(
            entry["engine_child"]
            for entry in harness.record()
            if "engine_child" in entry
        ),
    )
    stop = threading.Event()

    def interrupt(_number: int, _frame: object) -> None:
        raise InterruptedError("runner interrupted during unload")

    def signal_unloading_runner() -> None:
        while not stop.wait(0.005):
            if any("unload" in entry for entry in harness.record()):
                os.kill(os.getpid(), signal.SIGTERM)
                return

    previous = signal.signal(signal.SIGTERM, interrupt)
    sender = threading.Thread(target=signal_unloading_runner, daemon=True)
    sender.start()
    try:
        with pytest.raises(InterruptedError, match="interrupted during unload"):
            harness.runner._teardown_server()
        assert _gone(pid), "interrupted unload leaked the owned adapter"
        assert _gone(child_pid), "interrupted unload leaked the engine child"
    finally:
        stop.set()
        sender.join(timeout=5)
        signal.signal(signal.SIGTERM, previous)
        harness.close()


def test_a_build_that_says_it_drafts_is_loaded_with_drafting_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the installed build's signed manifest turns drafting on."""
    harness = _Harness(tmp_path, monkeypatch, "normal", drafting=True)
    harness.load()
    try:
        assert isinstance(harness.runner.current_status, RunnerReady)
        load = cast("dict[str, dict[str, object]]", harness.record()[0]["load"])
        assert load["settings"] == {
            "context_tokens": serving_n_ctx(8192, logits_all=False),
            "parallel_streams": 1,
            "cache_precision": "default",
            "drafting": True,
        }
    finally:
        harness.close()


def test_a_package_loads_serves_text_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load states the admitted settings, text streams back, teardown leaves nothing."""
    harness = _Harness(tmp_path, monkeypatch, "normal")
    harness.load()
    pid = harness.adapter_pid()
    try:
        assert isinstance(harness.runner.current_status, RunnerReady)
        load = cast("dict[str, dict[str, object]]", harness.record()[0]["load"])
        assert load["model"] == {
            "model_id": str(MODEL),
            "source_revision": None,
            "directory": str(harness.model_directory.resolve()),
        }
        assert load["settings"] == {
            "context_tokens": serving_n_ctx(8192, logits_all=False),
            "parallel_streams": 1,
            "cache_precision": "default",
            "drafting": False,
        }
        assert load["instance_id"] == str(INSTANCE)

        harness.runner._generate(
            _generation(max_output_tokens=32, enable_thinking=False)
        )

        chunks = [chunk for chunk in harness.chunks() if isinstance(chunk, TokenChunk)]
        assert [chunk.text for chunk in chunks if chunk.is_thinking] == ["thinking"]
        assert "".join(c.text for c in chunks if not c.is_thinking) == "Hello world"
        terminal = chunks[-1]
        assert terminal.finish_reason == "stop" and terminal.stats is not None
        assert terminal.stats.prompt_tokens == 11
        assert terminal.stats.generation_tokens == 3
        # The engine's own counts reach the caller, thinking tokens included.
        assert terminal.usage is not None
        assert terminal.usage.prompt_tokens == 11
        assert terminal.usage.completion_tokens == 3
        assert terminal.usage.total_tokens == 14
        assert terminal.usage.prompt_tokens_details.cached_tokens == 4
        assert terminal.usage.completion_tokens_details.reasoning_tokens == 1
        assert all(chunk.usage is None for chunk in chunks[:-1])
        request = cast("dict[str, object]", harness.record()[1]["request"])
        assert request["model"] == str(MODEL)
        assert request["stream"] is True
        assert request["stream_options"] == {"include_usage": True}
        assert request["max_tokens"] == 32
        assert request["chat_template_kwargs"] == {"enable_thinking": False}
        assert "temperature" not in request
    finally:
        harness.close()

    kinds = [next(iter(entry)) for entry in harness.record()]
    assert kinds[-2:] == ["unload", "stop"]
    assert _gone(pid)
    assert not (
        harness.state_root / harness.installed.digest / "instances"
    ).exists() or not any(
        (harness.state_root / harness.installed.digest / "instances").iterdir()
    )


def test_a_runner_started_before_its_package_was_installed_loads_once_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker starts the runner, installs the package, then asks for the load."""
    harness = _Harness(tmp_path, monkeypatch, "normal", installing=True)
    # Nothing is read from disk, and no directory is made, before the load.
    assert not harness.state_root.exists()
    harness.on_disk = harness.installed
    harness.load()
    pid = harness.adapter_pid()
    instances = harness.state_root / harness.installed.digest / "instances"
    try:
        assert isinstance(harness.runner.current_status, RunnerReady)
        assert [entry.name for entry in instances.iterdir()] == [str(INSTANCE)]
        harness.runner._generate(_generation(max_output_tokens=32))
        chunks = [chunk for chunk in harness.chunks() if isinstance(chunk, TokenChunk)]
        assert "".join(c.text for c in chunks if not c.is_thinking) == "Hello world"
    finally:
        harness.close()

    assert _gone(pid)
    assert not any(instances.iterdir())


def test_a_load_whose_package_never_arrived_is_a_missing_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker gives such an instance up once; it does not relaunch the runner."""
    harness = _Harness(tmp_path, monkeypatch, "normal", installing=True)
    try:
        with pytest.raises(RuntimeError) as failed:
            harness.load()
    finally:
        harness.close()

    assert str(failed.value).startswith(f"{ENGINE_UNAVAILABLE_FAILURE_MARKER}: ")
    assert "tensorfold-rocm" in str(failed.value)
    assert not _retried_on_failure(RunnerFailed(error_message=str(failed.value)))
    assert harness.record() == []
    assert not harness.state_root.exists()


def test_a_runner_needs_a_package_or_a_way_to_find_one() -> None:
    event_sender, _ = mp_channel[Event]()
    _, task_receiver = mp_channel[Task]()
    _, cancel_receiver = mp_channel[TaskId]()

    with pytest.raises(ValueError, match="a package or a lookup"):
        _ = Runner(_bound(), event_sender, task_receiver, cancel_receiver, None)


def test_a_refused_load_is_terminal_and_carries_only_the_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's own reason stays in the failure text; the worker reads the code."""
    harness = _Harness(tmp_path, monkeypatch, "refuse")
    try:
        with pytest.raises(RuntimeError) as failed:
            harness.load()
    finally:
        harness.close()

    message = str(failed.value)
    assert message.startswith(f"{ENGINE_LOAD_REFUSED_FAILURE_MARKER}[load_refused]: ")
    assert "/private/weights/layer.bin" in message
    assert engine_load_refusal_code(message) == "load_refused"
    assert not _retried_on_failure(RunnerFailed(error_message=message))
    assert harness.runner._session is None and harness.runner.base_url is None


def test_settings_the_engine_changed_fail_the_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine that sized itself differently from admission is not served."""
    harness = _Harness(tmp_path, monkeypatch, "shrink")
    try:
        with pytest.raises(RuntimeError) as failed:
            harness.load()
    finally:
        harness.close()

    assert engine_load_refusal_code(str(failed.value)) == "settings_changed"
    assert [next(iter(entry)) for entry in harness.record()][-2:] == ["unload", "stop"]


@pytest.mark.parametrize("mode", ["slow", "silent", "silent-keeps-open"])
def test_cancel_reaches_the_engine_through_the_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A cancelled stream is cancelled at the engine by its own request id."""
    harness = _Harness(tmp_path, monkeypatch, mode)
    harness.load()
    task = _generation()
    try:
        worker = threading.Thread(target=harness.runner._generate, args=(task,))
        worker.start()
        deadline = time.monotonic() + 10
        while not harness.chunks() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert harness.chunks(), "the engine never streamed"
        harness.cancel_sender.send(task.task_id)
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        harness.close()

    assert {"cancel": "chat-1"} in harness.record()
    assert all(
        isinstance(chunk, TokenChunk) and chunk.finish_reason is None
        for chunk in harness.chunks()
    )


def _named(name: str) -> TextGeneration:
    """A request whose prompt is ``name``, so the engine's record says which ran."""
    return _generation(input=[InputMessage(role="user", content=name)])


def _until(condition: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def _prompts_at_the_engine(harness: _Harness) -> list[object]:
    prompts: list[object] = []
    for entry in harness.record():
        request = entry.get("request")
        if isinstance(request, dict):
            messages = cast("list[dict[str, object]]", request["messages"])
            prompts.append(messages[-1]["content"])
    return prompts


def _acknowledged(harness: _Harness, task: TextGeneration) -> bool:
    return any(
        isinstance(event, TaskAcknowledged) and event.task_id == task.task_id
        for event in list(harness.events)
    )


def _has_status(harness: _Harness, task: TextGeneration, status: TaskStatus) -> bool:
    return any(
        isinstance(event, TaskStatusUpdated)
        and event.task_id == task.task_id
        and event.task_status is status
        for event in list(harness.events)
    )


def test_a_request_cancelled_while_it_waits_never_reaches_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two requests wait behind a running one; the cancelled one is not generated.

    The worker waits for each request's acknowledgement before it plans again.
    A loop that stops reading while its one slot is busy never acknowledges
    the second waiting request, so the worker cannot deliver a cancel for the
    first, and that request is answered for a client that has gone.
    """
    harness = _Harness(tmp_path, monkeypatch, "slow")
    harness.load()
    running, abandoned, patient = (
        _named("running"),
        _named("abandoned"),
        _named("patient"),
    )
    loop = threading.Thread(target=harness.runner.run_dispatch_loop)
    loop.start()
    try:
        harness._task_sender.send(running)
        assert _until(lambda: bool(harness.chunks())), "the engine never streamed"
        harness._task_sender.send(abandoned)
        harness._task_sender.send(patient)
        assert _until(
            lambda: _acknowledged(harness, abandoned)
            and _acknowledged(harness, patient)
        ), "a waiting request was not acknowledged while another was being answered"

        harness.cancel_sender.send(abandoned.task_id)
        assert _until(lambda: _has_status(harness, abandoned, TaskStatus.Cancelled)), (
            "the cancel did not reach the waiting request"
        )
        assert _prompts_at_the_engine(harness) == ["running"]

        harness.cancel_sender.send(running.task_id)
        assert _until(lambda: _has_status(harness, patient, TaskStatus.Complete))
        assert _until(lambda: "patient" in _prompts_at_the_engine(harness))
    finally:
        harness._task_sender.close()
        loop.join(timeout=30)
        harness.cancel_sender.close()

    assert not loop.is_alive()
    assert _prompts_at_the_engine(harness) == ["running", "patient"]
    assert not _has_status(harness, abandoned, TaskStatus.Running)


def test_a_request_past_the_waiting_limit_fails_at_once_with_its_own_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queue is bounded, and the refusal names the engine package."""
    monkeypatch.setattr(runner_module, "MAX_WAITING_REQUESTS", 1)
    harness = _Harness(tmp_path, monkeypatch, "slow")
    harness.load()
    running, waiting, excess = _named("running"), _named("waiting"), _named("excess")
    loop = threading.Thread(target=harness.runner.run_dispatch_loop)
    loop.start()
    try:
        harness._task_sender.send(running)
        assert _until(lambda: bool(harness.chunks())), "the engine never streamed"
        harness._task_sender.send(waiting)
        harness._task_sender.send(excess)
        assert _until(lambda: _has_status(harness, excess, TaskStatus.Failed))
        refusals = [
            chunk for chunk in harness.chunks() if isinstance(chunk, ErrorChunk)
        ]
        assert [chunk.error_message for chunk in refusals] == [
            request_module.WAITING_LIMIT_MESSAGE
        ]
        assert not _has_status(harness, waiting, TaskStatus.Failed)
        harness.cancel_sender.send(waiting.task_id)
        harness.cancel_sender.send(running.task_id)
        assert _until(lambda: _has_status(harness, waiting, TaskStatus.Cancelled))
    finally:
        harness._task_sender.close()
        loop.join(timeout=30)
        harness.cancel_sender.close()

    assert not loop.is_alive()
    assert _prompts_at_the_engine(harness) == ["running"]


@pytest.mark.parametrize(
    ("error", "overflow"),
    [
        ({"message": "too long", "type": "context_length_exceeded"}, True),
        (
            {
                "message": "too long",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
                "param": "messages",
            },
            True,
        ),
        (
            {"message": "bad field", "type": "invalid_request_error", "code": None},
            False,
        ),
    ],
)
def test_a_context_overflow_is_read_from_the_code_or_the_type(
    error: dict[str, object], overflow: bool
) -> None:
    """OpenAI names the overflow in ``code``; the first dialect draft used ``type``."""
    response = httpx.Response(400, json={"error": error})

    with pytest.raises(RuntimeError) as raised:
        raise_for_engine_status(response)

    assert str(raised.value).startswith(CONTEXT_LENGTH_EXCEEDED_PREFIX) is overflow
    assert str(error["message"]) in str(raised.value)


def test_a_context_overflow_keeps_the_api_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's refusal reaches the caller as a context error, not a crash."""
    harness = _Harness(tmp_path, monkeypatch, "overflow")
    harness.load()
    try:
        harness.runner._generate(_generation())
    finally:
        harness.close()

    errors = [chunk for chunk in harness.chunks() if isinstance(chunk, ErrorChunk)]
    assert len(errors) == 1
    assert errors[0].error_message.startswith(CONTEXT_LENGTH_EXCEEDED_PREFIX)
    assert "the prompt is too long" in errors[0].error_message


def test_an_overflow_refused_inside_the_stream_is_not_an_empty_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine that answers 200 and then refuses must not read as a finished reply."""
    harness = _Harness(tmp_path, monkeypatch, "stream-overflow")
    harness.load()
    try:
        harness.runner._generate(_generation())
    finally:
        harness.close()

    chunks = harness.chunks()
    errors = [chunk for chunk in chunks if isinstance(chunk, ErrorChunk)]
    assert len(errors) == 1
    assert errors[0].error_message.startswith(CONTEXT_LENGTH_EXCEEDED_PREFIX)
    assert "the prompt is too long" in errors[0].error_message
    assert not [chunk for chunk in chunks if isinstance(chunk, TokenChunk)]


def test_a_failure_inside_the_stream_ends_the_reply_with_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Text already sent stays sent; the reply ends as an error, not as a stop."""
    harness = _Harness(tmp_path, monkeypatch, "stream-failure")
    harness.load()
    try:
        harness.runner._generate(_generation())
    finally:
        harness.close()

    chunks = harness.chunks()
    errors = [chunk for chunk in chunks if isinstance(chunk, ErrorChunk)]
    tokens = [chunk for chunk in chunks if isinstance(chunk, TokenChunk)]
    assert len(errors) == 1
    assert "the decoder failed" in errors[0].error_message
    assert not errors[0].error_message.startswith(CONTEXT_LENGTH_EXCEEDED_PREFIX)
    assert [chunk.text for chunk in tokens] == ["Hel"]
    assert all(chunk.finish_reason is None for chunk in tokens)


def test_the_engines_usage_report_is_passed_on_as_it_stands() -> None:
    """Thinking and reused-prompt counts come from the engine, not from the stream."""
    usage = engine_usage(
        {
            "prompt_tokens": 25,
            "completion_tokens": 400,
            "total_tokens": 425,
            "prompt_tokens_details": {"cached_tokens": 19},
            "completion_tokens_details": {"reasoning_tokens": 400},
        }
    )
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        25,
        400,
        425,
    )
    assert usage.prompt_tokens_details.cached_tokens == 19
    assert usage.completion_tokens_details.reasoning_tokens == 400


def test_a_usage_report_without_details_counts_no_thinking() -> None:
    """An engine that reports only the two totals is believed for those."""
    usage = engine_usage({"prompt_tokens": 7, "completion_tokens": 2})
    assert usage is not None
    assert usage.prompt_tokens_details.cached_tokens == 0
    assert usage.completion_tokens_details.reasoning_tokens == 0


@pytest.mark.parametrize(
    "report",
    [
        None,
        {},
        {"completion_tokens": 5},
        {"prompt_tokens": 0, "completion_tokens": 5},
        {"prompt_tokens": 9},
        {"prompt_tokens": True, "completion_tokens": 5},
        {"prompt_tokens": 9, "completion_tokens": -1},
    ],
)
def test_a_usage_report_without_a_measured_prompt_is_no_report(
    report: dict[str, object] | None,
) -> None:
    """An unknown count is never published as zero."""
    assert engine_usage(report) is None


@pytest.mark.parametrize(
    "details",
    [
        {"completion_tokens_details": {"reasoning_tokens": 6}},
        {"completion_tokens_details": {"reasoning_tokens": -1}},
        {"completion_tokens_details": {"reasoning_tokens": "3"}},
        {"completion_tokens_details": {"reasoning_tokens": True}},
        {"completion_tokens_details": [3]},
        {"prompt_tokens_details": {"cached_tokens": 10}},
    ],
)
def test_a_detail_count_that_cannot_be_true_is_dropped(
    details: dict[str, object],
) -> None:
    """A part larger than its total, or not a count at all, reads as zero."""
    usage = engine_usage({"prompt_tokens": 9, "completion_tokens": 5, **details})
    assert usage is not None
    assert usage.prompt_tokens_details.cached_tokens == 0
    assert usage.completion_tokens_details.reasoning_tokens == 0


@pytest.mark.parametrize(
    "line",
    [
        'data: {"id": "c", "choices": [{"delta": {"content": "an \\"error\\" here"}}]}',
        'data: {"id": "c", "choices": [], "usage": {"prompt_tokens": 1}}',
        'data: {"id": "c", "error": null, "choices": [{"delta": {"content": "x"}}]}',
        "data: [DONE]",
        ": keep-alive",
        'data: {"error"',
    ],
)
def test_ordinary_stream_lines_are_not_read_as_errors(line: str) -> None:
    raise_for_stream_error(line)


def test_a_request_outside_the_dialect_never_reaches_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tools are refused with a reason before any request is sent."""
    harness = _Harness(tmp_path, monkeypatch, "normal")
    harness.load()
    try:
        harness.runner._generate(
            _generation(tools=[{"type": "function", "function": {"name": "f"}}])
        )
    finally:
        harness.close()

    errors = [chunk for chunk in harness.chunks() if isinstance(chunk, ErrorChunk)]
    assert len(errors) == 1 and "tool" in errors[0].error_message
    assert not any("request" in entry for entry in harness.record())


def test_an_engine_that_stops_serving_ends_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A not-ready health answer is a crash for the supervisor, not a ready runner."""
    harness = _Harness(tmp_path, monkeypatch, "unhealthy")
    harness.load()
    try:
        with pytest.raises(RuntimeError, match="no longer serving"):
            harness.runner._ensure_server_alive()
    finally:
        harness.close()


def test_a_dead_adapter_ends_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An adapter that died between requests is found by the idle health check."""
    harness = _Harness(tmp_path, monkeypatch, "normal")
    harness.load()
    try:
        harness.runner._ensure_server_alive()
        kill_signal = signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL
        os.kill(harness.adapter_pid(), kill_signal)
        with pytest.raises(RuntimeError, match="health check"):
            harness.runner._ensure_server_alive()
    finally:
        harness.close()


def test_a_placement_that_is_not_text_is_refused_before_anything_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedding placement stamped onto a package starts no adapter."""
    with pytest.raises(RuntimeError) as failed:
        _Harness(tmp_path, monkeypatch, "normal", task=ModelTask.TextEmbedding)

    assert engine_load_refusal_code(str(failed.value)) == "unsupported_task"
    assert "embedding" in str(failed.value)
    assert not (tmp_path / "state").exists()


def test_the_chat_body_sends_only_what_the_caller_set() -> None:
    """Unset sampling fields are left to the engine's own defaults."""
    params = _generation(temperature=0.2, stop=["END"], seed=7).task_params

    body = chat_request_body(params, MODEL)

    assert body["temperature"] == 0.2 and body["stop"] == ["END"] and body["seed"] == 7
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert not {"max_tokens", "top_p", "top_k", "chat_template_kwargs"} & set(body)


def test_images_and_logprobs_are_named_as_unsupported() -> None:
    """Each request kind outside the dialect gets its own reason."""
    assert unsupported_request_reason(_generation().task_params) is None
    images = unsupported_request_reason(_generation(images=["abc"]).task_params)
    logprobs = unsupported_request_reason(_generation(logprobs=True).task_params)
    assert images is not None and "images" in images
    assert logprobs is not None and "logprobs" in logprobs


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ('data: {"id": "chat-9", "choices": []}', "chat-9"),
        ("data: [DONE]", None),
        ("event: ping", None),
        ("data: not json", None),
        ('data: {"id": 7}', None),
        ('data: {"id": "' + "x" * 200 + '"}', None),
    ],
)
def test_the_response_id_is_read_only_from_a_well_formed_event(
    line: str, found: str | None
) -> None:
    assert response_id(line) == found


def test_bootstrap_finds_only_packages_this_node_holds(tmp_path: Path) -> None:
    """Built-in and unheld backends are left to the existing checks."""
    packages = tmp_path / "packages"
    installed = install_test_package(tmp_path, packages)

    def find(backend: str | None, build: str | None) -> InstalledEngine | None:
        return bootstrap.installed_engine_package(
            backend, build, packages_root=packages
        )

    assert find(None, None) is None
    assert find("mlx-metal", None) is None
    assert find("tensorfold-cuda", None) is None
    found = find("tensorfold-rocm", installed.digest)
    assert found is not None and found.digest == installed.digest


def test_a_placement_stamped_with_a_removed_generation_is_not_moved(
    tmp_path: Path,
) -> None:
    """A stamped build that is gone fails clearly; the active build is not substituted."""
    packages = tmp_path / "packages"
    install_test_package(tmp_path, packages)

    with pytest.raises(RuntimeError) as failed:
        bootstrap.installed_engine_package(
            "tensorfold-rocm", "f" * 64, packages_root=packages
        )

    assert str(failed.value).startswith(f"{ENGINE_UNAVAILABLE_FAILURE_MARKER}: ")
    assert not _retried_on_failure(RunnerFailed(error_message=str(failed.value)))


@pytest.mark.parametrize(
    "mode", ["empty-eof", "partial-eof", "finish-without-done", "done-without-finish"]
)
def test_premature_stream_eof_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Only the pinned finish and DONE sequence can complete generation."""
    harness = _Harness(tmp_path, monkeypatch, mode)
    harness.load()
    task = _generation()
    failures: list[RuntimeError] = []

    def dispatch() -> None:
        try:
            harness.runner.main()
        except RuntimeError as error:
            failures.append(error)

    loop = threading.Thread(target=dispatch)
    try:
        loop.start()
        harness._task_sender.send(task)
        assert _until(
            lambda: _has_status(harness, task, TaskStatus.Failed)
            or _has_status(harness, task, TaskStatus.Complete)
            or _has_status(harness, task, TaskStatus.Cancelled)
        )
        if mode == "empty-eof":
            # Retiring an unaddressable adapter may trigger the dispatcher's
            # normal shutdown cancellation before the generation callback.
            assert _has_status(harness, task, TaskStatus.Failed) or _has_status(
                harness, task, TaskStatus.Cancelled
            )
            assert harness.runner._session is not None
            assert not harness.runner._session.alive
        else:
            assert _has_status(harness, task, TaskStatus.Failed)
        assert not _has_status(harness, task, TaskStatus.Complete)
        chunks = harness.chunks()
        assert any(isinstance(chunk, ErrorChunk) for chunk in chunks)
        assert not any(
            isinstance(chunk, TokenChunk) and chunk.finish_reason is not None
            for chunk in chunks
        )
        assert (
            "incomplete"
            in str(
                next(
                    chunk.error_message
                    for chunk in chunks
                    if isinstance(chunk, ErrorChunk)
                )
            ).lower()
        )
    finally:
        harness._task_sender.close()
        loop.join(timeout=10)
        harness.close()
    assert not loop.is_alive()
    assert not failures or mode == "empty-eof"
    assert all("health check" in str(error) for error in failures)


def test_silent_cancel_releases_the_slot_for_a_waiting_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control acknowledgement frees the permit even when HTTP stays silent."""
    harness = _Harness(tmp_path, monkeypatch, "silent-keeps-open")
    harness.load()
    running, patient = _named("running"), _named("patient")
    loop = threading.Thread(target=harness.runner.main)
    try:
        loop.start()
        harness._task_sender.send(running)
        assert _until(lambda: {"silent": True} in harness.record())
        harness._task_sender.send(patient)
        assert _until(lambda: _acknowledged(harness, patient))
        harness.cancel_sender.send(running.task_id)
        assert _until(lambda: _has_status(harness, running, TaskStatus.Cancelled))
        assert _until(lambda: _has_status(harness, patient, TaskStatus.Complete))
        assert _prompts_at_the_engine(harness) == ["running", "patient"]
        assert {"cancel": "chat-1"} in harness.record()
    finally:
        harness._task_sender.close()
        loop.join(timeout=10)
        harness.close()
    assert not loop.is_alive()


@pytest.mark.parametrize(
    "mode", ["silent-before-id", "cancel-unconfirmed", "cancel-wrong-id"]
)
def test_unconfirmed_cancellation_retires_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A request without a control id cannot leave untracked engine work."""
    harness = _Harness(tmp_path, monkeypatch, mode)
    harness.load()
    old_url = harness.runner.base_url
    assert old_url is not None
    old_port = urlsplit(old_url).port
    assert old_port is not None
    task = _generation()
    worker = threading.Thread(target=harness.runner._generate, args=(task,))
    try:
        worker.start()
        assert _until(lambda: {"silent": True} in harness.record())
        harness.cancel_sender.send(task.task_id)
        worker.join(timeout=10)
        assert not worker.is_alive()
        session = harness.runner._session
        assert session is not None and not session.alive
        with pytest.raises(RuntimeError, match="health check"):
            harness.runner._ensure_server_alive()
        assert {"stop": True} in harness.record()
        received: list[bytes] = []

        class ReboundEndpoint(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                """Record any request sent after endpoint ownership was lost."""
                received.append(
                    self.rfile.read(int(self.headers.get("Content-Length", "0")))
                )
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()

        # A queued generation can reach the pool before the next health poll.
        # Reusing the former address must never disclose its prompt to a new
        # listener that has taken the retired adapter's ephemeral port.
        trap = ThreadingHTTPServer(("127.0.0.1", old_port), ReboundEndpoint)
        listener = threading.Thread(target=trap.serve_forever)
        try:
            listener.start()
            harness.runner._generate(_named("patient"))
            assert received == []
        finally:
            trap.shutdown()
            trap.server_close()
            listener.join(timeout=5)
        assert not listener.is_alive()
        assert not any(
            isinstance(chunk, TokenChunk) and chunk.finish_reason is not None
            for chunk in harness.chunks()
        )
    finally:
        harness.close()


def test_incomplete_http_response_settles_engine_work_before_reusing_the_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clean HTTP EOF need not mean the engine has stopped computing."""
    harness = _Harness(tmp_path, monkeypatch, "partial-eof-active")
    harness.load()
    running, patient = _named("running"), _named("patient")
    loop = threading.Thread(target=harness.runner.main)
    try:
        loop.start()
        harness._task_sender.send(running)
        assert _until(lambda: _has_status(harness, running, TaskStatus.Failed))
        assert {"work_released": True} in harness.record()
        assert {"cancel": "chat-1"} in harness.record()
        harness._task_sender.send(patient)
        assert _until(lambda: _has_status(harness, patient, TaskStatus.Complete))
        record = harness.record()
        release = record.index({"work_released": True})
        request_indexes = [
            index for index, entry in enumerate(record) if "request" in entry
        ]
        assert _prompts_at_the_engine(harness) == ["running", "patient"]
        assert len(request_indexes) == 2 and release < request_indexes[1]
    finally:
        harness._task_sender.close()
        loop.join(timeout=10)
        harness.close()
    assert not loop.is_alive()


def test_schema_2_runner_sends_stamped_options_and_rejects_drift_or_bad_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OP2, VE4: Estimate and load get identical options+digest; drift and unsupported required features fail load."""
    from skulk.engines.descriptor import parse_engine_descriptor, resolve_engine_options
    from skulk.engines.estimate import bind_descriptor_load_settings
    from skulk.extensions.runtime_artifacts import canonical_json
    from skulk.provisioning.tests.engine_package_fixtures import engine_descriptor_v2

    descriptor_doc = engine_descriptor_v2()
    parsed_descriptor = parse_engine_descriptor(canonical_json(descriptor_doc))
    resolved = resolve_engine_options(
        parsed_descriptor, launch_overrides={"kv_cache_dtype": "fp8"}
    )

    model_dir = tmp_path / "model-v2"
    model_dir.mkdir()
    record_path = tmp_path / "record-v2.jsonl"
    (model_dir / "mode.json").write_text(
        json.dumps({"mode": "normal", "record": str(record_path)})
    )
    installed = install_test_package(
        tmp_path,
        tmp_path / "packages-v2",
        adapter=ENGINE_ADAPTER,
        protocol=(2, 2),
        descriptor=descriptor_doc,
    )

    def model_path(*_arguments: object, **_keywords: object) -> Path:
        return model_dir

    def ignore_event(_event: Event) -> None:
        return None

    monkeypatch.setattr(request_module, "build_model_path", model_path)

    base_bound = _bound()
    base_shard = base_bound.bound_shard
    stamped_shard = base_shard.model_copy(
        update={
            "resolved_engine_build": installed.digest,
            "engine_options": resolved.options,
            "engine_options_digest": resolved.options_digest,
        }
    )
    stamped_instance = get_mlx_ring_instance(
        INSTANCE, MODEL, {NODE: RUNNER}, {RUNNER: stamped_shard}
    )
    bound = BoundInstance(
        instance=stamped_instance, bound_runner_id=RUNNER, bound_node_id=NODE
    )

    _, raw_req_settings = request_module.package_load_request(
        stamped_shard, 8192, installed.claims.drafting
    )
    est_settings = bind_descriptor_load_settings(raw_req_settings, installed.descriptor)
    assert est_settings.options == resolved.options
    assert est_settings.options_digest == resolved.options_digest

    event_sender, event_receiver = mp_channel[Event]()
    task_sender, task_receiver = mp_channel[Task]()
    cancel_sender, cancel_receiver = mp_channel[TaskId]()
    monkeypatch.setattr(event_sender, "send", ignore_event)
    runner = Runner(
        bound,
        event_sender,
        task_receiver,
        cancel_receiver,
        installed,
        context_token_limit=8192,
        state_root=tmp_path / "state-v2",
    )
    try:
        runner.handle_task(LoadModel(instance_id=INSTANCE))
        entries = [
            cast("dict[str, object]", json.loads(line))
            for line in record_path.read_text().splitlines()
        ]
        load_entry = cast("dict[str, object]", entries[0]["load"])
        assert load_entry["settings"] == est_settings.model_dump()
    finally:
        runner._teardown_server()
        for ch in (
            event_sender,
            event_receiver,
            task_sender,
            task_receiver,
            cancel_sender,
            cancel_receiver,
        ):
            ch.close()

    # Options drift returned in LoadResponse.applied fails with settings_changed.
    (model_dir / "mode.json").write_text(
        json.dumps({"mode": "drift-options", "record": str(record_path)})
    )
    event_sender2, event_receiver2 = mp_channel[Event]()
    task_sender2, task_receiver2 = mp_channel[Task]()
    cancel_sender2, cancel_receiver2 = mp_channel[TaskId]()
    monkeypatch.setattr(event_sender2, "send", ignore_event)
    drift_runner = Runner(
        bound,
        event_sender2,
        task_receiver2,
        cancel_receiver2,
        installed,
        context_token_limit=8192,
        state_root=tmp_path / "state-v2-drift",
    )
    try:
        with pytest.raises(RuntimeError) as drift_err:
            drift_runner.handle_task(LoadModel(instance_id=INSTANCE))
        assert engine_load_refusal_code(str(drift_err.value)) == "settings_changed"
    finally:
        drift_runner._teardown_server()
        for ch in (
            event_sender2,
            event_receiver2,
            task_sender2,
            task_receiver2,
            cancel_sender2,
            cancel_receiver2,
        ):
            ch.close()

    # Unknown or unimplemented required_feature on 'chat' fails load with
    # feature_unsupported, while optional unimplemented features still load.
    optional_tools_doc = engine_descriptor_v2()
    optional_tools_doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": ["text", "tools", "images", "logprobs"],
            "required_features": [],
        }
    }
    optional_installed = install_test_package(
        tmp_path,
        tmp_path / "packages-v2-opt-tools",
        adapter=ENGINE_ADAPTER,
        protocol=(2, 2),
        descriptor=optional_tools_doc,
    )
    (model_dir / "mode.json").write_text(
        json.dumps({"mode": "normal", "record": str(record_path)})
    )
    opt_sender, opt_receiver = mp_channel[Event]()
    opt_task_sender, opt_task_receiver = mp_channel[Task]()
    opt_cancel_sender, opt_cancel_receiver = mp_channel[TaskId]()
    monkeypatch.setattr(opt_sender, "send", ignore_event)
    opt_runner = Runner(
        bound.model_copy(
            update={
                "instance": get_mlx_ring_instance(
                    INSTANCE,
                    MODEL,
                    {NODE: RUNNER},
                    {
                        RUNNER: stamped_shard.model_copy(
                            update={"resolved_engine_build": optional_installed.digest}
                        )
                    },
                )
            }
        ),
        opt_sender,
        opt_task_receiver,
        opt_cancel_receiver,
        optional_installed,
        context_token_limit=8192,
        state_root=tmp_path / "state-v2-opt-tools",
    )
    try:
        opt_runner.handle_task(LoadModel(instance_id=INSTANCE))
        assert opt_runner.base_url is not None
    finally:
        opt_runner._teardown_server()
        for ch in (
            opt_sender,
            opt_receiver,
            opt_task_sender,
            opt_task_receiver,
            opt_cancel_sender,
            opt_cancel_receiver,
        ):
            ch.close()

    for required_supported in ("tools", "images", "logprobs", "multi_stream"):
        ok_feat_doc = engine_descriptor_v2()
        ok_feat_doc["operations"] = {
            "chat": {
                "interface_version": 2,
                "features": ["text", required_supported],
                "required_features": [required_supported],
            }
        }
        ok_installed = install_test_package(
            tmp_path,
            tmp_path / f"packages-v2-ok-{required_supported}",
            adapter=ENGINE_ADAPTER,
            protocol=(2, 2),
            descriptor=ok_feat_doc,
        )
        ok_sender, ok_receiver = mp_channel[Event]()
        ok_task_sender, ok_task_receiver = mp_channel[Task]()
        ok_cancel_sender, ok_cancel_receiver = mp_channel[TaskId]()
        monkeypatch.setattr(ok_sender, "send", ignore_event)
        ok_runner = Runner(
            _bound(),
            ok_sender,
            ok_task_receiver,
            ok_cancel_receiver,
            ok_installed,
            context_token_limit=8192,
            state_root=tmp_path / f"state-v2-ok-{required_supported}",
        )
        try:
            ok_runner.handle_task(LoadModel(instance_id=INSTANCE))
            assert ok_runner.base_url is not None
        finally:
            ok_runner._teardown_server()
            for ch in (
                ok_sender,
                ok_receiver,
                ok_task_sender,
                ok_task_receiver,
                ok_cancel_sender,
                ok_cancel_receiver,
            ):
                ch.close()

    for unimplemented_required in (
        "unknown_mandatory_feature",
        "foxlight.future_required",
    ):
        bad_feat_doc = engine_descriptor_v2()
        bad_feat_doc["operations"] = {
            "chat": {
                "interface_version": 2,
                "features": ["text", unimplemented_required],
                "required_features": [unimplemented_required],
            }
        }
        bad_installed = install_test_package(
            tmp_path,
            tmp_path / f"packages-v2-feat-{unimplemented_required}",
            adapter=ENGINE_ADAPTER,
            protocol=(2, 2),
            descriptor=bad_feat_doc,
        )
        event_sender3, event_receiver3 = mp_channel[Event]()
        task_sender3, task_receiver3 = mp_channel[Task]()
        cancel_sender3, cancel_receiver3 = mp_channel[TaskId]()
        monkeypatch.setattr(event_sender3, "send", ignore_event)
        feat_runner = Runner(
            _bound(),
            event_sender3,
            task_receiver3,
            cancel_receiver3,
            bad_installed,
            context_token_limit=8192,
            state_root=tmp_path / f"state-v2-feat-{unimplemented_required}",
        )
        try:
            with pytest.raises(RuntimeError) as feat_err:
                feat_runner.handle_task(LoadModel(instance_id=INSTANCE))
            assert (
                engine_load_refusal_code(str(feat_err.value)) == "feature_unsupported"
            )
        finally:
            feat_runner._teardown_server()
            for ch in (
                event_sender3,
                event_receiver3,
                task_sender3,
                task_receiver3,
                cancel_sender3,
                cancel_receiver3,
            ):
                ch.close()


PROTOCOL_2_ADAPTER = rb"""
import json, os, socketserver, struct, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _LoopbackHTTPServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

digest = os.environ["SKULK_ENGINE_BUILD_DIGEST"]
config = {"record": None, "barrier_count": 0}
record_lock = threading.Lock()
cancel_lock = threading.Lock()
cancelled_ids = set()
barrier_lock = threading.Lock()
active_prompts = []
barrier_ready = threading.Event()
release_held = threading.Event()


def record(entry):
    if config["record"] is None:
        return
    with record_lock, open(config["record"], "a") as handle:
        handle.write(json.dumps(entry) + "\n")


def event(payload):
    return ("data: " + json.dumps(payload) + "\n\n").encode()


def is_cancelled(req_id):
    with cancel_lock:
        return req_id in cancelled_ids


class Engine(BaseHTTPRequestHandler):
    def log_message(self, *_arguments):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last_content = body["messages"][-1]["content"]
        tag = last_content if isinstance(last_content, str) else "multimodal"
        req_id = f"req-{tag}"
        record({"request": body, "req_id": req_id})

        if tag == "fail-400":
            payload = json.dumps(
                {"error": {"message": "bad prompt", "type": "invalid_request_error"}}
            ).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if tag == "tools-json":
            payload = json.dumps(
                {
                    "id": req_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "checking clock",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_json_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_time",
                                            "arguments": '{"tz":"UTC"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 14,
                        "completion_tokens": 7,
                        "completion_tokens_details": {"reasoning_tokens": 2},
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def piece(delta, finish=None, logprobs=None):
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            if logprobs is not None:
                choice["logprobs"] = logprobs
            return event({"id": req_id, "choices": [choice]})

        try:
            if tag == "tools-stream":
                self.wfile.write(piece({"reasoning": "planning call"}))
                self.wfile.write(
                    piece(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_s1",
                                    "type": "function",
                                    "function": {"name": "get_time", "arguments": '{"tz":'},
                                }
                            ]
                        }
                    )
                )
                self.wfile.write(
                    piece(
                        {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"UTC"}'}},
                                {
                                    "index": 1,
                                    "id": "call_s2",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": "{}"},
                                },
                            ]
                        }
                    )
                )
                self.wfile.write(piece({}, "tool_calls"))
                self.wfile.write(
                    event(
                        {
                            "id": req_id,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 20,
                                "completion_tokens": 10,
                                "completion_tokens_details": {"reasoning_tokens": 3},
                            },
                        }
                    )
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if tag == "logprobs-stream":
                self.wfile.write(
                    piece(
                        {"content": "Hi"},
                        logprobs={
                            "content": [
                                {
                                    "token": "Hi",
                                    "logprob": -0.12,
                                    "bytes": [72, 105],
                                    "top_logprobs": [
                                        {"token": "Hi", "logprob": -0.12, "bytes": [72, 105]},
                                        {"token": "Hello", "logprob": -1.5, "bytes": [72, 101, 108, 108, 111]},
                                    ],
                                }
                            ]
                        },
                    )
                )
                self.wfile.write(piece({}, "stop"))
                self.wfile.write(
                    event(
                        {
                            "id": req_id,
                            "choices": [],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 1},
                        }
                    )
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if tag == "logprobs-holdback":
                self.wfile.write(
                    piece(
                        {"content": "<"},
                        logprobs={
                            "content": [
                                {
                                    "token": "<",
                                    "logprob": -0.1,
                                    "top_logprobs": [
                                        {"token": "<", "logprob": -0.1},
                                        {"token": ">", "logprob": -2.0},
                                    ],
                                }
                            ]
                        },
                    )
                )
                self.wfile.write(
                    piece(
                        {"content": "3"},
                        logprobs={
                            "content": [
                                {
                                    "token": "3",
                                    "logprob": -0.2,
                                    "top_logprobs": [
                                        {"token": "3", "logprob": -0.2},
                                        {"token": "4", "logprob": -1.8},
                                    ],
                                }
                            ]
                        },
                    )
                )
                self.wfile.write(
                    piece(
                        {"content": "<"},
                        logprobs={
                            "content": [
                                {
                                    "token": "<",
                                    "logprob": -0.5,
                                    "top_logprobs": [
                                        {"token": "<", "logprob": -0.5},
                                    ],
                                }
                            ]
                        },
                    )
                )
                self.wfile.write(piece({}, "stop"))
                self.wfile.write(
                    event(
                        {
                            "id": req_id,
                            "choices": [],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 3},
                        }
                    )
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if tag.startswith("barrier-"):
                self.wfile.write(piece({"content": f"start:{tag}"}))
                self.wfile.flush()
                with barrier_lock:
                    active_prompts.append(tag)
                    if len(active_prompts) >= config["barrier_count"]:
                        barrier_ready.set()
                if not barrier_ready.wait(timeout=10.0):
                    self.wfile.write(
                        event({"id": req_id, "error": {"message": "barrier timed out"}})
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                self.wfile.write(piece({"content": f":done:{tag}"}))
                self.wfile.write(piece({}, "stop"))
                self.wfile.write(
                    event(
                        {
                            "id": req_id,
                            "choices": [],
                            "usage": {"prompt_tokens": 6, "completion_tokens": 2},
                        }
                    )
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if tag.startswith("silent-"):
                self.wfile.write(piece({"content": f"started:{tag}"}))
                self.wfile.flush()
                record({"silent": req_id})
                deadline = time.monotonic() + 15.0
                while not is_cancelled(req_id) and time.monotonic() < deadline:
                    time.sleep(0.02)
                return

            if tag.startswith("hold-"):
                self.wfile.write(piece({"content": f"holding:{tag}"}))
                self.wfile.flush()
                record({"holding": req_id})
                deadline = time.monotonic() + 15.0
                while (
                    not release_held.is_set()
                    and not is_cancelled(req_id)
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                if is_cancelled(req_id):
                    return
                self.wfile.write(piece({"content": f":released:{tag}"}))
                self.wfile.write(piece({}, "stop"))
                self.wfile.write(
                    event(
                        {
                            "id": req_id,
                            "choices": [],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                        }
                    )
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if tag == "multimodal":
                image_urls = [
                    part["image_url"]["url"]
                    for part in last_content
                    if isinstance(part, dict) and part.get("type") == "image_url"
                ]
                self.wfile.write(piece({"content": f"saw {len(image_urls)} image(s)"}))
                self.wfile.write(piece({}, "stop"))
                self.wfile.write(
                    event(
                        {
                            "id": req_id,
                            "choices": [],
                            "usage": {"prompt_tokens": 15, "completion_tokens": 4},
                        }
                    )
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self.wfile.write(piece({"content": f"reply:{tag}"}))
            self.wfile.write(piece({}, "stop"))
            self.wfile.write(
                event(
                    {
                        "id": req_id,
                        "choices": [],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    }
                )
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def read_frame():
    head = sys.stdin.buffer.read(4)
    if not head:
        return None
    (length,) = struct.unpack(">I", head)
    return json.loads(sys.stdin.buffer.read(length))


def send(message):
    body = json.dumps(message, separators=(",", ":")).encode()
    sys.stdout.buffer.write(struct.pack(">I", len(body)) + body)
    sys.stdout.buffer.flush()


server = None
while True:
    request = read_frame()
    if request is None:
        break
    kind = request["type"]
    base = {"type": kind, "sequence": request["sequence"], "build_digest": digest}
    if kind == "hello":
        send({**base, "version": max(request["versions"])})
    elif kind == "estimate":
        with open(os.path.join(request["model"]["directory"], "mode.json")) as handle:
            config.update(json.load(handle))
        record({"estimate": request})
        send({**base, **config["estimate"]})
    elif kind == "load":
        with open(os.path.join(request["model"]["directory"], "mode.json")) as handle:
            config.update(json.load(handle))
        record({"load": request})
        server = _LoopbackHTTPServer(("127.0.0.1", 0), Engine)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        send(
            {
                **base,
                "endpoint_port": server.server_address[1],
                "applied": dict(request["settings"]),
            }
        )
    elif kind == "health":
        send({**base, "ready": True})
    elif kind == "cancel":
        req_id = request["request_id"]
        record({"cancel": req_id})
        with cancel_lock:
            cancelled_ids.add(req_id)
        if req_id.startswith("req-silent-"):
            release_held.set()
        send({**base, "request_id": req_id, "acknowledged": True})
    elif kind == "unload":
        release_held.set()
        record({"unload": request["instance_id"]})
        send({**base, "released": True})
    elif kind == "stop":
        release_held.set()
        record({"stop": True})
        send(base)
        break
"""


def _p2_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    features: list[str],
    max_parallel_streams: int | None = 2,
    barrier_count: int = 0,
    installing: bool = False,
) -> tuple[
    Runner,
    list[Event],
    MpSender[Task],
    MpSender[TaskId],
    Path,
    InstalledEngine,
    Callable[[], None],
]:
    from pydantic import JsonValue

    from skulk.provisioning.tests.engine_package_fixtures import engine_descriptor_v2

    descriptor = engine_descriptor_v2()
    chat_op: dict[str, JsonValue] = {
        "interface_version": 2,
        "features": list(features),
        "required_features": ["text"],
    }
    if max_parallel_streams is not None:
        chat_op["max_parallel_streams"] = max_parallel_streams
    descriptor["operations"] = {"chat": chat_op}
    descriptor["inspect"] = {"supported": False, "timeout_seconds": 10}
    descriptor["options_schema"] = None
    descriptor["option_defaults"] = {}

    model_dir = tmp_path / "model-p2"
    model_dir.mkdir(exist_ok=True)
    record_path = tmp_path / "record-p2.jsonl"
    (model_dir / "mode.json").write_text(
        json.dumps({"record": str(record_path), "barrier_count": barrier_count})
    )
    installed = install_test_package(
        tmp_path,
        tmp_path / "packages-p2",
        adapter=PROTOCOL_2_ADAPTER,
        protocol=(2, 2),
        descriptor=descriptor,
    )

    def model_path(*_arguments: object, **_keywords: object) -> Path:
        return model_dir

    monkeypatch.setattr(request_module, "build_model_path", model_path)
    events: list[Event] = []
    events_lock = threading.Lock()

    def capture(event: Event) -> None:
        with events_lock:
            events.append(event)

    event_sender, event_receiver = mp_channel[Event]()
    task_sender, task_receiver = mp_channel[Task]()
    cancel_sender, cancel_receiver = mp_channel[TaskId]()
    monkeypatch.setattr(event_sender, "send", capture)

    runner = Runner(
        _bound(),
        event_sender,
        task_receiver,
        cancel_receiver,
        None if installing else installed,
        context_token_limit=8192,
        find_installed=lambda: installed,
        state_root=tmp_path / "state-p2",
    )

    def close() -> None:
        runner._teardown_server()
        for ch in (
            event_sender,
            event_receiver,
            task_sender,
            task_receiver,
            cancel_sender,
            cancel_receiver,
        ):
            ch.close()

    return runner, events, task_sender, cancel_sender, record_path, installed, close


@pytest.mark.parametrize(
    ("shape", "accepted"),
    [
        ("single", True),
        ("array", True),
        ("missing", False),
        ("partial", False),
        ("gpu", False),
        ("multiple", False),
        ("over_load", False),
        ("over_steady", False),
    ],
)
def test_whole_file_estimate_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, accepted: bool
) -> None:
    """Only an explicit, bounded host pool may reach load in either wire form."""
    from skulk.shared.models.engine_memory_settings import EngineMemorySettings
    from skulk.shared.models.package_residency import FileProfile, FileReservation
    from skulk.worker.runner.engine_package import residency

    runner, _, _, _, records, installed, close = _p2_harness(
        tmp_path, monkeypatch, features=["text"], max_parallel_streams=1
    )
    try:
        profile = FileProfile(
            mode="unified_disk_rows",
            revision="a" * 40,
            inventory="b" * 64,
            weight="c" * 64,
            resident="d" * 64,
            options="e" * 64,
            context=8192,
            load=100,
            steady=80,
            scratch=1,
        )
        reservation = FileReservation(
            build=installed.digest, backend="sample-metal", profile=profile, eligible=1
        )
        policy = EngineMemorySettings(file_reservation=reservation)
        runner.shard_metadata = runner.shard_metadata.model_copy(
            update={"memory_settings": policy}
        )
        # The fixture has no Metal hardware or model files. Exercise the real
        # framed estimate and load exchange after the separate inventory check.
        def checked_inventory(*_args: object) -> None:
            pass

        monkeypatch.setattr(residency, "verify_file_load", checked_inventory)
        host = dict(pool="host", load_bytes=100, steady_bytes=80)
        if shape == "missing":
            host = dict(pool="host")
        elif shape == "partial":
            host = dict(pool="host", load_bytes=100)
        elif shape == "over_load":
            host["load_bytes"] = 101
        elif shape == "over_steady":
            host["steady_bytes"] = 81
        gpu = dict(pool="gpu", load_bytes=1, steady_bytes=1)
        pools = (
            [host, gpu] if shape == "multiple" else [gpu if shape == "gpu" else host]
        )
        mode = tmp_path / "model-p2" / "mode.json"
        config = cast("dict[str, object]", json.loads(mode.read_bytes()))
        config["estimate"] = host if shape == "single" else {"pools": pools}
        mode.write_text(json.dumps(config))
        task = LoadModel(instance_id=INSTANCE)
        if accepted:
            runner.handle_task(task)
            assert isinstance(runner.current_status, RunnerReady)
        else:
            with pytest.raises(RuntimeError, match="Whole-file estimate changed"):
                runner.handle_task(task)
        calls = _read_records(records)
        assert sum("estimate" in call for call in calls) == 1
        assert sum("load" in call for call in calls) == int(accepted)
    finally:
        close()


def _read_records(record_path: Path) -> list[dict[str, object]]:
    if not record_path.exists():
        return []
    return [
        cast("dict[str, object]", json.loads(line))
        for line in record_path.read_text().splitlines()
    ]


def _task_has_status(events: list[Event], task: Task, status: TaskStatus) -> bool:
    return any(
        isinstance(e, TaskStatusUpdated)
        and e.task_id == task.task_id
        and e.task_status == status
        for e in list(events)
    )


def _task_acknowledged(events: list[Event], task: Task) -> bool:
    return any(
        isinstance(e, TaskAcknowledged) and e.task_id == task.task_id
        for e in list(events)
    )


def _task_chunks(events: list[Event], task: TextGeneration) -> list[object]:
    return [
        e.chunk
        for e in list(events)
        if isinstance(e, ChunkGenerated) and e.command_id == task.command_id
    ]


def test_package_load_request_respects_descriptor_multi_stream_and_host_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OP1: Multi-stream Protocol 2 requests parallel_streams > 1 bounded by descriptor and host cap."""
    from skulk.engines.descriptor import parse_engine_descriptor
    from skulk.extensions.runtime_artifacts import canonical_json
    from skulk.provisioning.tests.engine_package_fixtures import engine_descriptor_v2

    def _model_path(*_arguments: object, **_keywords: object) -> Path:
        return tmp_path

    monkeypatch.setattr(request_module, "build_model_path", _model_path)
    shard = _bound().bound_shard

    # Schema 1 (no descriptor) stays strictly single-stream.
    _, v1_settings = request_module.package_load_request(shard, 8192, False)
    assert v1_settings.parallel_streams == 1

    # Schema 2 without multi_stream stays single-stream even with max_parallel_streams=4.
    single_desc = parse_engine_descriptor(canonical_json(engine_descriptor_v2()))
    _, single_settings = request_module.package_load_request(
        shard, 8192, False, descriptor=single_desc
    )
    assert single_settings.parallel_streams == 1

    # Schema 2 with multi_stream and max_parallel_streams=6 requests 6.
    multi_doc = engine_descriptor_v2()
    multi_doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": ["text", "usage", "multi_stream"],
            "required_features": ["text"],
            "max_parallel_streams": 6,
        }
    }
    multi_desc = parse_engine_descriptor(canonical_json(multi_doc))
    _, multi_settings = request_module.package_load_request(
        shard, 8192, False, descriptor=multi_desc
    )
    assert multi_settings.parallel_streams == 6

    # Explicit cap and env cap both bound parallel_streams cleanly.
    _, capped_settings = request_module.package_load_request(
        shard, 8192, False, descriptor=multi_desc, max_parallel_streams=3
    )
    assert capped_settings.parallel_streams == 3
    monkeypatch.setenv(request_module.MAX_PARALLEL_STREAMS_ENV, "2")
    _, env_capped = request_module.package_load_request(
        shard, 8192, False, descriptor=multi_desc
    )
    assert env_capped.parallel_streams == 2


def test_protocol_2_chat_parity_tools_images_logprobs_reasoning_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EP07: Protocol 2 package serves streamed/JSON tools, vision images, logprobs, reasoning, and usage."""
    import base64

    tool_def = {
        "type": "function",
        "function": {"name": "get_time", "parameters": {"type": "object"}},
    }
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode("ascii")
    runner, events, _, _, record_path, _, close = _p2_harness(
        tmp_path,
        monkeypatch,
        features=[
            "text",
            "usage",
            "reasoning",
            "tools",
            "images",
            "logprobs",
            "multi_stream",
        ],
        max_parallel_streams=2,
    )
    try:
        runner.handle_task(LoadModel(instance_id=INSTANCE))

        # 1. Streamed tools + reasoning + parallel tool calls + usage.
        t_tools = _generation(
            input=[InputMessage(role="user", content="tools-stream")],
            tools=[tool_def],
            tool_choice="auto",
            parallel_tool_calls=True,
        )
        runner._generate(t_tools)
        tool_chunks = _task_chunks(events, t_tools)
        thinking = [
            c for c in tool_chunks if isinstance(c, TokenChunk) and c.is_thinking
        ]
        assert "".join(c.text for c in thinking) == "planning call"
        tc_chunk = next(c for c in tool_chunks if isinstance(c, ToolCallChunk))
        assert tc_chunk.finish_reason == "tool_calls"
        assert [(tc.id, tc.name, tc.arguments) for tc in tc_chunk.tool_calls] == [
            ("call_s1", "get_time", '{"tz":"UTC"}'),
            ("call_s2", "get_weather", "{}"),
        ]
        assert tc_chunk.usage is not None
        assert tc_chunk.usage.prompt_tokens == 20
        assert tc_chunk.usage.completion_tokens == 10
        assert tc_chunk.usage.completion_tokens_details.reasoning_tokens == 3
        assert tc_chunk.stats is not None

        # 2. Non-streamed JSON tool response.
        t_json_tools = _generation(
            input=[InputMessage(role="user", content="tools-json")],
            tools=[tool_def],
        )
        runner._generate(t_json_tools)
        json_chunks = _task_chunks(events, t_json_tools)
        assert any(
            isinstance(c, TokenChunk) and c.is_thinking and c.text == "checking clock"
            for c in json_chunks
        )
        json_tc = next(c for c in json_chunks if isinstance(c, ToolCallChunk))
        assert json_tc.tool_calls[0].id == "call_json_1"
        assert json_tc.tool_calls[0].name == "get_time"
        assert json_tc.usage is not None
        assert json_tc.usage.completion_tokens_details.reasoning_tokens == 2

        # 3. Vision images spliced into OpenAI image_url data URIs.
        t_img = _generation(
            input=[InputMessage(role="user", content="describe")],
            images=[png_b64],
            chat_template_messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image"},
                    ],
                }
            ],
        )
        runner._generate(t_img)
        img_chunks = _task_chunks(events, t_img)
        assert "".join(
            c.text for c in img_chunks if isinstance(c, TokenChunk)
        ) == "saw 1 image(s)"
        sent_img_req = next(
            cast("dict[str, object]", entry["request"])
            for entry in _read_records(record_path)
            if entry.get("req_id") == "req-multimodal"
        )
        sent_msgs = cast("list[dict[str, object]]", sent_img_req["messages"])
        sent_parts = cast("list[dict[str, object]]", sent_msgs[0]["content"])
        assert sent_parts[1] == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{png_b64}"},
        }

        # 4. Logprobs + top_logprobs on TokenChunk.
        t_lp = _generation(
            input=[InputMessage(role="user", content="logprobs-stream")],
            logprobs=True,
            top_logprobs=2,
        )
        runner._generate(t_lp)
        lp_chunks = [
            c
            for c in _task_chunks(events, t_lp)
            if isinstance(c, TokenChunk) and c.text
        ]
        assert len(lp_chunks) == 1
        assert lp_chunks[0].text == "Hi"
        assert lp_chunks[0].logprob == pytest.approx(-0.12)
        assert lp_chunks[0].top_logprobs is not None
        assert [t.token for t in lp_chunks[0].top_logprobs] == ["Hi", "Hello"]
    finally:
        close()


def test_protocol_2_multi_slot_concurrent_execution_and_error_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EP07: Two requests execute simultaneously on a parallel_streams=2 build and isolate errors."""
    runner, events, task_sender, _, record_path, _, close = _p2_harness(
        tmp_path,
        monkeypatch,
        features=["text", "usage", "multi_stream"],
        max_parallel_streams=2,
        barrier_count=2,
        installing=True,
    )
    loop = threading.Thread(target=runner.main)
    try:
        loop.start()
        load = LoadModel(instance_id=INSTANCE)
        task_sender.send(load)
        assert _until(
            lambda: _task_has_status(events, load, TaskStatus.Complete), timeout=30.0
        )
        assert runner._max_concurrency == 2
        load_rec = next(
            cast("dict[str, dict[str, object]]", e["load"])
            for e in _read_records(record_path)
            if "load" in e
        )
        assert load_rec["settings"]["parallel_streams"] == 2

        # Both barrier tasks must be simultaneously inside the adapter HTTP handler
        # to release the barrier (would deadlock under serial execution).
        t1 = _named("barrier-1")
        t2 = _named("barrier-2")
        task_sender.send(t1)
        task_sender.send(t2)
        assert _until(lambda: _task_has_status(events, t1, TaskStatus.Complete))
        assert _until(lambda: _task_has_status(events, t2, TaskStatus.Complete))

        for task, label in ((t1, "barrier-1"), (t2, "barrier-2")):
            chunks = [
                c for c in _task_chunks(events, task) if isinstance(c, TokenChunk)
            ]
            assert "".join(c.text for c in chunks) == f"start:{label}:done:{label}"
            terminal = next(c for c in chunks if c.finish_reason is not None)
            assert terminal.stats is not None and terminal.stats.serving_batches is True

        # Independent error isolation: one failing request does not harm a concurrent sibling.
        t_fail = _named("fail-400")
        t_ok = _named("ok-sibling")
        task_sender.send(t_fail)
        task_sender.send(t_ok)
        assert _until(lambda: _task_has_status(events, t_fail, TaskStatus.Failed))
        assert _until(lambda: _task_has_status(events, t_ok, TaskStatus.Complete))
        assert any(isinstance(c, ErrorChunk) for c in _task_chunks(events, t_fail))
        assert (
            "".join(
                c.text
                for c in _task_chunks(events, t_ok)
                if isinstance(c, TokenChunk)
            )
            == "reply:ok-sibling"
        )
    finally:
        task_sender.close()
        loop.join(timeout=30)
        if not loop.is_alive():
            close()
    assert not loop.is_alive()


def test_protocol_2_multi_slot_cancels_active_sibling_and_queued_waiter_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EP07: Cancelling one active stream preserves its sibling; queued tasks drop promptly."""
    runner, events, task_sender, cancel_sender, record_path, _, close = _p2_harness(
        tmp_path,
        monkeypatch,
        features=["text", "usage", "multi_stream"],
        max_parallel_streams=2,
    )
    loop = threading.Thread(target=runner.main)
    try:
        loop.start()
        load = LoadModel(instance_id=INSTANCE)
        task_sender.send(load)
        assert _until(
            lambda: _task_has_status(events, load, TaskStatus.Complete), timeout=30.0
        )

        # Fill both slots: slot 1 is silent-1 (will be cancelled), slot 2 is hold-1 (must survive).
        t_silent = _named("silent-1")
        t_hold = _named("hold-1")
        task_sender.send(t_silent)
        task_sender.send(t_hold)
        assert _until(
            lambda: {"silent": "req-silent-1"} in _read_records(record_path)
            and {"holding": "req-hold-1"} in _read_records(record_path)
        )

        # Queue two additional tasks behind the two active slots.
        t_q1 = _named("queued-keep")
        t_q2 = _named("queued-cancel")
        task_sender.send(t_q1)
        task_sender.send(t_q2)
        assert _until(
            lambda: _task_acknowledged(events, t_q1)
            and _task_acknowledged(events, t_q2)
        )

        # Cancel the SECOND queued task while both slots are still occupied!
        cancel_sender.send(t_q2.task_id)
        assert _until(lambda: _task_has_status(events, t_q2, TaskStatus.Cancelled))
        assert not any(
            e.get("req_id") == "req-queued-cancel" for e in _read_records(record_path)
        )

        # Cancel the active silent-1 stream; adapter cancels ONLY req-silent-1
        # and releases hold-1 so hold-1 and queued-keep both complete cleanly.
        cancel_sender.send(t_silent.task_id)
        assert _until(lambda: _task_has_status(events, t_silent, TaskStatus.Cancelled))
        assert _until(lambda: _task_has_status(events, t_hold, TaskStatus.Complete))
        assert _until(lambda: _task_has_status(events, t_q1, TaskStatus.Complete))
        assert {"cancel": "req-silent-1"} in _read_records(record_path)
        assert (
            "".join(
                c.text
                for c in _task_chunks(events, t_hold)
                if isinstance(c, TokenChunk)
            )
            == "holding:hold-1:released:hold-1"
        )
        assert (
            "".join(
                c.text
                for c in _task_chunks(events, t_q1)
                if isinstance(c, TokenChunk)
            )
            == "reply:queued-keep"
        )
    finally:
        task_sender.close()
        loop.join(timeout=30)
        if not loop.is_alive():
            close()
    assert not loop.is_alive()


def test_logprobs_preserved_across_scaffolding_scrub_holdback_and_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Held-back prefix tokens like '<' retain their exact logprobs on release and flush."""
    from skulk.api.types import TopLogprobItem

    # Direct unit test of the scrub buffer: '<' then '3', scaffold removal, and flush.
    buf = runner_module._LogprobScaffoldingScrub()
    top_lt = [TopLogprobItem(token="<", logprob=-0.1)]
    top_3 = [TopLogprobItem(token="3", logprob=-0.2)]
    assert buf.feed("<", -0.1, top_lt) == []
    released = buf.feed("3", -0.2, top_3)
    assert [(p.text, p.logprob, p.top_logprobs) for p in released] == [
        ("<", -0.1, top_lt),
        ("3", -0.2, top_3),
    ]
    # Split scaffolding tag is stripped while the following real token keeps its logprob.
    assert buf.feed("<", -0.01, None) == []
    assert buf.feed("tool_call", -0.02, None) == []
    assert buf.feed(">", -0.03, None) == []
    assert [(p.text, p.logprob) for p in buf.feed("ok", -0.4, None)] == [("ok", -0.4)]
    # Trailing held-back '<' keeps its logprob on flush().
    top_tail = [TopLogprobItem(token="<", logprob=-0.5)]
    assert buf.feed("<", -0.5, top_tail) == []
    flushed = buf.flush()
    assert [(p.text, p.logprob, p.top_logprobs) for p in flushed] == [
        ("<", -0.5, top_tail)
    ]

    # Whole-token preservation: a token ending with '<' must NOT be split into
    # duplicate logprob entries when held back and later released.
    buf2 = runner_module._LogprobScaffoldingScrub()
    top_a_lt = [TopLogprobItem(token="a<", logprob=-0.3)]
    top_3_b = [TopLogprobItem(token="3", logprob=-0.4)]
    assert buf2.feed("a<", -0.3, top_a_lt) == []
    released2 = buf2.feed("3", -0.4, top_3_b)
    assert [(p.text, p.logprob, p.top_logprobs) for p in released2] == [
        ("a<", -0.3, top_a_lt),
        ("3", -0.4, top_3_b),
    ]

    # Complete marker spanning a token that also ends in another prefix strips
    # cleanly without separating its fragments across emissions.
    buf3 = runner_module._LogprobScaffoldingScrub()
    assert buf3.feed("a<", -0.1, None) == []
    emitted_mid = buf3.feed("tool_call>b<", -0.2, None)
    assert [(p.text, p.logprob) for p in emitted_mid] == [("a", -0.1)]
    emitted_end = buf3.feed("!", -0.3, None)
    assert [(p.text, p.logprob) for p in emitted_end] == [
        ("b<", -0.2),
        ("!", -0.3),
    ]
    assert buf3.flush() == []

    # Overlapping short/long marker prefixes (e.g. `<｜DSML｜` vs
    # `<｜DSML｜function_calls>`, `<atem:` vs `<atem:function_calls>`) must
    # hold the raw prefix before stripping so output matches StreamingScaffoldingScrub.
    for parts, expected in [
        (["<｜DSML｜", "function_calls>"], []),
        (["<atem:", "function_calls>"], []),
        (["<atem:", "invoke>"], [("invoke>", -0.2)]),
        (["x<｜DSML｜", "function_calls>"], [("x", -0.1)]),
    ]:
        overlap_buf = runner_module._LogprobScaffoldingScrub()
        out_pieces: list[tuple[str, float | None]] = []
        for idx, part in enumerate(parts):
            lp = -0.1 * (idx + 1)
            for piece in overlap_buf.feed(part, lp, None):
                out_pieces.append((piece.text, piece.logprob))
        for piece in overlap_buf.flush():
            out_pieces.append((piece.text, piece.logprob))
        assert out_pieces == [(t, pytest.approx(score)) for t, score in expected]

    # End-to-end through the real Protocol 2 runner stream.
    runner, events, _, _, _, _, close = _p2_harness(
        tmp_path,
        monkeypatch,
        features=["text", "usage", "logprobs"],
        max_parallel_streams=1,
    )
    try:
        runner.handle_task(LoadModel(instance_id=INSTANCE))
        t_lp = _generation(
            input=[InputMessage(role="user", content="logprobs-holdback")],
            logprobs=True,
            top_logprobs=2,
        )
        runner._generate(t_lp)
        lp_chunks = [
            c
            for c in _task_chunks(events, t_lp)
            if isinstance(c, TokenChunk) and c.text
        ]
        assert [(c.text, c.logprob) for c in lp_chunks] == [
            ("<", pytest.approx(-0.1)),
            ("3", pytest.approx(-0.2)),
            ("<", pytest.approx(-0.5)),
        ]
        assert lp_chunks[0].top_logprobs is not None
        assert [t.token for t in lp_chunks[0].top_logprobs] == ["<", ">"]
        assert lp_chunks[1].top_logprobs is not None
        assert [t.token for t in lp_chunks[1].top_logprobs] == ["3", "4"]
        assert lp_chunks[2].top_logprobs is not None
        assert [t.token for t in lp_chunks[2].top_logprobs] == ["<"]
    finally:
        close()


def test_json_completion_scrubs_no_tools_scaffolding_and_preserves_logprobs() -> None:
    """Non-streamed JSON completions scrub no-tools control markers while keeping thinking and logprobs."""
    from skulk.api.types import TopLogprobItem

    thinking = TokenChunk(
        model=MODEL, text="thinking<tool_call>", token_id=-1, usage=None, is_thinking=True
    )
    plain = TokenChunk(
        model=MODEL, text="<tool_call>payload</tool_call>", token_id=-1, usage=None
    )
    scrubbed_plain = runner_module._scrub_json_content_chunks(
        [thinking, plain],
        model_id=MODEL,
        allow_logprobs=False,
    )
    assert [(c.text, c.is_thinking) for c in scrubbed_plain] == [
        ("thinking<tool_call>", True),
        ("payload", False),
    ]

    top_p = [TopLogprobItem(token="payload", logprob=-0.25)]
    lp_chunks = [
        thinking,
        TokenChunk(
            model=MODEL, text="<tool_call>", token_id=-1, usage=None, logprob=-0.05
        ),
        TokenChunk(
            model=MODEL,
            text="payload",
            token_id=-1,
            usage=None,
            logprob=-0.25,
            top_logprobs=top_p,
        ),
        TokenChunk(
            model=MODEL, text="</tool_call>", token_id=-1, usage=None, logprob=-0.05
        ),
    ]
    scrubbed_lp = runner_module._scrub_json_content_chunks(
        lp_chunks,
        model_id=MODEL,
        allow_logprobs=True,
    )
    assert [(c.text, c.is_thinking, c.logprob, c.top_logprobs) for c in scrubbed_lp] == [
        ("thinking<tool_call>", True, None, None),
        ("payload", False, -0.25, top_p),
    ]


def test_protocol1_downgrade_refuses_schema2_build_declaring_v2_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Schema 2 build declaring v2 chat features fails before readiness if its adapter negotiates protocol 1."""
    runner, events, _, _, _, _, close = _p2_harness(
        tmp_path,
        monkeypatch,
        features=["text", "usage", "tools"],
        max_parallel_streams=1,
    )

    class _V1OnlySession:
        version = 1
        alive = True

        def __enter__(self) -> "_V1OnlySession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def close(self) -> None:
            return None

        def unload(self, **_kwargs: object) -> None:
            return None

    def _open_v1_session(_launch: object) -> _V1OnlySession:
        return _V1OnlySession()

    monkeypatch.setattr(runner_module, "adapter_session", _open_v1_session)
    try:
        from skulk.shared.types.events import RunnerStatusUpdated

        with pytest.raises(RuntimeError, match="feature_unsupported"):
            runner.handle_task(LoadModel(instance_id=INSTANCE))
        assert not isinstance(runner.current_status, RunnerReady)
        assert not any(
            isinstance(event, RunnerStatusUpdated)
            and isinstance(event.runner_status, RunnerReady)
            for event in events
        )
    finally:
        close()
