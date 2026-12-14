"""Adapter session lifecycle against a real stdlib adapter process.

The fake adapter below speaks the protocol with its own framing, as a package
would. Each test chooses a behaviour with a mode argument, so the host is
exercised against real pipes, real exits and real process groups.
"""

import os
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from skulk.engines.adapter import (
    AdapterFailedError,
    AdapterRefusedError,
    AdapterSession,
)
from skulk.engines.protocol import LoadSettings, ModelIdentity

DIGEST = "c" * 64

FAKE_ADAPTER = r"""
import json, os, struct, subprocess, sys, time

mode, digest, pid_file = sys.argv[1], sys.argv[2], sys.argv[3]
reported_digest = "0" * 64 if mode == "wrong_digest" else digest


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


while True:
    request = read_frame()
    if request is None:
        break
    kind = request["type"]
    base = {"type": kind, "sequence": request["sequence"], "build_digest": reported_digest}
    if kind == "hello":
        if mode == "strict_v1":
            send({**base, "version": 1})
        else:
            send({**base, "version": max(request["versions"])})
    elif kind == "describe":
        if mode == "hang":
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            with open(pid_file, "w") as handle:
                handle.write(str(child.pid))
            time.sleep(600)
        if mode == "exit":
            sys.exit(0)
        if mode == "junk":
            sys.stdout.buffer.write(struct.pack(">I", 5) + b"nope!")
            sys.stdout.buffer.flush()
            continue
        if mode == "wrong_sequence":
            base["sequence"] += 1
        send({**base, "engine_version": "0.1.0", "model_families": ["qwen"]})
    elif kind == "probe":
        send({**base, "usable": True, "detail": "ok"})
    elif kind == "inspect":
        if mode == "inspect_hang":
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            with open(pid_file, "w") as handle:
                handle.write(str(child.pid))
            time.sleep(600)
        if mode == "inspect_incompatible":
            send({**base, "result": "incompatible", "reason_code": "encoding_excluded", "detail": "nf4 excluded"})
        else:
            send({**base, "result": "compatible", "reason_code": None, "detail": "ok"})
    elif kind == "prepare":
        if mode == "prepare_hang":
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            with open(pid_file, "w") as handle:
                handle.write(str(child.pid))
            time.sleep(600)
        if mode == "prepare_mutate_model":
            with open(os.path.join(request["model"]["directory"], "tampered.txt"), "w") as handle:
                handle.write("mutated")
            out = os.path.join(request["cache_directory"], "artifact")
            os.makedirs(out, exist_ok=True)
            send({**base, "prepared_directory": out, "bytes_used": 7, "reused": False})
            continue
        if mode == "prepare_over_budget":
            out = os.path.join(request["cache_directory"], "artifact")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "big.bin"), "wb") as handle:
                handle.write(b"x" * (request["max_bytes"] + 128))
            send({**base, "prepared_directory": out, "bytes_used": 16, "reused": False})
            continue
        if mode == "prepare_escape":
            outside = os.path.abspath(os.path.join(request["cache_directory"], "..", "escaped-prep"))
            os.makedirs(outside, exist_ok=True)
            send({**base, "prepared_directory": outside, "bytes_used": 0, "reused": False})
            continue
        out = os.path.join(request["cache_directory"], request["prepare_key"])
        reused = os.path.isdir(out)
        os.makedirs(out, exist_ok=True)
        blob = os.path.join(out, "graph.bin")
        if not reused:
            with open(blob, "wb") as handle:
                handle.write(b"compiled-graph")
        send({**base, "prepared_directory": out, "bytes_used": os.path.getsize(blob), "reused": reused})
    elif kind == "estimate":
        if mode == "strict_v1":
            if "options" in request["settings"] or "options_digest" in request["settings"]:
                send({**base, "type": "error", "code": "invalid_request", "message": "unexpected v2 fields"})
                continue
        send({**base, "pool": "gpu", "load_bytes": None, "steady_bytes": 512})
    elif kind == "load":
        if mode == "strict_v1":
            if "options" in request["settings"] or "options_digest" in request["settings"]:
                send({**base, "type": "error", "code": "invalid_request", "message": "unexpected v2 fields"})
                continue
            applied_v1 = {
                k: request["settings"][k]
                for k in ("context_tokens", "parallel_streams", "cache_precision", "drafting")
            }
            send({**base, "endpoint_port": 9999, "applied": applied_v1})
            continue
        if mode == "refuse_load":
            send({**base, "type": "error", "code": "load_refused",
                  "message": "checkpoint is not a supported layout"})
        else:
            applied = dict(request["settings"])
            if mode == "shrink":
                applied["context_tokens"] //= 2
            send({**base, "endpoint_port": 9999, "applied": applied})
    elif kind == "health":
        send({**base, "ready": True})
    elif kind == "cancel":
        send({**base, "request_id": request["request_id"], "acknowledged": True})
    elif kind == "unload":
        send({**base, "released": True})
    elif kind == "stop":
        with open(pid_file, "w") as handle:
            handle.write("stop received")
        send(base)
        break
"""

MODEL = ModelIdentity(
    model_id="Qwen/Example", source_revision="d" * 40, directory="/models/example"
)
SETTINGS = LoadSettings(
    context_tokens=32768, parallel_streams=4, cache_precision="f16", drafting=False
)


def _session(
    tmp_path: Path, mode: str, digest: str = DIGEST
) -> tuple[AdapterSession, Path]:
    script = tmp_path / "adapter.py"
    script.write_text(FAKE_ADAPTER)
    pid_file = tmp_path / "grandchild.pid"
    stderr = (tmp_path / "stderr.log").open("wb")
    session = AdapterSession(
        command=[sys.executable, "-I", "-B", str(script), mode, digest, str(pid_file)],
        environment={"PATH": "/usr/bin:/bin"},
        working_directory=tmp_path,
        stderr=stderr,
        build_digest=DIGEST,
    )
    return session, pid_file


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


def test_full_lifecycle_and_clean_stop(tmp_path: Path) -> None:
    """Every call is answered, the version is negotiated and close stops the process."""
    session, stop_marker = _session(tmp_path, "normal")
    assert session.start() == 2 and session.version == 2
    described = session.describe()
    assert described.model_families == ("qwen",)
    assert session.probe().usable
    assert (
        session.estimate(instance_id="i1", model=MODEL, settings=SETTINGS).steady_bytes
        == 512
    )
    loaded = session.load(instance_id="i1", model=MODEL, settings=SETTINGS)
    assert loaded.endpoint_port == 9999 and loaded.applied == SETTINGS
    assert session.health(instance_id="i1").ready
    assert session.cancel(instance_id="i1", request_id="r1").acknowledged
    assert session.unload(instance_id="i1").released
    process_id = session.process_id
    assert process_id is not None
    session.close()
    session.close()
    assert not session.alive
    assert _gone(process_id)
    # The adapter was asked to stop before its group was terminated.
    assert stop_marker.read_text() == "stop received"


def test_a_refused_load_keeps_the_session_usable(tmp_path: Path) -> None:
    """An engine's typed refusal is an answer, not a channel failure."""
    session, _ = _session(tmp_path, "refuse_load")
    session.start()
    try:
        with pytest.raises(AdapterRefusedError) as refused:
            session.load(instance_id="i1", model=MODEL, settings=SETTINGS)
        assert refused.value.code == "load_refused"
        assert session.alive
        assert session.health(instance_id="i1").ready
    finally:
        session.close()


def test_the_engines_applied_settings_are_reported_not_hidden(tmp_path: Path) -> None:
    """A load that took other settings is returned as is; the caller must compare."""
    session, _ = _session(tmp_path, "shrink")
    session.start()
    try:
        loaded = session.load(instance_id="i1", model=MODEL, settings=SETTINGS)
        assert loaded.applied.context_tokens == SETTINGS.context_tokens // 2
    finally:
        session.close()


def test_a_timed_out_call_kills_the_whole_process_group(tmp_path: Path) -> None:
    """A deadline ends the session and takes engine children down with the adapter."""
    session, pid_file = _session(tmp_path, "hang")
    session.start()
    with pytest.raises(AdapterFailedError) as failed:
        session.describe(deadline_seconds=0.5)
    assert failed.value.reason == "timeout"
    assert not session.alive
    grandchild = int(pid_file.read_text())
    assert _gone(grandchild)
    session.close()


def test_an_adapter_that_exits_is_reported_as_exited(tmp_path: Path) -> None:
    """Early exit surfaces as ``exited`` and the session refuses further calls."""
    session, _ = _session(tmp_path, "exit")
    session.start()
    with pytest.raises(AdapterFailedError) as failed:
        session.describe()
    assert failed.value.reason == "exited"
    with pytest.raises(AdapterFailedError):
        session.probe()
    session.close()


def test_a_malformed_frame_is_a_protocol_failure(tmp_path: Path) -> None:
    """Garbage on the channel is fatal: the session cannot be trusted to resynchronize."""
    session, _ = _session(tmp_path, "junk")
    session.start()
    with pytest.raises(AdapterFailedError) as failed:
        session.describe()
    assert failed.value.reason == "protocol"
    session.close()


def test_a_mismatched_sequence_is_fatal(tmp_path: Path) -> None:
    """A response answering a different request means the channel is out of step."""
    session, _ = _session(tmp_path, "wrong_sequence")
    session.start()
    with pytest.raises(AdapterFailedError) as failed:
        session.describe()
    assert failed.value.reason == "sequence"
    session.close()


def test_a_different_build_digest_is_refused_at_start(tmp_path: Path) -> None:
    """An adapter answering for another package build never becomes usable."""
    session, _ = _session(tmp_path, "wrong_digest")
    with pytest.raises(AdapterFailedError) as failed:
        session.start()
    assert failed.value.reason == "identity"
    assert not session.alive
    session.close()


def test_v1_adapter_coexistence_receives_strict_v1_frames(tmp_path: Path) -> None:
    """AC11: A v1-only adapter negotiates protocol 1 and receives zero v2 fields."""
    session, _ = _session(tmp_path, "strict_v1")
    try:
        assert session.start() == 1 and session.version == 1
        assert (
            session.estimate(
                instance_id="i1", model=MODEL, settings=SETTINGS
            ).steady_bytes
            == 512
        )
        loaded = session.load(instance_id="i1", model=MODEL, settings=SETTINGS)
        assert loaded.endpoint_port == 9999 and loaded.applied == SETTINGS
    finally:
        session.close()


def test_inspect_verdicts_and_timeout_degrades_to_unknown(tmp_path: Path) -> None:
    """CM3: inspect returns verdicts, and a timeout returns 'unknown' rather than 'incompatible'."""
    (tmp_path / "ok").mkdir()
    ok_session, _ = _session(tmp_path / "ok", "normal")
    ok_session.start()
    try:
        verdict = ok_session.inspect(model=MODEL)
        assert verdict.result == "compatible"
    finally:
        ok_session.close()

    (tmp_path / "incompat").mkdir()
    inc_session, _ = _session(tmp_path / "incompat", "inspect_incompatible")
    inc_session.start()
    try:
        verdict = inc_session.inspect(model=MODEL)
        assert verdict.result == "incompatible"
        assert verdict.reason_code == "encoding_excluded"
    finally:
        inc_session.close()

    (tmp_path / "hang").mkdir()
    hang_session, pid_file = _session(tmp_path / "hang", "inspect_hang")
    hang_session.start()
    timed_out = hang_session.inspect(model=MODEL, deadline_seconds=0.3)
    assert timed_out.result == "unknown"
    assert timed_out.reason_code == "inspect_timeout"
    assert not hang_session.alive
    assert _gone(int(pid_file.read_text()))
    hang_session.close()


def _real_model(root: Path) -> ModelIdentity:
    model_dir = root / "immutable-model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text('{"model_type": "qwen2"}')
    return ModelIdentity(
        model_id="Qwen/Example",
        source_revision="d" * 40,
        directory=str(model_dir),
    )


def test_prepare_creates_and_reuses_bounded_cache_outside_model_dir(
    tmp_path: Path,
) -> None:
    """OP3: prepare writes only inside cache_directory and reports reuse."""
    model = _real_model(tmp_path)
    cache_dir = tmp_path / "prep-cache"
    session, _ = _session(tmp_path, "normal")
    session.start()
    try:
        first = session.prepare(
            model=model,
            prepare_key="k1",
            cache_directory=cache_dir,
            max_bytes=4096,
            options={"kv_cache_dtype": "fp8"},
            options_digest="e" * 64,
        )
        assert not first.reused
        assert first.bytes_used == len(b"compiled-graph")
        assert Path(first.prepared_directory) == (cache_dir / "k1").resolve()

        second = session.prepare(
            model=model,
            prepare_key="k1",
            cache_directory=cache_dir,
            max_bytes=4096,
        )
        assert second.reused
        assert sorted(p.name for p in Path(model.directory).iterdir()) == [
            "config.json"
        ]

        # Overlapping cache_directory with model.directory is refused immediately.
        with pytest.raises(ValueError, match="overlap"):
            session.prepare(
                model=model,
                prepare_key="k2",
                cache_directory=Path(model.directory) / "sub",
                max_bytes=4096,
            )
    finally:
        session.close()


def test_prepare_protects_immutable_model_dir_budget_escape_and_cancellation(
    tmp_path: Path,
) -> None:
    """OP3: model directory mutation, workspace overrun, path escape, and cancel are enforced."""
    for sub_mode, expected_text in (
        ("prepare_mutate_model", "immutable model directory"),
        ("prepare_over_budget", "exceed max_bytes"),
        ("prepare_escape", "escaped cache_directory"),
    ):
        work = tmp_path / sub_mode
        work.mkdir()
        model = _real_model(work)
        session, _ = _session(work, sub_mode)
        session.start()
        try:
            with pytest.raises(AdapterRefusedError) as refused:
                session.prepare(
                    model=model,
                    prepare_key="k1",
                    cache_directory=work / "cache",
                    max_bytes=64,
                )
            assert refused.value.code == "prepare_failed"
            assert expected_text in refused.value.reason
        finally:
            session.close()

    # Cancellation stops a running prepare and kills child processes.
    cancel_work = tmp_path / "cancel"
    cancel_work.mkdir()
    model = _real_model(cancel_work)
    session, pid_file = _session(cancel_work, "prepare_hang")
    session.start()
    stop = threading.Event()
    timer = threading.Timer(0.25, stop.set)
    timer.start()
    try:
        with pytest.raises(AdapterFailedError) as cancelled:
            session.prepare(
                model=model,
                prepare_key="k1",
                cache_directory=cancel_work / "cache",
                max_bytes=4096,
                stop=stop,
                deadline_seconds=30.0,
            )
        assert cancelled.value.reason == "cancelled"
        assert not session.alive
        if pid_file.exists():
            assert _gone(int(pid_file.read_text()))
    finally:
        timer.cancel()
        session.close()
    _ = os.getpid()
