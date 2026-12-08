"""Private native CLI; upstream output is isolated from bounded control frames."""

from __future__ import annotations

import argparse
import contextlib
import os
import select
import stat
import sys
import threading
import time
import traceback
from pathlib import Path

from .contracts import (
    MAX_NATIVE_MUSIC_RECORD_BYTES,
    NativeMusicDevice,
    NativeMusicFailed,
    NativeMusicFrame,
    NativeMusicServeConfig,
)
from .custody import open_regular_unfollowed
from .lifetime import start_parent_guardian, terminate_owned_group


class Arguments(argparse.Namespace):
    """One explicit probe or private model intent and its actual supervisor."""

    serve: Path | None = None
    probe: NativeMusicDevice | None = None
    parent_pid: int
    drain_fd: int | None = None
    drain_handle: int | None = None


def main() -> None:
    """Probe libraries or serve one model; retire the group after any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--serve", type=Path)
    modes.add_argument("--probe", choices=("cpu", "mps", "cuda", "rocm"))
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--drain-fd", type=int)
    parser.add_argument("--drain-handle", type=int)
    arguments = Arguments()
    parser.parse_args(namespace=arguments)
    start_parent_guardian(
        arguments.parent_pid,
        arguments.drain_fd,
        drain_handle=arguments.drain_handle,
    )
    if sys.platform != "win32":
        os.umask(0o077)
    # Set before the first torch/ACE import. The native environment has no Core
    # imports, ambient user site, planner or server-managed model downloads.
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "PYTORCH_ENABLE_MPS_FALLBACK": "0",
        }
    )
    protocol = sys.stdout
    failed = False
    protocol_lock = threading.Lock()

    def emit(frame: NativeMusicFrame) -> None:
        nonlocal failed
        encoded = frame.model_dump_json()
        if len(encoded.encode("utf-8")) + 1 > MAX_NATIVE_MUSIC_RECORD_BYTES:
            raise ValueError("native music response exceeds its control bound")
        with protocol_lock:
            if isinstance(frame, NativeMusicFailed):
                failed = True
            # A stopped Core reader must retire the native group, not block the
            # live resource observer forever behind a full control pipe.
            descriptor = protocol.fileno()
            payload = (encoded + "\n").encode("utf-8")
            if sys.platform == "win32":
                write_error: list[BaseException] = []

                def write_frame() -> None:
                    try:
                        view = memoryview(payload)
                        while view:
                            count = os.write(descriptor, view)
                            if count <= 0:
                                raise BrokenPipeError(
                                    "native music control egress closed"
                                )
                            view = view[count:]
                    except OSError as error:
                        # Closed Windows pipes surface EINVAL or BrokenPipeError.
                        if not isinstance(error, BrokenPipeError):
                            write_error.append(
                                BrokenPipeError("native music control egress closed")
                            )
                        else:
                            write_error.append(error)
                    except BaseException as error:
                        write_error.append(error)

                writer = threading.Thread(target=write_frame, daemon=True)
                writer.start()
                writer.join(timeout=2.0)
                if writer.is_alive():
                    raise TimeoutError("native music control egress stopped draining")
                if write_error:
                    raise write_error[0]
            else:
                os.set_blocking(descriptor, False)
                data = memoryview(payload)
                deadline = time.monotonic() + 2
                while data:
                    remaining = deadline - time.monotonic()
                    if (
                        remaining <= 0
                        or not select.select([], [descriptor], [], remaining)[1]
                    ):
                        raise TimeoutError(
                            "native music control egress stopped draining"
                        )
                    try:
                        count = os.write(descriptor, data)
                    except BlockingIOError:
                        continue
                    if count <= 0:
                        raise BrokenPipeError("native music control egress closed")
                    data = data[count:]

    try:
        if arguments.probe is not None:
            with contextlib.redirect_stdout(sys.stderr):
                from .policy import probe_libraries
                from .server import installed_payload_identity

                receipt = probe_libraries(arguments.probe, installed_payload_identity())
            encoded = receipt.model_dump_json()
            if len(encoded.encode("utf-8")) + 1 > MAX_NATIVE_MUSIC_RECORD_BYTES:
                raise ValueError("native library probe exceeds its control bound")
            print(encoded, file=protocol, flush=True)
            return
        assert arguments.serve is not None
        descriptor = open_regular_unfollowed(arguments.serve)
        with os.fdopen(descriptor, "rb") as stream:
            facts = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(facts.st_mode)
                or facts.st_size > MAX_NATIVE_MUSIC_RECORD_BYTES
            ):
                raise ValueError(
                    "native music configuration is not a bounded regular file"
                )
            data = stream.read(MAX_NATIVE_MUSIC_RECORD_BYTES + 1)
        if len(data) > MAX_NATIVE_MUSIC_RECORD_BYTES:
            raise ValueError("native music configuration exceeds its bound")
        with contextlib.redirect_stdout(sys.stderr):
            from .server import installed_payload_identity, serve

            serve(
                NativeMusicServeConfig.model_validate_json(data),
                sys.stdin.buffer,
                emit,
                payload_sha256=installed_payload_identity(),
            )
    except BaseException:
        try:
            try:
                if not failed:
                    emit(NativeMusicFailed())
            finally:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
        finally:
            # Even a closed control pipe must reach this termination. Native's
            # timeout leaves a daemon inference thread alive; Python/torch
            # atexit could hang or free its active model state.
            terminate_owned_group()


if __name__ == "__main__":
    main()
