import contextlib
import multiprocessing as mp
import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from math import inf
from queue import Empty, Full
from types import TracebackType
from typing import Any, Final, Protocol, Self, cast

from anyio import (
    CapacityLimiter,
    ClosedResourceError,
    EndOfStream,
    WouldBlock,
    create_memory_object_stream,
    to_thread,
)
from anyio.streams.memory import (
    MemoryObjectReceiveStream as AnyioReceiver,
)
from anyio.streams.memory import (
    MemoryObjectSendStream as AnyioSender,
)


class Sender[T](AnyioSender[T]):
    @classmethod
    def adopt(cls, stream: AnyioSender[T]) -> "Sender[T]":
        """Take over a public anyio send stream's shared buffer.

        Builds on ``create_memory_object_stream`` rather than anyio's stream
        state class, which anyio made private in 4.12. The new sender counts
        itself open before the original handle closes, so the receivers never
        see the stream end.
        """
        adopted = cls(_state=stream._state)
        stream.close()
        return adopted

    def clone(self) -> "Sender[T]":
        if self._closed:
            raise ClosedResourceError
        return Sender(_state=self._state)

    def clone_receiver(self) -> "Receiver[T]":
        """Constructs a Receiver using a Senders shared state - similar to calling Receiver.clone() without needing the receiver"""
        if self._closed:
            raise ClosedResourceError
        return Receiver(_state=self._state)


class Receiver[T](AnyioReceiver[T]):
    @classmethod
    def adopt(cls, stream: AnyioReceiver[T]) -> "Receiver[T]":
        """Take over a public anyio receive stream's shared buffer.

        The counterpart of :meth:`Sender.adopt`: the new receiver counts itself
        open before the original handle closes, so senders never see the
        stream closed.
        """
        adopted = cls(_state=stream._state)
        stream.close()
        return adopted

    def clone(self) -> "Receiver[T]":
        if self._closed:
            raise ClosedResourceError
        return Receiver(_state=self._state)

    def clone_sender(self) -> Sender[T]:
        """Constructs a Sender using a Receivers shared state - similar to calling Sender.clone() without needing the sender"""
        if self._closed:
            raise ClosedResourceError
        return Sender(_state=self._state)

    def collect(self) -> list[T]:
        """Collect all currently available items from this receiver"""
        out: list[T] = []
        while True:
            try:
                item = self.receive_nowait()
                out.append(item)
            except WouldBlock:
                break
        return out

    async def receive_at_least(self, n: int) -> list[T]:
        out: list[T] = []
        out.append(await self.receive())
        out.extend(self.collect())
        while len(out) < n:
            out.append(await self.receive())
            out.extend(self.collect())
        return out

    def __enter__(self) -> Self:
        return self


class _MpEndOfStream:
    pass


class _QueueLike[T](Protocol):
    def put(self, obj: T, block: bool = True, timeout: float | None = None) -> None: ...
    def put_nowait(self, obj: T) -> None: ...
    def get(self, block: bool = True, timeout: float | None = None) -> T: ...
    def empty(self) -> bool: ...
    def close(self) -> None: ...
    def join_thread(self) -> None: ...


class _EventLike(Protocol):
    def is_set(self) -> bool: ...
    def set(self) -> None: ...


class _LocalQueue[T]:
    """Thread-safe in-process queue matching the ``mp.Queue`` surface without pickling."""

    def __init__(self, maxsize: int = 0) -> None:
        self._q: queue.Queue[T] = queue.Queue(maxsize=maxsize)

    def put(self, obj: T, block: bool = True, timeout: float | None = None) -> None:
        self._q.put(obj, block=block, timeout=timeout)

    def put_nowait(self, obj: T) -> None:
        self._q.put_nowait(obj)

    def get(self, block: bool = True, timeout: float | None = None) -> T:
        return self._q.get(block=block, timeout=timeout)

    def empty(self) -> bool:
        return self._q.empty()

    def close(self) -> None:
        return None

    def join_thread(self) -> None:
        return None


class MpState[T]:
    def __init__(self, max_buffer_size: float, *, in_process: bool = False):
        if max_buffer_size == inf:
            max_buffer_size = 0
        assert isinstance(max_buffer_size, int), (
            "State should only ever be constructed with an integer or math.inf size."
        )

        self.max_buffer_size: float = max_buffer_size
        if in_process:
            self.buffer: _QueueLike[T | _MpEndOfStream] = _LocalQueue(max_buffer_size)
            self.closed: _EventLike = threading.Event()
        else:
            self.buffer = cast(
                _QueueLike[T | _MpEndOfStream], mp.Queue(max_buffer_size)
            )
            self.closed = cast(_EventLike, mp.Event())

    def __getstate__(self) -> dict[str, object]:
        d = cast(dict[str, object], self.__dict__.copy())
        d.pop("__orig_class__", None)
        d.pop("_pending", None)
        d.pop("_receive_limiter", None)
        return d


@dataclass(eq=False)
class MpSender[T]:
    """
    An interprocess channel, mimicing the Anyio structure.
    It should be noted that none of the clone methods are implemented for simplicity, for now.
    """

    _state: MpState[T] = field()
    _send_limiter: CapacityLimiter | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def send_nowait(self, item: T) -> None:
        if self._state.closed.is_set():
            raise ClosedResourceError
        try:
            self._state.buffer.put(item, block=False)
        except Full:
            raise WouldBlock from None
        except ValueError as e:
            print("Unreachable code path - let me know!")
            raise ClosedResourceError from e

    def send(self, item: T) -> None:
        if self._state.closed.is_set():
            raise ClosedResourceError
        try:
            self.send_nowait(item)
        except WouldBlock:
            # put anyway, blocking
            self._state.buffer.put(item, block=True)

    async def send_async(self, item: T) -> None:
        limiter = getattr(self, "_send_limiter", None)
        if limiter is None:
            limiter = CapacityLimiter(1)
            self._send_limiter = limiter
        await to_thread.run_sync(
            self.send, item, limiter=limiter, abandon_on_cancel=True
        )

    def close(self) -> None:
        if not self._state.closed.is_set():
            self._state.closed.set()
        with contextlib.suppress(Exception):
            self._state.buffer.put_nowait(_MpEndOfStream())
        self._state.buffer.close()

    # == unique to Mp channels ==
    def join(self) -> None:
        """Ensure any queued messages are resolved before continuing"""
        assert self._state.closed.is_set(), (
            "Mp channels must be closed before being joined"
        )
        self._state.buffer.join_thread()

    # == context manager support ==
    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d.pop("__orig_class__", None)
        d.pop("_send_limiter", None)
        return d


_CLOSED_DRAIN_SECONDS: Final = 1.0
"""How long a blocking receive on a closed channel waits for the sender's
end-of-stream marker. The sender sets the shared closed flag before its feeder
thread writes the marker, so the marker, and anything queued just before it,
can still be in flight when the flag becomes visible."""

_MP_ASYNC_BATCH_LIMIT: Final = 32
"""Maximum queued items drained per ``to_thread`` wakeup in ``MpReceiver``."""


@dataclass(eq=False)
class MpReceiver[T]:
    """
    An interprocess channel, mimicing the Anyio structure.
    It should be noted that none of the clone methods are implemented for simplicity, for now.

    Every item sent before the sender closes is delivered, then ``EndOfStream``.
    ``ClosedResourceError`` means this end is closed, or the sender closed and
    its end-of-stream marker never arrived.
    """

    _state: MpState[T] = field()
    _send_limiter: CapacityLimiter | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # Local-only async receive cache (never pickled across spawn boundaries).
    _pending: deque[T | _MpEndOfStream] = field(
        default_factory=deque, init=False, repr=False
    )
    _receive_limiter: CapacityLimiter | None = field(
        default=None, init=False, repr=False
    )

    def _ensure_local_state(self) -> None:
        if not hasattr(self, "_pending"):
            self._pending = deque()
        if not hasattr(self, "_receive_limiter"):
            self._receive_limiter = None

    def _unwrap(self, item: T | _MpEndOfStream) -> T:
        if isinstance(item, _MpEndOfStream):
            self.close()
            raise EndOfStream
        return item

    def _drain_closed(self, timeout: float) -> T:
        """Deliver what a closed sender still has in flight, then end the stream."""
        try:
            item = self._state.buffer.get(block=True, timeout=timeout)
        except (Empty, TypeError, OSError, ValueError):
            raise ClosedResourceError from None
        return self._unwrap(item)

    def has_pending(self) -> bool:
        """Fast check whether any item is queued locally or in the backing queue."""
        self._ensure_local_state()
        if self._pending:
            return True
        try:
            return not self._state.buffer.empty()
        except Exception:  # noqa: BLE001 - mp.Queue.empty() may raise NotImplementedError on some platforms
            return True

    def receive_nowait(self) -> T:
        self._ensure_local_state()
        if self._pending:
            return self._unwrap(self._pending.popleft())
        # The shared closed flag ends the stream only once delivered items are
        # drained. A sender closes right after its last sends, and checking the
        # flag first dropped items it had already delivered: a runner's final
        # task status, sent just before it exits, was lost that way.
        try:
            item = self._state.buffer.get(block=False)
        except Empty:
            if self._state.closed.is_set():
                raise ClosedResourceError from None
            raise WouldBlock from None
        except ValueError as e:
            # This end's queue is closed.
            raise ClosedResourceError from e
        return self._unwrap(item)

    def receive(self) -> T:
        self._ensure_local_state()
        if self._pending:
            return self._unwrap(self._pending.popleft())
        try:
            item = self._state.buffer.get(block=False)
        except Empty:
            if self._state.closed.is_set():
                return self._drain_closed(_CLOSED_DRAIN_SECONDS)
            try:
                item = self._state.buffer.get()
            except (TypeError, OSError, ValueError):
                # Queue pipe can get closed while we are blocked on get().
                # The underlying connection._handle becomes None, causing
                # TypeError in read(handle, remaining).
                raise ClosedResourceError from None
        except ValueError:
            raise ClosedResourceError from None
        return self._unwrap(item)

    def _receive_batch_blocking(self) -> list[T | _MpEndOfStream]:
        """Block for one item, then non-blockingly drain up to ``_MP_ASYNC_BATCH_LIMIT``."""
        try:
            first: T | _MpEndOfStream = self._state.buffer.get(block=False)
        except Empty:
            if self._state.closed.is_set():
                try:
                    first = self._state.buffer.get(
                        block=True, timeout=_CLOSED_DRAIN_SECONDS
                    )
                except (Empty, TypeError, OSError, ValueError):
                    raise ClosedResourceError from None
            else:
                try:
                    first = self._state.buffer.get()
                except (TypeError, OSError, ValueError):
                    raise ClosedResourceError from None
        except ValueError:
            raise ClosedResourceError from None

        batch: list[T | _MpEndOfStream] = [first]
        if isinstance(first, _MpEndOfStream):
            return batch
        for _ in range(_MP_ASYNC_BATCH_LIMIT - 1):
            try:
                nxt: T | _MpEndOfStream = self._state.buffer.get(block=False)
            except (Empty, TypeError, OSError, ValueError):
                break
            batch.append(nxt)
            if isinstance(nxt, _MpEndOfStream):
                break
        return batch

    def receive_timeout(self, timeout: float) -> T:
        """Blocking receive that gives up after ``timeout`` seconds.

        Raises ``WouldBlock`` on timeout, mirroring ``receive_nowait``. Lets a
        receiver loop interleave a blocking wait with periodic side-work (e.g.
        a runner health-checking its subprocess between tasks) without busy
        polling. A closed channel still delivers what its sender sent first.
        """
        self._ensure_local_state()
        if self._pending:
            return self._unwrap(self._pending.popleft())
        try:
            item = self._state.buffer.get(block=False)
        except Empty:
            if self._state.closed.is_set():
                return self._drain_closed(min(timeout, _CLOSED_DRAIN_SECONDS))
            try:
                item = self._state.buffer.get(block=True, timeout=timeout)
            except Empty:
                raise WouldBlock from None
            except (TypeError, OSError, ValueError):
                # Same closed-pipe race as receive() above.
                raise ClosedResourceError from None
        except ValueError:
            raise ClosedResourceError from None
        return self._unwrap(item)

    async def receive_async(self) -> T:
        self._ensure_local_state()
        # Fast path: deliver buffered or already-queued items without a worker-thread hop.
        if self._pending:
            return self._unwrap(self._pending.popleft())
        if not self._state.closed.is_set():
            try:
                return self.receive_nowait()
            except WouldBlock:
                pass
        if self._receive_limiter is None:
            self._receive_limiter = CapacityLimiter(1)
        batch = await to_thread.run_sync(
            self._receive_batch_blocking,
            limiter=self._receive_limiter,
            abandon_on_cancel=True,
        )
        if len(batch) > 1:
            self._pending.extend(batch[1:])
        return self._unwrap(batch[0])

    def close(self) -> None:
        if not self._state.closed.is_set():
            self._state.closed.set()
        with contextlib.suppress(Exception):
            self._state.buffer.put_nowait(_MpEndOfStream())
        self._state.buffer.close()

    # == unique to Mp channels ==
    def join(self) -> None:
        """Block until all enqueued messages are drained off our side of the buffer"""
        assert self._state.closed.is_set(), (
            "Mp channels must be closed before being joined"
        )
        self._state.buffer.join_thread()

    # == iterator support ==
    def __iter__(self) -> Self:
        return self

    def __next__(self) -> T:
        try:
            return self.receive()
        except EndOfStream:
            raise StopIteration from None

    # == async iterator support ==
    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> T:
        try:
            return await self.receive_async()
        except EndOfStream:
            raise StopAsyncIteration from None

    # == context manager support ==
    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def collect(self) -> list[T]:
        """Collect all currently available items from this receiver"""
        out: list[T] = []
        while True:
            try:
                item = self.receive_nowait()
                out.append(item)
            except WouldBlock:
                break
        return out

    def receive_at_least(self, n: int) -> list[T]:
        out: list[T] = []
        out.append(self.receive())
        out.extend(self.collect())
        while len(out) < n:
            out.append(self.receive())
            out.extend(self.collect())
        return out

    def __getstate__(self) -> dict[str, object]:
        d = cast(dict[str, object], self.__dict__.copy())
        d.pop("__orig_class__", None)
        d.pop("_pending", None)
        d.pop("_receive_limiter", None)
        return d


class channel[T]:  # noqa: N801
    """Create a pair of asynchronous channels for communicating within the same process"""

    def __new__(cls, max_buffer_size: float = inf) -> tuple[Sender[T], Receiver[T]]:
        if max_buffer_size != inf and not isinstance(max_buffer_size, int):
            raise ValueError("max_buffer_size must be either an integer or math.inf")
        send, receive = create_memory_object_stream[T](max_buffer_size)
        return Sender[T].adopt(send), Receiver[T].adopt(receive)


class mp_channel[T]:  # noqa: N801
    """Create a pair of synchronous channels for interprocess communication"""

    # max buffer size uses math.inf to represent an unbounded queue, and 0 to represent a yet unimplemented "unbuffered" queue.
    def __new__(cls, max_buffer_size: float = inf) -> tuple[MpSender[T], MpReceiver[T]]:
        if (
            max_buffer_size == 0
            or max_buffer_size != inf
            and not isinstance(max_buffer_size, int)
        ):
            raise ValueError(
                "max_buffer_size must be either an integer or math.inf. 0-sized buffers are not supported by multiprocessing"
            )
        state = MpState[T](max_buffer_size)
        return MpSender(_state=state), MpReceiver(_state=state)


class local_mp_channel[T]:  # noqa: N801
    """Create a zero-pickle in-process channel pair matching ``mp_channel``."""

    def __new__(cls, max_buffer_size: float = inf) -> tuple[MpSender[T], MpReceiver[T]]:
        if (
            max_buffer_size == 0
            or max_buffer_size != inf
            and not isinstance(max_buffer_size, int)
        ):
            raise ValueError(
                "max_buffer_size must be either an integer or math.inf. 0-sized buffers are not supported"
            )
        state = MpState[T](max_buffer_size, in_process=True)
        return MpSender(_state=state), MpReceiver(_state=state)
