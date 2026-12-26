"""Tests for unicast Zenoh ``PROVIDER_RPC``, ``ScopedCallerContext``, and capability nodes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace

import anyio
import pytest
from pydantic import ValidationError

from skulk.api.main import API
from skulk.doctor.checks import (
    _declared_participation,  # pyright: ignore[reportPrivateUsage]
)
from skulk.extensions import (
    CapabilityCall,
    CapabilityDescriptor,
    CapabilityStreamFrame,
    CapabilityStreamInput,
    ExtensionContext,
    LoadedExtensions,
    descriptor_revision,
)
from skulk.extensions.calls import MAX_CALL_PAYLOAD_BYTES, ScopedCallerContext
from skulk.main import (
    is_election_eligible,
    is_master_candidate,
    syncs_cluster_config,
)
from skulk.routing.provider_rpc import (
    MAX_PROVIDER_RPC_BYTES,
    ProviderRpcPacket,
    decode_provider_rpc_packet,
    descriptors_bundle_revision,
    encode_provider_rpc_packet,
)
from skulk.routing.provider_streams import ProviderStreamPacket
from skulk.routing.topics import PROVIDER_RPC
from skulk.shared.election import ElectionMessage
from skulk.shared.types.capability_nodes import (
    CapabilityNodeSurface,
    build_app_surface_url,
)
from skulk.shared.types.commands import ForwarderCommand, ForwarderDownloadCommand
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import IndexedEvent
from skulk.shared.types.profiling import (
    PROVIDER_RPC_ZENOH,
    NodeParticipation,
    NodeResources,
    provider_rpc_classes,
)
from skulk.shared.types.telemetry import TelemetryView
from skulk.utils.channels import Receiver, Sender, channel

_ECHO = CapabilityDescriptor(
    id="echo",
    version="1.0.0",
    title="Echo",
    description="Echoes input text.",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
    output_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)

_ECHO_V2 = CapabilityDescriptor(
    id="echo",
    version="1.0.0",
    title="Echo v2",
    description="Echoes input text with updated metadata.",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
    output_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)

_STREAM = CapabilityDescriptor(
    id="stream_demo",
    version="1.0.0",
    title="Stream Demo",
    description="Emits one chunk and waits for cancellation.",
    io_mode="server_streaming",
    input_schema={
        "type": "object",
        "properties": {"prompt": {"type": "string"}},
        "required": ["prompt"],
        "additionalProperties": False,
    },
    output_chunk_schema={"type": "object"},
)


class _MutableProvider:
    """Test provider supporting unary calls, streaming, and descriptor updates."""

    name = "rpc-test-provider"
    skulk_requires = ">=0"

    def __init__(self) -> None:
        self.descriptors: list[CapabilityDescriptor] = [_ECHO, _STREAM]
        self.calls: list[CapabilityCall] = []
        self.stream_cancelled = anyio.Event()

    def chat_middleware(self) -> None:
        return None

    def capabilities(self) -> list[CapabilityDescriptor]:
        return list(self.descriptors)

    async def handle_call(
        self, context: ExtensionContext, call: CapabilityCall
    ) -> dict[str, object]:
        _ = context
        self.calls.append(call)
        return {"text": call.payload["text"]}

    async def handle_stream(
        self,
        context: ExtensionContext,
        call: CapabilityCall,
        input_stream: CapabilityStreamInput | None = None,
    ) -> AsyncIterator[CapabilityStreamFrame]:
        _ = (context, input_stream)
        yield CapabilityStreamFrame(
            call_id=call.call_id,
            direction="provider_to_caller",
            sequence=1,
            kind="chunk",
            payload={"echo": call.payload["prompt"]},
        )
        try:
            await anyio.sleep(30)
        finally:
            self.stream_cancelled.set()


def _zenoh_resources(
    *,
    with_provider_rpc: bool = True,
    participation: NodeParticipation = "capability",
    api_available: bool = False,
) -> NodeResources:
    return NodeResources(
        backends=frozenset(),
        data_transport="zenoh",
        participation=participation,
        api_available=api_available,
        hardware_classes=(
            frozenset({PROVIDER_RPC_ZENOH}) if with_provider_rpc else frozenset()
        ),
    )


def _build_api(
    node_id: NodeId,
    *,
    provider: object | None = None,
    telemetry_view: TelemetryView | None = None,
    provider_rpc_sender: Sender[ProviderRpcPacket] | None = None,
    provider_rpc_receiver: Receiver[ProviderRpcPacket] | None = None,
    provider_stream_sender: Sender[ProviderStreamPacket] | None = None,
    provider_stream_receiver: Receiver[ProviderStreamPacket] | None = None,
    data_plane_zenoh: bool = True,
) -> API:
    command_sender, _ = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    _, event_receiver = channel[IndexedEvent]()
    _, election_receiver = channel[ElectionMessage]()
    return API(
        node_id,
        port=52415,
        event_receiver=event_receiver,
        command_sender=command_sender,
        download_command_sender=download_sender,
        election_receiver=election_receiver,
        enable_event_log=False,
        mount_dashboard=False,
        telemetry_view=telemetry_view or TelemetryView(),
        provider_stream_sender=provider_stream_sender,
        provider_stream_receiver=provider_stream_receiver,
        provider_rpc_sender=provider_rpc_sender,
        provider_rpc_receiver=provider_rpc_receiver,
        data_plane_zenoh=data_plane_zenoh,
        extensions=LoadedExtensions([provider]) if provider is not None else None,  # pyright: ignore[reportArgumentType]
    )


def test_provider_rpc_wire_roundtrip_and_topic_keys() -> None:
    """``PROVIDER_RPC`` serializes, validates, and routes by ``target_node``."""
    packet = ProviderRpcPacket(
        target_node=NodeId("provider-a"),
        source_node=NodeId("caller-a"),
        rpc_id="rpc-123",
        kind="request",
        verb="describe",
        payload={"if_none_match": "0123456789abcdef"},
    )
    wire = PROVIDER_RPC.serialize(packet)
    restored = PROVIDER_RPC.deserialize(wire)
    assert restored == packet
    assert PROVIDER_RPC.routing_key is not None
    assert PROVIDER_RPC.routing_key(restored) == "provider-a"
    assert PROVIDER_RPC.stream_key is not None
    assert PROVIDER_RPC.stream_key(restored) == "rpc-123"
    assert PROVIDER_RPC.is_terminal is not None
    assert PROVIDER_RPC.is_terminal(restored) is True


def test_provider_rpc_wire_rejects_malformed_and_oversized_packets() -> None:
    """Decoder rejects truncated, trailing, non-object, and oversized frames."""
    packet = ProviderRpcPacket(
        target_node=NodeId("n1"),
        source_node=NodeId("n2"),
        rpc_id="rpc-1",
        kind="response",
        verb="call",
        payload={"ok": True},
    )
    wire = encode_provider_rpc_packet(packet)
    assert decode_provider_rpc_packet(wire) == packet

    with pytest.raises(ValueError, match="header length"):
        decode_provider_rpc_packet(b"\x00\x01")
    with pytest.raises(ValueError, match="length mismatch"):
        decode_provider_rpc_packet(wire[:-1])
    with pytest.raises(ValueError, match="length mismatch"):
        decode_provider_rpc_packet(wire + b"extra")
    with pytest.raises(ValueError, match="exceeds"):
        decode_provider_rpc_packet(
            (MAX_PROVIDER_RPC_BYTES + 1).to_bytes(4, "big") + b"{}"
        )
    with pytest.raises(ValueError, match="JSON object"):
        decode_provider_rpc_packet(len(b"[]").to_bytes(4, "big") + b"[]")

    oversized = ProviderRpcPacket(
        target_node=NodeId("n1"),
        source_node=NodeId("n2"),
        rpc_id="rpc-big",
        kind="request",
        verb="call",
        payload={"blob": "x" * (MAX_CALL_PAYLOAD_BYTES + 70_000)},
    )
    with pytest.raises(ValueError, match="exceeds"):
        encode_provider_rpc_packet(oversized)


def test_descriptors_bundle_revision_is_order_independent_and_sensitive() -> None:
    """Bundle revision ignores ordering and changes when any descriptor changes."""
    rev_ab = descriptors_bundle_revision([_ECHO, _STREAM])
    rev_ba = descriptors_bundle_revision([_STREAM, _ECHO])
    rev_changed = descriptors_bundle_revision([_ECHO_V2, _STREAM])
    rev_empty = descriptors_bundle_revision([])

    assert rev_ab == rev_ba
    assert len(rev_ab) == 16
    assert rev_ab != rev_changed
    assert rev_empty != rev_ab


def test_scoped_caller_context_validation_and_wire_omission() -> None:
    """``ScopedCallerContext`` requires >=1 field and is omitted on wire when None."""
    with pytest.raises(ValidationError):
        ScopedCallerContext()
    with pytest.raises(ValidationError):
        ScopedCallerContext(app_id="app-1", extra_field="bad")  # type: ignore[call-arg]

    ctx = ScopedCallerContext(app_id="notes-app", subject_id="user-42", tenant_id="t1")
    call_without = CapabilityCall(
        call_id="c-1",
        capability_id="echo",
        version="1.0.0",
        descriptor_revision=descriptor_revision(_ECHO),
        caller_node="caller",
        target_node="provider",
        payload={"text": "hi"},
    )
    assert "caller_context" not in call_without.model_dump(mode="json")

    call_with = call_without.model_copy(update={"caller_context": ctx})
    dumped = call_with.model_dump(mode="json")
    assert dumped["caller_context"] == {
        "app_id": "notes-app",
        "subject_id": "user-42",
        "tenant_id": "t1",
        "session_id": None,
    }


def test_build_app_surface_url_and_from_endpoint() -> None:
    """App Node surface URL builder normalizes valid endpoints and rejects unsafe ones."""
    assert (
        build_app_surface_url(scheme="http", host="app.local", port=3000, path="studio")
        == "http://app.local:3000/studio"
    )
    assert (
        build_app_surface_url(scheme="https", host="::1", port=8443, path="/")
        == "https://[::1]:8443/"
    )
    surface = CapabilityNodeSurface.from_endpoint(
        surface_id="app-ui",
        title="My App",
        scheme="http",
        host="127.0.0.1",
        port=4000,
        path="/dashboard",
    )
    assert surface.url == "http://127.0.0.1:4000/dashboard"

    for kwargs in (
        {"scheme": "javascript", "host": "example.com", "port": 80},
        {"scheme": "http", "host": "0.0.0.0", "port": 3000},
        {"scheme": "http", "host": "::", "port": 3000},
        {"scheme": "http", "host": "224.0.0.1", "port": 3000},
        {"scheme": "http", "host": "user:pass@example.com", "port": 3000},
        {"scheme": "http", "host": "example.com:9090", "port": 80},
        {"scheme": "http", "host": "example.com?foo=1", "port": 3000},
        {"scheme": "http", "host": "example.com", "port": 0},
        {"scheme": "http", "host": "example.com", "port": 70000},
    ):
        with pytest.raises(ValueError):
            build_app_surface_url(**kwargs)  # type: ignore[arg-type]


def test_capability_participation_and_provider_rpc_classes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``capability`` participation is never a master candidate and advertises RPC class."""
    monkeypatch.setenv("SKULK_NODE_PARTICIPATION", "capability")
    assert _declared_participation() == "capability"

    args = SimpleNamespace(force_master=False, no_worker=False)
    assert not is_master_candidate(args, {"SKULK_NODE_PARTICIPATION": "capability"})  # type: ignore[arg-type]
    assert not is_election_eligible(args, {"SKULK_NODE_PARTICIPATION": "capability"})  # type: ignore[arg-type]
    assert is_election_eligible(args, {"SKULK_NODE_PARTICIPATION": "management"})  # type: ignore[arg-type]
    forced = SimpleNamespace(force_master=True, no_worker=False)
    assert is_election_eligible(forced, {"SKULK_NODE_PARTICIPATION": "capability"})  # type: ignore[arg-type]
    assert not syncs_cluster_config({"SKULK_NODE_PARTICIPATION": "capability"})
    assert syncs_cluster_config({"SKULK_NODE_PARTICIPATION": "management"})
    assert syncs_cluster_config({})

    assert provider_rpc_classes(
        data_transport="zenoh", api_available=True
    ) == frozenset({PROVIDER_RPC_ZENOH})
    assert (
        provider_rpc_classes(data_transport="gossipsub", api_available=True)
        == frozenset()
    )
    assert (
        provider_rpc_classes(data_transport="zenoh", api_available=False) == frozenset()
    )


async def test_provider_rpc_end_to_end_describe_cache_call_stream_and_spoof_guard() -> (
    None
):
    """Two APIs exchange describe (with cache), call, stream_open, and stream_cancel over Zenoh RPC."""
    caller_id = NodeId("caller-node")
    provider_id = NodeId("provider-node")

    caller_rpc_out, caller_rpc_out_rx = channel[ProviderRpcPacket](32)
    caller_rpc_in_tx, caller_rpc_in = channel[ProviderRpcPacket](32)
    provider_rpc_out, provider_rpc_out_rx = channel[ProviderRpcPacket](32)
    provider_rpc_in_tx, provider_rpc_in = channel[ProviderRpcPacket](32)

    provider_to_caller_tx, provider_to_caller_rx = channel[ProviderStreamPacket](32)
    caller_to_provider_tx, caller_to_provider_rx = channel[ProviderStreamPacket](32)

    observed_rpc_responses: list[ProviderRpcPacket] = []

    async def route_rpc(
        source_rx: Receiver[ProviderRpcPacket],
        target_tx: Sender[ProviderRpcPacket],
        record_responses: bool = False,
    ) -> None:
        with source_rx as packets:
            async for pkt in packets:
                wire = PROVIDER_RPC.serialize(pkt)
                restored = PROVIDER_RPC.deserialize(wire)
                if record_responses and restored.kind == "response":
                    observed_rpc_responses.append(restored)
                await target_tx.send(restored)

    caller_telemetry = TelemetryView()
    caller_telemetry.node_resources[provider_id] = _zenoh_resources(
        with_provider_rpc=True
    )
    provider_telemetry = TelemetryView()
    provider_telemetry.node_resources[caller_id] = _zenoh_resources(
        with_provider_rpc=True
    )

    provider_ext = _MutableProvider()
    caller = _build_api(
        caller_id,
        telemetry_view=caller_telemetry,
        provider_rpc_sender=caller_rpc_out,
        provider_rpc_receiver=caller_rpc_in,
        provider_stream_sender=caller_to_provider_tx,
        provider_stream_receiver=provider_to_caller_rx,
    )
    provider = _build_api(
        provider_id,
        provider=provider_ext,
        telemetry_view=provider_telemetry,
        provider_rpc_sender=provider_rpc_out,
        provider_rpc_receiver=provider_rpc_in,
        provider_stream_sender=provider_to_caller_tx,
        provider_stream_receiver=caller_to_provider_rx,
    )

    async def fail_http(_node_id: NodeId) -> str | None:
        raise AssertionError(
            "HTTP peer lookup must not be used when Zenoh RPC is advertised"
        )

    caller._peer_api_url_for = fail_http  # type: ignore[method-assign]

    async with anyio.create_task_group() as tg:
        tg.start_soon(route_rpc, caller_rpc_out_rx, provider_rpc_in_tx)
        tg.start_soon(route_rpc, provider_rpc_out_rx, caller_rpc_in_tx, True)
        tg.start_soon(caller._apply_provider_rpc)  # pyright: ignore[reportPrivateUsage]
        tg.start_soon(caller._apply_provider_data)  # pyright: ignore[reportPrivateUsage]
        tg.start_soon(provider._apply_provider_rpc)  # pyright: ignore[reportPrivateUsage]
        tg.start_soon(provider._apply_provider_data)  # pyright: ignore[reportPrivateUsage]
        # Give provider's TaskGroup a live context so spawned RPC/stream tasks run.
        async with provider._tg, caller._tg:  # pyright: ignore[reportPrivateUsage]
            # 1. First describe: full payload returned and cached.
            descs_first = await caller._describe_node_capabilities(provider_id)  # pyright: ignore[reportPrivateUsage]
            assert [d.id for d in descs_first] == ["echo", "stream_demo"]
            assert observed_rpc_responses[-1].payload["not_modified"] is False

            # 2. Second describe: if_none_match hits cache (not_modified=True, no schemas).
            descs_second = await caller._describe_node_capabilities(provider_id)  # pyright: ignore[reportPrivateUsage]
            assert descs_second == descs_first
            assert observed_rpc_responses[-1].payload["not_modified"] is True
            assert "capabilities" not in observed_rpc_responses[-1].payload

            # 3. After provider updates descriptor, describe refreshes automatically.
            provider_ext.descriptors = [_ECHO_V2, _STREAM]
            provider._extensions = LoadedExtensions([provider_ext])  # pyright: ignore[reportPrivateUsage]
            descs_third = await caller._describe_node_capabilities(provider_id)  # pyright: ignore[reportPrivateUsage]
            assert descs_third[0].title == "Echo v2"
            assert observed_rpc_responses[-1].payload["not_modified"] is False

            # 4. Unary call over Zenoh PROVIDER_RPC (no HTTP!).
            result = await caller._call_capability(  # pyright: ignore[reportPrivateUsage]
                provider_id,
                "echo",
                "1.0.0",
                descriptor_revision(_ECHO_V2),
                {"text": "hello zenoh"},
            )
            assert result.ok is True
            assert result.result == {"text": "hello zenoh"}

            # 5. Spoofed caller_node on raw RPC request is rejected before handler runs.
            calls_before = len(provider_ext.calls)
            spoofed_call = CapabilityCall(
                call_id="spoof-1",
                capability_id="echo",
                version="1.0.0",
                descriptor_revision=descriptor_revision(_ECHO_V2),
                caller_node="impersonated-node",
                target_node=str(provider_id),
                payload={"text": "nope"},
            )
            exchange = await caller._send_provider_rpc(  # pyright: ignore[reportPrivateUsage]
                provider_id,
                "call",
                spoofed_call.model_dump(mode="json"),
                timeout_seconds=5.0,
            )
            assert exchange.response is not None
            assert exchange.response.payload["ok"] is False
            assert exchange.response.payload["error"]["code"] == "invalid_payload"  # type: ignore[index]
            assert len(provider_ext.calls) == calls_before

            # 6. Stream open over PROVIDER_RPC + chunk over PROVIDER_DATA + confirmed cancel.
            session = await caller._stream_capability(  # pyright: ignore[reportPrivateUsage]
                provider_id,
                "stream_demo",
                "1.0.0",
                descriptor_revision(_STREAM),
                {"prompt": "stream-me"},
                require_cancel_confirmation=True,
            )
            assert session.open_result.ok is True
            assert session.cancel_output is not None
            received_chunks: list[dict[str, object]] = []
            async for frame in session.frames:
                if frame.kind == "chunk" and frame.payload is not None:
                    received_chunks.append(frame.payload)
                    await session.cancel_output()
                    break
            assert received_chunks == [{"echo": "stream-me"}]
            with anyio.fail_after(2.0):
                await provider_ext.stream_cancelled.wait()

            tg.cancel_scope.cancel()


def test_peer_without_provider_rpc_class_falls_back_to_http() -> None:
    """Older peers lacking ``PROVIDER_RPC_ZENOH`` keep the HTTP capability path."""
    caller_id = NodeId("caller-node")
    legacy_peer = NodeId("legacy-peer")
    rpc_tx, rpc_rx = channel[ProviderRpcPacket](4)

    telemetry = TelemetryView()
    telemetry.node_resources[legacy_peer] = _zenoh_resources(with_provider_rpc=False)
    caller = _build_api(
        caller_id,
        telemetry_view=telemetry,
        provider_rpc_sender=rpc_tx,
        provider_rpc_receiver=rpc_rx,
        data_plane_zenoh=True,
    )
    assert caller._peer_supports_provider_rpc(legacy_peer) is False  # pyright: ignore[reportPrivateUsage]

    telemetry.node_resources[legacy_peer] = _zenoh_resources(with_provider_rpc=True)
    assert caller._peer_supports_provider_rpc(legacy_peer) is True  # pyright: ignore[reportPrivateUsage]


async def test_provider_rpc_describe_not_modified_survives_in_flight_eviction() -> None:
    """An LRU eviction while ``describe`` is in flight must not raise ``KeyError``."""
    caller_id = NodeId("caller-node")
    provider_id = NodeId("provider-node")

    caller_rpc_out, caller_rpc_out_rx = channel[ProviderRpcPacket](16)
    caller_rpc_in_tx, caller_rpc_in = channel[ProviderRpcPacket](16)
    provider_rpc_out, provider_rpc_out_rx = channel[ProviderRpcPacket](16)
    provider_rpc_in_tx, provider_rpc_in = channel[ProviderRpcPacket](16)

    evict_once = True

    async def route_with_eviction(
        source_rx: Receiver[ProviderRpcPacket],
        target_tx: Sender[ProviderRpcPacket],
        caller_api: API | None = None,
    ) -> None:
        nonlocal evict_once
        with source_rx as packets:
            async for pkt in packets:
                restored = PROVIDER_RPC.deserialize(PROVIDER_RPC.serialize(pkt))
                if (
                    caller_api is not None
                    and evict_once
                    and restored.kind == "response"
                    and restored.payload.get("not_modified") is True
                ):
                    evict_once = False
                    # Simulate concurrent LRU eviction before the reply lands.
                    caller_api._remote_descriptor_cache.clear()  # pyright: ignore[reportPrivateUsage]
                await target_tx.send(restored)

    caller_telemetry = TelemetryView()
    caller_telemetry.node_resources[provider_id] = _zenoh_resources(
        with_provider_rpc=True
    )
    provider_ext = _MutableProvider()
    caller = _build_api(
        caller_id,
        telemetry_view=caller_telemetry,
        provider_rpc_sender=caller_rpc_out,
        provider_rpc_receiver=caller_rpc_in,
    )
    provider = _build_api(
        provider_id,
        provider=provider_ext,
        provider_rpc_sender=provider_rpc_out,
        provider_rpc_receiver=provider_rpc_in,
    )

    async with anyio.create_task_group() as tg:
        tg.start_soon(route_with_eviction, caller_rpc_out_rx, provider_rpc_in_tx)
        tg.start_soon(
            route_with_eviction, provider_rpc_out_rx, caller_rpc_in_tx, caller
        )
        tg.start_soon(caller._apply_provider_rpc)  # pyright: ignore[reportPrivateUsage]
        tg.start_soon(provider._apply_provider_rpc)  # pyright: ignore[reportPrivateUsage]
        async with provider._tg, caller._tg:  # pyright: ignore[reportPrivateUsage]
            first = await caller._describe_node_capabilities(provider_id)  # pyright: ignore[reportPrivateUsage]
            assert [d.id for d in first] == ["echo", "stream_demo"]
            second = await caller._describe_node_capabilities(provider_id)  # pyright: ignore[reportPrivateUsage]
            assert second == first
            assert provider_id in caller._remote_descriptor_cache  # pyright: ignore[reportPrivateUsage]
            tg.cancel_scope.cancel()


async def test_provider_rpc_describe_paginates_large_descriptor_inventory() -> None:
    """Inventories exceeding ``MAX_PROVIDER_RPC_BYTES`` paginate cleanly and cache."""
    caller_id = NodeId("caller-node")
    provider_id = NodeId("provider-node")

    caller_rpc_out, caller_rpc_out_rx = channel[ProviderRpcPacket](32)
    caller_rpc_in_tx, caller_rpc_in = channel[ProviderRpcPacket](32)
    provider_rpc_out, provider_rpc_out_rx = channel[ProviderRpcPacket](32)
    provider_rpc_in_tx, provider_rpc_in = channel[ProviderRpcPacket](32)

    responses: list[ProviderRpcPacket] = []

    async def route_rpc(
        source_rx: Receiver[ProviderRpcPacket],
        target_tx: Sender[ProviderRpcPacket],
        record: bool = False,
    ) -> None:
        with source_rx as packets:
            async for pkt in packets:
                restored = PROVIDER_RPC.deserialize(PROVIDER_RPC.serialize(pkt))
                if record and restored.kind == "response":
                    responses.append(restored)
                await target_tx.send(restored)

    # 6 descriptors of ~200 KiB each (~1.2 MiB total > MAX_PROVIDER_RPC_BYTES).
    big_descriptors = [
        CapabilityDescriptor(
            id=f"bulk_cap_{idx}",
            version="1.0.0",
            title=f"Bulk Capability {idx}",
            description="x" * 200_000,
            input_schema={"type": "object"},
            output_schema={"type": "object"},
        )
        for idx in range(6)
    ]
    provider_ext = _MutableProvider()
    provider_ext.descriptors = big_descriptors

    caller_telemetry = TelemetryView()
    caller_telemetry.node_resources[provider_id] = _zenoh_resources(
        with_provider_rpc=True
    )
    caller = _build_api(
        caller_id,
        telemetry_view=caller_telemetry,
        provider_rpc_sender=caller_rpc_out,
        provider_rpc_receiver=caller_rpc_in,
    )
    provider = _build_api(
        provider_id,
        provider=provider_ext,
        provider_rpc_sender=provider_rpc_out,
        provider_rpc_receiver=provider_rpc_in,
    )

    async with anyio.create_task_group() as tg:
        tg.start_soon(route_rpc, caller_rpc_out_rx, provider_rpc_in_tx)
        tg.start_soon(route_rpc, provider_rpc_out_rx, caller_rpc_in_tx, True)
        tg.start_soon(caller._apply_provider_rpc)  # pyright: ignore[reportPrivateUsage]
        tg.start_soon(provider._apply_provider_rpc)  # pyright: ignore[reportPrivateUsage]
        async with provider._tg, caller._tg:  # pyright: ignore[reportPrivateUsage]
            fetched = await caller._describe_node_capabilities(provider_id)  # pyright: ignore[reportPrivateUsage]
            assert [d.id for d in fetched] == [f"bulk_cap_{i}" for i in range(6)]
            # Must have spanned multiple pages (each page <= 768 KiB).
            assert len(responses) >= 2
            assert responses[0].payload["next_offset"] is not None
            assert responses[-1].payload["next_offset"] is None

            # Subsequent describe hits if_none_match cache in 1 tiny round-trip.
            before_count = len(responses)
            cached = await caller._describe_node_capabilities(provider_id)  # pyright: ignore[reportPrivateUsage]
            assert cached == fetched
            assert len(responses) == before_count + 1
            assert responses[-1].payload["not_modified"] is True
            tg.cancel_scope.cancel()
