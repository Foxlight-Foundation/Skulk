"""Node-addressed unicast Zenoh RPC packets for capability discovery and calls.

Carries the four capability control verbs (``describe``, ``call``,
``stream_open``, ``stream_cancel``) over the Zenoh mutual-TLS data plane
(``provider_rpc/<target_node>``) so slim capability/App Nodes can coexist on
the same host alongside full Skulk nodes without binding an inbound HTTP port
or broadcasting schemas to unrelated peers.

Trust model: ``PROVIDER_RPC`` rides the cluster-wide mutual-TLS Zenoh data
plane (same boundary as ``DATA`` and ``PROVIDER_DATA``). Cluster mTLS
authenticates cluster membership; checking ``caller_node == source_node``
enforces envelope consistency inside that trusted cluster boundary rather than
per-peer cryptographic non-repudiation.

Wire format: 4-byte big-endian unsigned payload length followed by canonical
UTF-8 JSON (matching ``PROVIDER_DATA`` and ``skulk.transport/1``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Literal, cast

from pydantic import Field

from skulk.extensions.calls import MAX_CALL_PAYLOAD_BYTES
from skulk.extensions.capabilities import CapabilityDescriptor, descriptor_revision
from skulk.shared.types.common import NodeId
from skulk.utils.pydantic_ext import CamelCaseModel

_HEADER_LENGTH_BYTES = 4
_RPC_ENVELOPE_OVERHEAD_BYTES = 65_536
MAX_PROVIDER_RPC_BYTES = MAX_CALL_PAYLOAD_BYTES + _RPC_ENVELOPE_OVERHEAD_BYTES
"""Maximum encoded byte length of one ``PROVIDER_RPC`` packet."""

MAX_DESCRIBE_PAGE_BYTES = 768 * 1024
"""Soft serialized payload budget per paginated ``describe`` RPC page."""

MAX_DESCRIBE_PAGES = 64
"""Hard ceiling on ``describe`` pagination round-trips per peer lookup."""

ProviderRpcKind = Literal["request", "response"]
ProviderRpcVerb = Literal["describe", "call", "stream_open", "stream_cancel"]


class ProviderRpcPacket(CamelCaseModel):
    """One unicast capability RPC request or response routed by ``target_node``.

    Attributes:
        target_node: Receiving node id (used as the Zenoh routing-key suffix).
        source_node: Originating node id (where responses are addressed back).
        rpc_id: Caller-minted correlation id pairing one request and response.
        kind: ``"request"`` or ``"response"``.
        verb: Capability RPC verb (``describe``, ``call``, ``stream_open``,
            or ``stream_cancel``).
        payload: Verb-specific JSON object validated by the RPC dispatcher.
    """

    target_node: NodeId
    source_node: NodeId
    rpc_id: str = Field(min_length=1, max_length=128)
    kind: ProviderRpcKind
    verb: ProviderRpcVerb
    payload: dict[str, object]


def descriptors_bundle_revision(
    descriptors: Sequence[CapabilityDescriptor],
) -> str:
    """Return a deterministic 16-hex digest over a node's full descriptor set.

    Callers cache remote descriptors by ``(node_id, descriptors_revision)`` and
    pass ``if_none_match`` on subsequent ``describe`` RPCs so unchanged schemas
    return a tiny ``not_modified`` reply instead of re-transmitting JSON Schema
    bodies.

    Args:
        descriptors: Complete sequence of capability descriptors served by one node.

    Returns:
        16-character lowercase hex SHA-256 prefix over sorted ``(qualified_id, rev)`` pairs.
    """
    pairs = sorted(
        (descriptor.qualified_id, descriptor_revision(descriptor))
        for descriptor in descriptors
    )
    canonical = json.dumps(
        pairs,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(b"skulk-provider-descriptors-v1\0" + canonical).hexdigest()[
        :16
    ]


def encode_provider_rpc_packet(packet: ProviderRpcPacket) -> bytes:
    """Encode a ``ProviderRpcPacket`` as length-prefixed canonical JSON.

    Args:
        packet: Validated RPC packet to serialize.

    Returns:
        4-byte big-endian length prefix followed by canonical UTF-8 JSON bytes.

    Raises:
        ValueError: If the encoded envelope exceeds ``MAX_PROVIDER_RPC_BYTES``.
    """
    envelope = json.dumps(
        {
            "target_node": str(packet.target_node),
            "source_node": str(packet.source_node),
            "rpc_id": packet.rpc_id,
            "kind": packet.kind,
            "verb": packet.verb,
            "payload": packet.payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    if len(envelope) > MAX_PROVIDER_RPC_BYTES:
        raise ValueError(f"provider RPC packet exceeds {MAX_PROVIDER_RPC_BYTES} bytes")
    return len(envelope).to_bytes(_HEADER_LENGTH_BYTES, "big") + envelope


def decode_provider_rpc_packet(wire: bytes) -> ProviderRpcPacket:
    """Decode and strictly validate one ``PROVIDER_RPC`` wire packet.

    Args:
        wire: Raw packet bytes received from the transport.

    Returns:
        Validated :class:`ProviderRpcPacket`.

    Raises:
        ValueError: If framing is truncated, oversized, has trailing bytes, or
            fails schema validation.
    """
    if len(wire) < _HEADER_LENGTH_BYTES:
        raise ValueError("provider RPC packet is missing its header length")
    header_length = int.from_bytes(wire[:_HEADER_LENGTH_BYTES], "big")
    if header_length > MAX_PROVIDER_RPC_BYTES:
        raise ValueError(f"provider RPC packet exceeds {MAX_PROVIDER_RPC_BYTES} bytes")
    header_end = _HEADER_LENGTH_BYTES + header_length
    if header_end != len(wire):
        raise ValueError(
            "provider RPC packet length mismatch (truncated or trailing bytes)"
        )
    decoded_obj = cast(
        object, json.loads(wire[_HEADER_LENGTH_BYTES:header_end].decode("utf-8"))
    )
    if not isinstance(decoded_obj, dict):
        raise ValueError("provider RPC packet body must be a JSON object")
    decoded = cast(dict[str, object], decoded_obj)
    target_node = decoded.get("target_node")
    source_node = decoded.get("source_node")
    if not isinstance(target_node, str) or not target_node:
        raise ValueError("provider RPC packet requires target_node")
    if not isinstance(source_node, str) or not source_node:
        raise ValueError("provider RPC packet requires source_node")
    return ProviderRpcPacket(
        target_node=NodeId(target_node),
        source_node=NodeId(source_node),
        rpc_id=cast(str, decoded.get("rpc_id")),
        kind=cast(ProviderRpcKind, decoded.get("kind")),
        verb=cast(ProviderRpcVerb, decoded.get("verb")),
        payload=cast(dict[str, object], decoded.get("payload")),
    )
