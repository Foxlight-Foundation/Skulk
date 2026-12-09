"""API early refusal before HTTP 200 stream commit and VISION_MEDIA routing for engine packages."""

from __future__ import annotations

import base64
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from pydantic import JsonValue

from skulk.api.main import API
from skulk.provisioning.tests.engine_package_fixtures import engine_descriptor_v2
from skulk.routing.vision_media import VisionMediaPacket
from skulk.shared.election import ElectionMessage
from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.types.commands import (
    ForwarderCommand,
    ForwarderDownloadCommand,
    TextGeneration,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import NodeEnginePackage
from skulk.shared.types.events import IndexedEvent
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.state import State
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId, MlxRingInstance
from skulk.shared.types.worker.runners import RunnerId, ShardAssignments
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.utils.channels import Receiver, channel

_MODEL = ModelId("org/p2-chat")
_NODE = NodeId("worker-node")
_RUNNER = RunnerId("runner-1")
_INSTANCE = InstanceId("instance-1")
_BUILD = "a" * 64
_BACKEND = "tensorfold-rocm"
_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode("ascii")
_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {"name": "get_time", "parameters": {"type": "object"}},
}


def _descriptor(features: list[str]) -> dict[str, JsonValue]:
    doc = engine_descriptor_v2()
    feature_values: list[JsonValue] = list(features)
    doc["operations"] = {
        "chat": {
            "interface_version": 2,
            "features": feature_values,
            "required_features": ["text"],
            "max_parallel_streams": 4,
        }
    }
    return doc


def _build_api_with_package(
    *,
    descriptor: dict[str, JsonValue] | None,
    shard_chat_features: tuple[str, ...] | None = None,
    active_build: str = _BUILD,
) -> tuple[API, Receiver[ForwarderCommand], Receiver[VisionMediaPacket]]:
    command_sender, command_receiver = channel[ForwarderCommand]()
    download_sender, _ = channel[ForwarderDownloadCommand]()
    _, event_receiver = channel[IndexedEvent]()
    _, election_receiver = channel[ElectionMessage]()
    vision_sender, vision_receiver = channel[VisionMediaPacket]()
    _, result_receiver = channel[VisionMediaPacket]()
    api = API(
        NodeId("api-node"),
        port=52415,
        event_receiver=event_receiver,
        command_sender=command_sender,
        download_command_sender=download_sender,
        election_receiver=election_receiver,
        enable_event_log=False,
        mount_dashboard=False,
        vision_media_packet_sender=vision_sender,
        vision_media_packet_receiver=result_receiver,
    )
    card = ModelCard(
        model_id=_MODEL,
        storage_size=Memory.from_bytes(1024),
        n_layers=1,
        hidden_size=16,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    instance = MlxRingInstance(
        instance_id=_INSTANCE,
        shard_assignments=ShardAssignments(
            model_id=_MODEL,
            node_to_runner={_NODE: _RUNNER},
            runner_to_shard={
                _RUNNER: PipelineShardMetadata(
                    model_card=card,
                    device_rank=0,
                    world_size=1,
                    start_layer=0,
                    end_layer=1,
                    n_layers=1,
                    resolved_backend=_BACKEND,
                    resolved_engine_build=_BUILD,
                    engine_chat_features=shard_chat_features,
                )
            },
        ),
        hosts_by_node={_NODE: []},
        ephemeral_port=52416,
    )
    api.state = State(instances={_INSTANCE: instance})
    api._telemetry_view.node_resources[_NODE] = NodeResources(  # pyright: ignore[reportPrivateUsage]
        backends=frozenset([_BACKEND]),
        engine_packages=(
            NodeEnginePackage(
                engine_id="foxlight.tensorfold",
                lane="rocm",
                backend_tag=_BACKEND,
                status="active",
                build=active_build,
                descriptor=descriptor,
            ),
        ),
    )
    return api, command_receiver, vision_receiver


@pytest.mark.asyncio
async def test_api_refuses_undeclared_features_with_http_400_before_200_stream_commit() -> (
    None
):
    """EX1: Streaming /v1/chat/completions returns HTTP 400 before 200 when a build omits features."""
    api, command_receiver, _ = _build_api_with_package(
        descriptor=_descriptor(["text", "usage", "tools"])
    )

    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        # Undeclared logprobs -> HTTP 400 before SSE stream commit!
        lp_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": str(_MODEL),
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "logprobs": True,
                "top_logprobs": 2,
            },
        )
        assert lp_resp.status_code == 400
        assert "logprobs" in lp_resp.text.lower()

        # Undeclared images -> HTTP 400 before SSE stream commit and before VISION_MEDIA staging!
        img_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": str(_MODEL),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{_PNG_B64}"
                                },
                            },
                        ],
                    }
                ],
                "stream": True,
            },
        )
        assert img_resp.status_code == 400
        assert "images" in img_resp.text.lower()

    assert api._pending_vision_media == {}  # pyright: ignore[reportPrivateUsage]
    assert command_receiver.collect() == []

    # Plain text and declared tools succeed on the exact same build.
    plain_cmd = await api._send_text_generation_with_images(  # pyright: ignore[reportPrivateUsage]
        TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="hello")],
        )
    )
    tools_cmd = await api._send_text_generation_with_images(  # pyright: ignore[reportPrivateUsage]
        TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="time?")],
            tools=[_TOOL],
            tool_choice="auto",
            parallel_tool_calls=True,
        )
    )
    dispatched = await command_receiver.receive_at_least(2)
    assert [m.command.command_id for m in dispatched] == [
        plain_cmd.command_id,
        tools_cmd.command_id,
    ]
    assert isinstance(dispatched[1].command, TextGeneration)
    assert dispatched[1].command.task_params.parallel_tool_calls is True


@pytest.mark.asyncio
async def test_api_routes_declared_vision_images_over_vision_media_without_state_bytes() -> (
    None
):
    """EX2: Declared images travel over VISION_MEDIA and never enter State or commands."""
    api, command_receiver, vision_receiver = _build_api_with_package(
        descriptor=_descriptor(["text", "usage", "images"])
    )

    command = await api._send_text_generation_with_images(  # pyright: ignore[reportPrivateUsage]
        TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="describe")],
            images=[_PNG_B64],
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
    )
    forwarded = (await command_receiver.receive_at_least(1))[0].command
    assert isinstance(forwarded, TextGeneration)
    # Raw image bytes are stripped from the replicated command/task payload.
    assert forwarded.task_params.images == []
    assert forwarded.task_params.image_count == 1
    assert forwarded.task_params.total_input_chunks >= 1

    # Verified bytes travel on VISION_MEDIA directly to the worker hosting the package.
    pending = api._pending_vision_media[command.command_id]  # pyright: ignore[reportPrivateUsage]
    await api._send_vision_media_to_target(command.command_id, pending, _NODE)  # pyright: ignore[reportPrivateUsage]
    packets = await vision_receiver.receive_at_least(3)
    assert any(p.kind == "opened" and p.target_node == _NODE for p in packets)
    assert any(
        p.kind == "chunk" and p.data.decode("ascii") == _PNG_B64 for p in packets
    )
    assert any(p.kind == "completed" and p.target_node == _NODE for p in packets)


@pytest.mark.asyncio
async def test_api_schema_1_package_refuses_tools_images_and_logprobs_early() -> None:
    """AC11: Schema 1 packages (no descriptor) keep refusing tools/images/logprobs with HTTP 400."""
    api, _, _ = _build_api_with_package(descriptor=None)

    for params in (
        TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="hi")],
            tools=[_TOOL],
        ),
        TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="hi")],
            images=[_PNG_B64],
        ),
        TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="hi")],
            logprobs=True,
        ),
    ):
        with pytest.raises(HTTPException) as caught:
            await api._send_text_generation_with_images(params)  # pyright: ignore[reportPrivateUsage]
        assert caught.value.status_code == 400


@pytest.mark.asyncio
async def test_api_retains_running_instance_stamped_features_after_build_activation() -> (
    None
):
    """Activating build B on the lane must not falsely HTTP-400 running instance A."""
    api, command_receiver, _ = _build_api_with_package(
        descriptor=_descriptor(["text", "usage"]),
        shard_chat_features=("images", "logprobs", "text", "tools", "usage"),
        active_build="b" * 64,
    )
    cmd = await api._send_text_generation_with_images(  # pyright: ignore[reportPrivateUsage]
        TextGenerationTaskParams(
            model=_MODEL,
            input=[InputMessage(role="user", content="hi")],
            tools=[_TOOL],
            logprobs=True,
        )
    )
    dispatched = await command_receiver.receive_at_least(1)
    assert dispatched[0].command.command_id == cmd.command_id
