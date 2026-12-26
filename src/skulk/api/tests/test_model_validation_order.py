"""Tests that request validation happens before capability-driven card loading."""

from collections.abc import Awaitable, Callable
from typing import Never, cast

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from skulk.api.main import API
from skulk.api.types import (
    BenchChatCompletionRequest,
    BenchChatCompletionResponse,
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
)
from skulk.api.types.claude_api import ClaudeMessage, ClaudeMessagesRequest
from skulk.api.types.ollama_api import (
    OllamaChatRequest,
    OllamaGenerateRequest,
    OllamaMessage,
)
from skulk.api.types.openai_responses import ResponsesRequest
from skulk.shared.models.model_cards import (
    AudioCardConfig,
    AudioCardKind,
    ModelCard,
    ModelTask,
)
from skulk.shared.types.commands import TextGeneration
from skulk.shared.types.common import CommandId, ModelId, NodeId
from skulk.shared.types.memory import Memory
from skulk.shared.types.state import State
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId, MlxRingInstance
from skulk.shared.types.worker.runners import RunnerId, RunnerReady, ShardAssignments
from skulk.shared.types.worker.shards import PipelineShardMetadata


def _get_running_model_card_fn(api: API) -> Callable[[ModelId], Awaitable[ModelCard]]:
    """Return the protected running-card helper with an explicit callable type."""
    return cast(
        Callable[[ModelId], Awaitable[ModelCard]],
        object.__getattribute__(api, "_get_running_model_card"),
    )


def _build_running_state(running_card: ModelCard) -> State:
    """Build a minimal typed State containing one running pipeline instance."""
    runner_id = RunnerId("runner-1")
    node_id = NodeId("node-1")
    return State(
        instances={
            InstanceId("instance-1"): MlxRingInstance(
                instance_id=InstanceId("instance-1"),
                shard_assignments=ShardAssignments(
                    model_id=running_card.model_id,
                    runner_to_shard={
                        runner_id: PipelineShardMetadata(
                            model_card=running_card,
                            device_rank=0,
                            world_size=1,
                            start_layer=0,
                            end_layer=1,
                            n_layers=1,
                        )
                    },
                    node_to_runner={node_id: runner_id},
                ),
                hosts_by_node={node_id: []},
                ephemeral_port=52415,
            )
        },
        runners={runner_id: RunnerReady()},
    )


def _speech_card(task: ModelTask, kind: AudioCardKind) -> ModelCard:
    """Build a mounted speech-only card for text-admission tests."""

    return ModelCard(
        model_id=ModelId(f"test/{kind.value}-only"),
        storage_size=Memory.from_mb(100),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[task],
        capabilities=[kind.value],
        audio=AudioCardConfig(kind=kind),
    )


@pytest.mark.anyio
async def test_chat_completions_validates_model_before_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid chat models should fail locally before the adapter tries to build task params."""

    async def _fail_if_called(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("chat_request_to_text_generation should not run before validation")

    async def _raise_not_found(self: API, model_id: ModelId) -> ModelId:
        raise HTTPException(status_code=404, detail=f"No instance found for model {model_id}")

    monkeypatch.setattr("skulk.api.main.chat_request_to_text_generation", _fail_if_called)
    monkeypatch.setattr(API, "_resolve_and_validate_text_model", _raise_not_found)

    api = object.__new__(API)
    payload = ChatCompletionRequest(
        model=ModelId("missing/model"),
        messages=[ChatCompletionMessage(role="user", content="hello")],
    )

    with pytest.raises(HTTPException) as exc_info:
        await api.chat_completions(payload)

    assert exc_info.value.status_code == 404


@pytest.mark.anyio
async def test_openai_responses_validates_model_before_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid responses models should fail locally before the adapter tries to build task params."""

    async def _fail_if_called(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError(
            "responses_request_to_text_generation should not run before validation"
        )

    async def _raise_not_found(self: API, model_id: ModelId) -> ModelId:
        raise HTTPException(status_code=404, detail=f"No instance found for model {model_id}")

    monkeypatch.setattr("skulk.api.main.responses_request_to_text_generation", _fail_if_called)
    monkeypatch.setattr(API, "_resolve_and_validate_text_model", _raise_not_found)

    api = object.__new__(API)
    payload = ResponsesRequest(
        model=ModelId("missing/model"),
        input="hello",
    )

    with pytest.raises(HTTPException) as exc_info:
        await api.openai_responses(payload)

    assert exc_info.value.status_code == 404


@pytest.mark.anyio
async def test_claude_messages_validates_model_before_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid Claude models should fail before adapter conversion runs."""

    async def _fail_if_called(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("claude_request_to_text_generation should not run before validation")

    async def _raise_not_found(self: API, model_id: ModelId) -> ModelId:
        raise HTTPException(status_code=404, detail=f"No instance found for model {model_id}")

    monkeypatch.setattr("skulk.api.main.claude_request_to_text_generation", _fail_if_called)
    monkeypatch.setattr(API, "_resolve_and_validate_text_model", _raise_not_found)

    api = object.__new__(API)
    payload = ClaudeMessagesRequest(
        model=ModelId("missing/model"),
        max_tokens=100,
        messages=[ClaudeMessage(role="user", content="hello")],
    )

    with pytest.raises(HTTPException) as exc_info:
        await api.claude_messages(payload)

    assert exc_info.value.status_code == 404


@pytest.mark.anyio
async def test_running_text_requests_use_in_memory_model_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """Running text requests should not depend on ModelCard.load cache/fetch behavior."""

    running_card = ModelCard(
        model_id=ModelId("mlx-community/gemma-4-26b-a4b-it-4bit"),
        storage_size=Memory.from_mb(100),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        capabilities=["text", "vision", "thinking"],
        family="gemma",
    )

    async def _fail_if_called(model_id: ModelId) -> ModelCard:
        raise AssertionError(f"ModelCard.load should not be called for running model {model_id}")

    monkeypatch.setattr("skulk.api.main.ModelCard.load", _fail_if_called)

    api = object.__new__(API)
    api.state = _build_running_state(running_card)

    resolved = await _get_running_model_card_fn(api)(running_card.model_id)

    assert resolved == running_card


@pytest.mark.anyio
async def test_inference_catalog_misses_are_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict catalog lookup must not turn unknown inference models into 500s."""
    model_id = ModelId("missing/model")

    async def _unknown(_model_id: ModelId) -> ModelCard:
        raise ValueError(f"Unknown model {_model_id}")

    monkeypatch.setattr(ModelCard, "load", _unknown)
    api = object.__new__(API)
    api.state = State()

    with pytest.raises(HTTPException) as running_error:
        await _get_running_model_card_fn(api)(model_id)
    assert running_error.value.status_code == 404

    image_validator = cast(
        Callable[[ModelId, ModelTask], Awaitable[ModelId]],
        object.__getattribute__(api, "_validate_image_model"),
    )
    with pytest.raises(HTTPException) as image_error:
        await image_validator(model_id, ModelTask.TextToImage)
    assert image_error.value.status_code == 404

    embedding_validator = cast(
        Callable[[ModelId], Awaitable[ModelId]],
        object.__getattribute__(api, "_validate_embedding_model"),
    )
    with pytest.raises(HTTPException) as embedding_error:
        await embedding_validator(model_id)
    assert embedding_error.value.status_code == 404


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["generations", "edits"])
@pytest.mark.parametrize("replaced", [False, True])
async def test_images_refuse_a_running_chat_model(
    path: str, replaced: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A picture request must not reach a chat runner, which would stop on it.

    The runner keeps the card it started with, so a card that replaced it since
    does not decide.
    """

    card = ModelCard(
        model_id=ModelId("mlx-community/chat-only"),
        storage_size=Memory.from_mb(100),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    api = object.__new__(API)
    api.state = _build_running_state(card)

    images = [ModelTask.TextToImage, ModelTask.ImageToImage]
    listed = card.model_copy(update={"tasks": images}) if replaced else card

    async def _load(_model_id: ModelId) -> ModelCard:
        return listed

    monkeypatch.setattr(ModelCard, "load", _load)
    validator = cast(
        Callable[[ModelId, ModelTask], Awaitable[ModelId]],
        object.__getattribute__(api, "_validate_image_model"),
    )
    task = ModelTask.TextToImage if path == "generations" else ModelTask.ImageToImage

    with pytest.raises(HTTPException) as refused:
        await validator(card.model_id, task)

    assert refused.value.status_code == 400


@pytest.mark.anyio
async def test_a_chat_replica_does_not_block_another_instances_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request for one instance is judged by that instance alone."""

    chat = ModelCard(
        model_id=ModelId("mlx-community/replaced"),
        storage_size=Memory.from_mb(100),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
    )
    images = chat.model_copy(update={"tasks": [ModelTask.TextToImage]})
    old = _build_running_state(chat).instances[InstanceId("instance-1")]
    new = _build_running_state(images).instances[InstanceId("instance-1")]
    wanted = InstanceId("instance-2")
    api = object.__new__(API)
    api.state = State(
        instances={
            old.instance_id: old,
            wanted: new.model_copy(update={"instance_id": wanted}),
        }
    )

    async def _load(_model_id: ModelId) -> ModelCard:
        return images

    monkeypatch.setattr(ModelCard, "load", _load)
    validator = cast(
        Callable[[ModelId, ModelTask, InstanceId | None], Awaitable[ModelId]],
        object.__getattribute__(api, "_validate_image_model"),
    )

    assert await validator(chat.model_id, ModelTask.TextToImage, wanted) == (
        chat.model_id
    )
    with pytest.raises(HTTPException) as refused:
        await validator(chat.model_id, ModelTask.TextToImage, None)
    assert refused.value.status_code == 400


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("task", "kind"),
    [
        (ModelTask.TextToSpeech, AudioCardKind.TextToSpeech),
        (ModelTask.SpeechToText, AudioCardKind.SpeechToText),
    ],
)
async def test_chat_rejects_speech_only_models_before_dispatch(
    task: ModelTask,
    kind: AudioCardKind,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A modality mismatch must not emit text work or disturb the speech runner."""

    card = _speech_card(task, kind)
    api = object.__new__(API)
    api.state = _build_running_state(card)

    async def _fail_if_called(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("speech-only models must fail before text dispatch")

    monkeypatch.setattr("skulk.api.main.chat_request_to_text_generation", _fail_if_called)
    monkeypatch.setattr(api, "_send_text_generation_with_images", _fail_if_called)

    payload = ChatCompletionRequest(
        model=card.model_id,
        messages=[ChatCompletionMessage(role="user", content="hello")],
    )

    with pytest.raises(HTTPException) as exc_info:
        await api.chat_completions(payload)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == (
        f"Model {card.model_id} is not a text-generation model"
    )
    assert all(isinstance(runner, RunnerReady) for runner in api.state.runners.values())


@pytest.mark.anyio
async def test_ollama_chat_validates_model_before_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid Ollama chat models should fail locally before adapter conversion."""

    def _fail_if_called(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("ollama_request_to_text_generation should not run before validation")

    async def _raise_not_found(self: API, model_id: ModelId) -> ModelId:
        raise HTTPException(status_code=404, detail=f"No instance found for model {model_id}")

    monkeypatch.setattr("skulk.api.main.ollama_request_to_text_generation", _fail_if_called)
    monkeypatch.setattr(API, "_resolve_and_validate_text_model", _raise_not_found)

    api = object.__new__(API)
    scope = {
        "type": "http",
        "method": "POST",
        "headers": [(b"content-type", b"application/json")],
    }
    body = OllamaChatRequest(
        model=ModelId("missing/model"),
        messages=[OllamaMessage(role="user", content="hello")],
    ).model_dump_json().encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request(scope, receive=receive)

    with pytest.raises(HTTPException) as exc_info:
        await api.ollama_chat(request)

    assert exc_info.value.status_code == 404


@pytest.mark.anyio
async def test_ollama_generate_validates_model_before_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid Ollama generate models should fail locally before adapter conversion."""

    def _fail_if_called(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("ollama_generate_request_to_text_generation should not run before validation")

    async def _raise_not_found(self: API, model_id: ModelId) -> ModelId:
        raise HTTPException(status_code=404, detail=f"No instance found for model {model_id}")

    monkeypatch.setattr("skulk.api.main.ollama_generate_request_to_text_generation", _fail_if_called)
    monkeypatch.setattr(API, "_resolve_and_validate_text_model", _raise_not_found)

    api = object.__new__(API)
    scope = {
        "type": "http",
        "method": "POST",
        "headers": [(b"content-type", b"application/json")],
    }
    body = OllamaGenerateRequest(
        model=ModelId("missing/model"),
        prompt="hello",
    ).model_dump_json().encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request(scope, receive=receive)

    with pytest.raises(HTTPException) as exc_info:
        await api.ollama_generate(request)

    assert exc_info.value.status_code == 404


@pytest.mark.anyio
async def test_bench_chat_completions_uses_running_model_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """Benchmark chat should use the same model-aware defaults as normal chat."""

    running_card = ModelCard(
        model_id=ModelId("mlx-community/gemma-4-26b-a4b-it-4bit"),
        storage_size=Memory.from_mb(100),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        capabilities=["text", "vision", "thinking"],
        family="gemma",
    )

    api = object.__new__(API)
    api.state = _build_running_state(running_card)

    captured: dict[str, object] = {}

    async def _capture_adapter(
        request: BenchChatCompletionRequest,
        *,
        model_card: ModelCard | None = None,
    ) -> TextGenerationTaskParams:
        captured["request_model"] = request.model
        captured["model_card"] = model_card
        return TextGenerationTaskParams(
            model=request.model,
            input=[InputMessage(role="user", content="hello")],
            stream=False,
            bench=False,
        )

    async def _send_task(task_params: TextGenerationTaskParams) -> TextGeneration:
        captured["task_params"] = task_params
        return TextGeneration(
            command_id=CommandId("cmd-1"),
            task_params=task_params,
        )

    async def _collect_stats(
        command_id: CommandId, model_id: ModelId
    ) -> BenchChatCompletionResponse:
        captured["command_id"] = command_id
        captured["collect_model"] = model_id
        return BenchChatCompletionResponse(
            id=str(command_id),
            created=0,
            model=str(running_card.model_id),
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content="done"),
                    finish_reason="stop",
                )
            ],
        )

    monkeypatch.setattr("skulk.api.main.chat_request_to_text_generation", _capture_adapter)
    monkeypatch.setattr(api, "_send_text_generation_with_images", _send_task)
    monkeypatch.setattr(api, "_collect_text_generation_with_stats", _collect_stats)

    payload = BenchChatCompletionRequest(
        model=running_card.model_id,
        messages=[ChatCompletionMessage(role="user", content="hello")],
    )

    response = await api.bench_chat_completions(payload)

    assert captured["request_model"] == running_card.model_id
    assert captured["model_card"] == running_card
    assert captured["command_id"] == CommandId("cmd-1")
    # The resolved model is threaded to the collector for the envelope tap (#596).
    assert captured["collect_model"] == running_card.model_id
    assert response.model == str(running_card.model_id)
