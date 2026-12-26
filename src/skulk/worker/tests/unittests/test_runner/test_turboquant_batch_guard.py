from typing import cast

import mlx.core as mx
import pytest
from mlx_lm.tokenizer_utils import TokenizerWrapper

from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    PromptRendererType,
    RuntimeCapabilityCardConfig,
    VisionCardConfig,
)
from skulk.shared.types.common import ModelId
from skulk.shared.types.events import Event
from skulk.shared.types.memory import Memory
from skulk.shared.types.mlx import Model
from skulk.shared.types.tasks import TaskId
from skulk.utils.channels import mp_channel
from skulk.worker.runner.llm_inference.batch_generator import (
    BatchGenerator,
    DualModeGenerator,
    SequentialGenerator,
)
from skulk.worker.runner.llm_inference.runner import Builder


class _FakeTokenizer:
    has_tool_calling = False
    tool_call_start = None
    tool_call_end = None
    tool_parser = None


class _FakeModel:
    layers = []


class _FalseyModel(_FakeModel):
    def __bool__(self) -> bool:
        return False


@pytest.mark.parametrize(
    "kv_backend",
    ["turboquant", "turboquant_adaptive", "optiq"],
)
def test_builder_forces_sequential_for_quantized_kv_backends(
    monkeypatch: pytest.MonkeyPatch,
    kv_backend: str,
) -> None:
    _, cancel_recv = mp_channel[TaskId]()
    event_send, _ = mp_channel[Event]()

    monkeypatch.setattr(
        "skulk.worker.runner.llm_inference.runner.get_kv_cache_backend",
        lambda: kv_backend,
    )

    builder = Builder(
        model_id=ModelId("test-model"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, None),
    )

    generator = builder.build()

    assert isinstance(generator, SequentialGenerator)
    assert not isinstance(generator, BatchGenerator)


def test_builder_uses_batch_generator_for_mlx_quantized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, cancel_recv = mp_channel[TaskId]()
    event_send, _ = mp_channel[Event]()

    monkeypatch.setattr(
        "skulk.worker.runner.llm_inference.runner.get_kv_cache_backend",
        lambda: "mlx_quantized",
    )

    builder = Builder(
        model_id=ModelId("test-model"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, None),
    )

    generator = builder.build()

    assert isinstance(generator, BatchGenerator)
    assert not isinstance(generator, SequentialGenerator)


def test_builder_accepts_falsey_but_present_inference_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, cancel_recv = mp_channel[TaskId]()
    event_send, _ = mp_channel[Event]()

    monkeypatch.setattr(
        "skulk.worker.runner.llm_inference.runner.get_kv_cache_backend",
        lambda: "default",
    )

    builder = Builder(
        model_id=ModelId("test-model"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FalseyModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, None),
    )

    generator = builder.build()

    assert isinstance(generator, BatchGenerator)
    assert not isinstance(generator, SequentialGenerator)


def test_builder_forces_sequential_for_gemma4_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, cancel_recv = mp_channel[TaskId]()
    event_send, _ = mp_channel[Event]()

    monkeypatch.setattr(
        "skulk.worker.runner.llm_inference.runner.get_kv_cache_backend",
        lambda: "default",
    )

    builder = Builder(
        model_id=ModelId("local/custom-gemma-runtime"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, None),
        model_card=ModelCard(
            model_id=ModelId("local/custom-gemma-runtime"),
            storage_size=Memory(),
            n_layers=1,
            hidden_size=1,
            supports_tensor=False,
            tasks=[ModelTask.TextGeneration],
            runtime=RuntimeCapabilityCardConfig(
                prompt_renderer=PromptRendererType.Gemma4
            ),
        ),
    )

    generator = builder.build()

    # Single-node Gemma 4 now uses BatchGenerator for continuous batching.
    assert isinstance(generator, BatchGenerator)
    assert not isinstance(generator, SequentialGenerator)

    # Distributed Gemma 4 still forces SequentialGenerator until distributed
    # BatchGenerator compatibility is qualified.
    class _FakeGroup:
        def rank(self) -> int:
            return 0

        def size(self) -> int:
            return 2

    dist_builder = Builder(
        model_id=ModelId("local/custom-gemma-runtime"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, cast(object, _FakeGroup())),
        model_card=ModelCard(
            model_id=ModelId("local/custom-gemma-runtime"),
            storage_size=Memory(),
            n_layers=1,
            hidden_size=1,
            supports_tensor=False,
            tasks=[ModelTask.TextGeneration],
            runtime=RuntimeCapabilityCardConfig(
                prompt_renderer=PromptRendererType.Gemma4
            ),
        ),
    )
    dist_generator = dist_builder.build()
    assert isinstance(dist_generator, SequentialGenerator)
    assert not isinstance(dist_generator, BatchGenerator)


def test_builder_uses_dual_mode_for_native_vision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLM text batches while image requests retain reference generation."""
    _, cancel_recv = mp_channel[TaskId]()
    event_send, _ = mp_channel[Event]()

    monkeypatch.setattr(
        "skulk.worker.runner.llm_inference.runner.get_kv_cache_backend",
        lambda: "default",
    )

    builder = Builder(
        model_id=ModelId("local/custom-qwen-vl"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, None),
        model_card=ModelCard(
            model_id=ModelId("local/custom-qwen-vl"),
            storage_size=Memory(),
            n_layers=1,
            hidden_size=1,
            supports_tensor=False,
            tasks=[ModelTask.TextGeneration],
            vision=VisionCardConfig(
                image_token_id=1,
                model_type="qwen3_vl",
            ),
        ),
    )

    generator = builder.build()

    assert isinstance(generator, DualModeGenerator)
    assert isinstance(generator.text_generator, BatchGenerator)
    assert isinstance(generator.vision_generator, SequentialGenerator)
    assert not isinstance(generator, BatchGenerator)


def test_builder_uses_adaptive_dual_mode_for_single_node_mtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-node embedded MTP routes c=1 sequentially and bursts to BatchGenerator."""
    _, cancel_recv = mp_channel[TaskId]()
    event_send, _ = mp_channel[Event]()

    monkeypatch.setattr(
        "skulk.worker.runner.llm_inference.runner.get_kv_cache_backend",
        lambda: "default",
    )

    sentinel_mtp = cast(object, {"head": "fake"})
    builder = Builder(
        model_id=ModelId("local/qwen3.5-9b-mtp"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, None),
        mtp_weights=cast(dict[str, mx.array], sentinel_mtp),
    )

    generator = builder.build()

    assert isinstance(generator, DualModeGenerator)
    assert generator.prefer_sequential_for_single_text is True
    assert isinstance(generator.text_generator, BatchGenerator)
    assert isinstance(generator.vision_generator, SequentialGenerator)
    assert generator.vision_generator.mtp_weights is sentinel_mtp


def test_builder_keeps_sequential_for_multinode_mtp_and_assistant_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-node MTP and assistant-model drafting remain strictly sequential."""
    _, cancel_recv = mp_channel[TaskId]()
    event_send, _ = mp_channel[Event]()

    monkeypatch.setattr(
        "skulk.worker.runner.llm_inference.runner.get_kv_cache_backend",
        lambda: "default",
    )

    class _FakeGroup:
        def rank(self) -> int:
            return 0

        def size(self) -> int:
            return 2

    sentinel_mtp = cast(dict[str, mx.array], cast(object, {"head": "fake"}))
    multinode = Builder(
        model_id=ModelId("local/qwen3.5-9b-mtp"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group, cast(object, _FakeGroup())),
        mtp_weights=sentinel_mtp,
    ).build()
    assert isinstance(multinode, SequentialGenerator)

    with_assistant = Builder(
        model_id=ModelId("local/qwen3.5-9b-mtp"),
        event_sender=event_send,
        cancel_receiver=cancel_recv,
        inference_model=cast(Model, cast(object, _FakeModel())),
        tokenizer=cast(TokenizerWrapper, cast(object, _FakeTokenizer())),
        group=cast(mx.distributed.Group | None, None),
        mtp_weights=sentinel_mtp,
        assistant_model=cast(Model, cast(object, _FakeModel())),
    ).build()
    assert isinstance(with_assistant, SequentialGenerator)
