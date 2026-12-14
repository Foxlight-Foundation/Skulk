# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Real small Qwen4 modules exercise native streams and committed-pair caches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Protocol, cast
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

pytest.importorskip("mlx_vlm.models.qwen4_moe")

from mlx_vlm.models.qwen4_exp.language import LanguageModel
from mlx_vlm.models.qwen4_moe.config import ModelConfig, TextConfig
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
    Qwen4ExpMTPDraftModel,
)

from skulk.shared.types.mlx import Model
from skulk.worker.engines.mlx.drafters import build_drafter
from skulk.worker.engines.mlx.drafters.qwen4_sidecar import (
    Qwen4SidecarDrafter,
    build_qwen4_sidecar_drafter,
    qwen4_trunk_and_head,
)


class _Logits(Protocol):
    logits: mx.array


def _target(*, ple: bool = False) -> LanguageModel:
    args = TextConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        eos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        hc_lowrank=8,
        ple_layer_ids=[1] if ple else [],
        ple_embed_dim=32,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=32,
        indexer_compress_ratio=4,
        layer_types=["linear_attention", "full_attention"],
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rope_parameters={
            "type": "default",
            "mrope_section": [1, 1, 2],
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
        },
    )
    return LanguageModel(args, config=ModelConfig(text_config=args))


def _weights(target: LanguageModel) -> dict[str, mx.array]:
    head = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config=target.args))
    return cast(
        dict[str, mx.array],
        {"mtp." + key: value for key, value in tree_flatten(head.parameters())},
    )


def test_native_qwen4_trunk_preserves_all_hyper_connection_streams() -> None:
    """The verifier sees native logits instead of a Qwen3.5 approximation."""
    target = _target()
    hooks = qwen4_trunk_and_head(target)
    assert hooks is not None
    trunk, head = hooks
    tokens = mx.array([[1, 2, 3]])
    expected = cast(_Logits, target(tokens, cache=target.make_cache())).logits
    hidden = trunk(tokens, cache=target.make_cache())
    actual = head(hidden)
    mx.eval(expected, actual)
    assert hidden.shape == (1, 3, 128)
    assert mx.allclose(actual, expected, atol=1e-6).item()
    assert mx.array_equal(
        mx.argmax(actual, axis=-1), mx.argmax(expected, axis=-1)
    ).item()


def test_qwen4_sidecar_keeps_only_committed_cache_positions() -> None:
    """Chained drafts and indexer keys are removed before the next real pair."""
    target = _target()
    weights = _weights(target)
    first = build_drafter(target, weights)
    second = build_drafter(target, weights)
    assert isinstance(first, Qwen4SidecarDrafter)
    assert isinstance(second, Qwen4SidecarDrafter)
    hooks = qwen4_trunk_and_head(target)
    assert hooks is not None
    hidden = hooks[0](mx.array([[1, 2, 3]]), cache=target.make_cache())[0]
    for drafter in (first, second):
        drafter.begin_request(())
        drafter.observe(hidden[:2], mx.array([2, 3]))
    deep = first.draft(hidden[2], 4, depth=3)
    shallow = second.draft(hidden[2], 4, depth=1)
    mx.eval(deep, shallow)
    assert deep.shape == (3, 32)
    assert mx.allclose(deep[0], shallow[0], atol=1e-6).item()
    for drafter in (first, second):
        assert drafter._head._next_position == 3
        assert all(cache.offset == 3 for cache in drafter._head._cache)
    actual = first.draft(hidden[2], 5)
    expected = second.draft(hidden[2], 5)
    mx.eval(actual, expected)
    assert mx.allclose(actual, expected, atol=1e-6).item()
    first.begin_request(())
    assert first._head._next_position == 0
    assert all(cache.offset == 0 for cache in first._head._cache)


def test_qwen4_head_refuses_wrong_family_partial_weights_and_packed_sidecars() -> None:
    """A matching name cannot substitute for strict family and tensor contracts."""
    target = _target()
    weights = _weights(target)
    fake = SimpleNamespace(args=target.args)
    assert build_qwen4_sidecar_drafter(fake, weights) is None
    missing = {key: value for key, value in weights.items() if "self_attn" not in key}
    assert build_qwen4_sidecar_drafter(target, missing) is None
    packed = {**weights, "mtp.fc_hidden.scales": mx.ones((1, 1))}
    assert build_qwen4_sidecar_drafter(target, packed) is None
    integers = {
        **weights,
        "mtp.fc_hidden.weight": weights["mtp.fc_hidden.weight"].astype(mx.uint32),
    }
    assert build_qwen4_sidecar_drafter(target, integers) is None
    wrong_shape = {**weights, "mtp.fc_hidden.weight": mx.zeros((8, 16))}
    assert build_qwen4_sidecar_drafter(target, wrong_shape) is None


@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("bits", [None, 4, 5, 8])
def test_real_qwen4_speculation_preserves_native_greedy_tokens(
    depth: int, bits: int | None
) -> None:
    """Native recurrent, PLE and QSA caches survive rejected draft rounds."""
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    from skulk.worker.engines.mlx.generator.generate import _stream_generate_with_mtp

    mx.random.seed(17)
    target = _target(ple=True)
    if bits is not None:

        def quantizable(_path: str, module: nn.Module) -> bool:
            weight = getattr(module, "weight", None)
            return (
                callable(getattr(module, "to_quantized", None))
                and isinstance(weight, mx.array)
                and weight.ndim >= 2
                and weight.shape[-1] % 32 == 0
            )

        nn.quantize(target, bits=bits, group_size=32, class_predicate=quantizable)
    drafter = build_drafter(target, _weights(target))
    assert isinstance(drafter, Qwen4SidecarDrafter)
    hooks = qwen4_trunk_and_head(target)
    assert hooks is not None
    prompt = mx.array([1, 2, 3])
    cache = target.make_cache()
    tokens = prompt[None]
    expected: list[int] = []
    for _ in range(8):
        logits = cast(_Logits, target(tokens, cache=cache)).logits
        token = int(mx.argmax(logits[0, -1]).item())
        expected.append(token)
        tokens = mx.array([[token]])
    tokenizer = MagicMock(spec=TokenizerWrapper)
    detokenizer = MagicMock()
    detokenizer.last_segment = ""
    tokenizer.detokenizer = detokenizer
    tokenizer.eos_token_ids = []
    outputs = list(
        _stream_generate_with_mtp(
            model=cast(Model, cast(object, SimpleNamespace(language_model=target))),
            tokenizer=tokenizer,
            drafter=drafter,
            trunk_fn=hooks[0],
            head_fn=hooks[1],
            prompt=prompt,
            max_tokens=8,
            sampler=lambda logits: mx.argmax(logits, axis=-1),
            logits_processors=[],
            prompt_cache=target.make_cache(),
            kv_group_size=None,
            kv_bits=None,
            depth=depth,
            fail_loud_on_drafter_error=True,
        )
    )
    assert [output.token for output in outputs] == expected
