# pyright: reportPrivateUsage=false
"""Qwen4's native hyper-connection MTP head on Skulk's committed-pair stream.

The issued mlx-vlm implementation owns tensor sanitization and head arithmetic.
This adapter owns request reset and discards speculative cache suffixes before
returning drafts. It never uses the Qwen3.5 decoder or normalization conventions.
"""

from __future__ import annotations

from importlib import import_module
from typing import Callable, Protocol, Sequence, cast

import mlx.core as mx
from loguru import logger

from skulk.worker.engines.mlx.drafters.introspection import get_head_fn
from skulk.worker.engines.mlx.drafters.protocol import Drafter

QWEN4_REQUIRED_KEYS = frozenset(
    {
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
    }
)
_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_exp_text", "qwen4_moe_text"})


class _Cache(Protocol):
    offset: int

    def trim(self, count: int) -> int: ...


class _NativeHead(Protocol):
    _cache: list[_Cache]
    _next_position: int

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]: ...

    def load_weights(
        self, weights: list[tuple[str, mx.array]], *, strict: bool
    ) -> object: ...

    def reset(self, target: object) -> list[_Cache]: ...

    def _forward_tokens(
        self, tokens: mx.array, hidden: mx.array, token_dtype: mx.Dtype
    ) -> tuple[mx.array, mx.array]: ...


class _Output(Protocol):
    hidden_states: list[mx.array] | None


class _Trunk(Protocol):
    hyper_connection_mixer: Callable[[mx.array], mx.array]


class _Args(Protocol):
    hidden_size: int
    hc_count: int


class _Target(Protocol):
    args: _Args
    model: _Trunk

    def __call__(
        self, tokens: mx.array, *, cache: object, return_hidden: bool, skip_logits: bool
    ) -> _Output: ...


def _target(model: object) -> _Target | None:
    target = getattr(model, "language_model", model)
    args = getattr(target, "args", None)
    if getattr(args, "model_type", None) not in _MODEL_TYPES:
        return None
    # qwen4_moe's issued loader explicitly reuses this language-model class.
    # Recognizing that real class avoids treating arbitrary Qwen-shaped trunks
    # as compatible or spoofing a model_type to pass an upstream validator.
    try:
        language = import_module("mlx_vlm.models.qwen4_exp.language")
        target_type = cast(type[object], language.LanguageModel)
    except (ImportError, AttributeError):
        return None
    if not isinstance(target, target_type):
        return None
    layers = getattr(getattr(target, "model", None), "layers", None)
    if not isinstance(layers, list) or len(cast(list[object], layers)) != getattr(
        args, "num_hidden_layers", None
    ):
        return None
    return cast(_Target, target)


def qwen4_trunk_and_head(
    model: object,
) -> tuple[Callable[..., mx.array], Callable[..., mx.array]] | None:
    """Expose native pre-mixer streams without reconstructing Qwen4's trunk."""
    target = _target(model)
    projection = get_head_fn(model)
    if target is None or projection is None:
        return None
    width = target.args.hidden_size * target.args.hc_count

    def trunk(tokens: mx.array, cache: object = None) -> mx.array:
        output = target(tokens, cache=cache, return_hidden=True, skip_logits=True)
        states = output.hidden_states
        if not states or len(states) != 1 or states[0].shape[-1] != width:
            raise ValueError(
                "Qwen4 MTP requires the complete native pre-mixer hidden state"
            )
        return states[0]

    def head(hidden: mx.array) -> mx.array:
        return projection(target.model.hyper_connection_mixer(hidden))

    return trunk, head


class Qwen4SidecarDrafter:
    """Keep Qwen4's private QSA caches aligned with committed hidden/token pairs."""

    def __init__(
        self,
        target: _Target,
        head: _NativeHead,
        projection: Callable[[mx.array], mx.array],
    ) -> None:
        self._target = target
        self._head = head
        self._projection = projection

    def begin_request(self, prompt_cache: Sequence[object]) -> None:
        """Reset private caches; the target's cache remains owned by the verifier."""
        del prompt_cache
        self._head.reset(self._target)

    def observe(self, hiddens: mx.array, next_tokens: mx.array) -> None:
        """Consume each committed pair once at its native absolute position."""
        if (
            hiddens.ndim != 2
            or next_tokens.ndim != 1
            or hiddens.shape[0] != next_tokens.shape[0]
        ):
            raise ValueError("Qwen4 MTP observe requires aligned hidden/token pairs")
        if next_tokens.size:
            self._head._forward_tokens(next_tokens[None], hiddens[None], mx.int32)

    def draft(self, hidden: mx.array, next_token: int, depth: int = 1) -> mx.array:
        """Consume one committed pair, then roll back every speculative suffix."""
        mixed, streams = self._head._forward_tokens(
            mx.array([[next_token]], dtype=mx.int32), hidden[None, None], mx.int32
        )
        rows = [self._projection(mixed)[0, -1].astype(mx.float32)]
        position = self._head._next_position
        offsets = [cache.offset for cache in self._head._cache]
        try:
            for _ in range(1, max(depth, 1)):
                token = mx.argmax(rows[-1]).reshape(1, 1)
                mixed, streams = self._head._forward_tokens(token, streams, mx.int32)
                rows.append(self._projection(mixed)[0, -1].astype(mx.float32))
        finally:
            for cache, offset in zip(self._head._cache, offsets, strict=True):
                cache.trim(cache.offset - offset)
            self._head._next_position = position
        return mx.stack(rows)


def build_qwen4_sidecar_drafter(
    model: object, weights: dict[str, mx.array]
) -> Drafter | None:
    """Strict-load Qwen4 heads through the issued loader, rejecting family drift."""
    try:
        target = _target(model)
        projection = get_head_fn(model)
        if target is None or projection is None:
            raise ValueError(
                "Qwen4 MTP requires its issued native language-model loader"
            )
        if any(key.endswith((".scales", ".biases")) for key in weights):
            raise ValueError("Qwen4 MTP sidecars must contain unquantized head tensors")
        if any(
            value.dtype not in {mx.float16, mx.bfloat16, mx.float32}
            for value in weights.values()
        ):
            raise ValueError("Qwen4 MTP sidecars require floating-point head tensors")
        config_module = import_module(
            "mlx_vlm.speculative.drafters.qwen4_exp_mtp.config"
        )
        factory_module = import_module(
            "mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp"
        )
        config_factory = cast(Callable[..., object], config_module.Qwen4ExpMTPConfig)
        head_factory = cast(
            Callable[[object], _NativeHead], factory_module.Qwen4ExpMTPDraftModel
        )
        head = head_factory(config_factory(text_config=target.args))
        head.load_weights(list(head.sanitize(weights).items()), strict=True)
        return Qwen4SidecarDrafter(target, head, projection)
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        logger.warning("Qwen4 MTP sidecar rejected: {}; running without MTP", error)
        return None
