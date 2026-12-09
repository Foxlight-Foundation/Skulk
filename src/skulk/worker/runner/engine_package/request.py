"""The exact load an engine package is asked for, for one placement.

The runner states these settings outright when it loads, and the worker asks
the adapter what the same load needs before it dispatches it. Both build the
request here, so the figure the engine reports is for the load it then
receives.
"""

import os
from typing import Final

from skulk.download.download_utils import build_model_path
from skulk.engines.descriptor import (
    EnginePackageDescriptor,
    verify_stamped_engine_options,
)
from skulk.engines.dialect import (
    MAX_DIALECT_PARALLEL_STREAMS,
    negotiated_chat_parallel_streams,
)
from skulk.engines.protocol import LoadSettings, ModelIdentity
from skulk.shared.types.common import ModelId
from skulk.shared.types.worker.shards import ShardMetadata
from skulk.worker.runner.llama_cpp.runner import serving_n_ctx

PARALLEL_STREAMS: Final = 1
"""Default streams for Protocol 1 or single-stream packaged engines."""

MAX_PARALLEL_STREAMS: Final = MAX_DIALECT_PARALLEL_STREAMS
"""Hard upper bound on concurrent streams requested for one packaged engine."""

MAX_PARALLEL_STREAMS_ENV: Final = "SKULK_ENGINE_PACKAGE_MAX_PARALLEL_STREAMS"
"""Optional host environment cap on packaged engine parallel streams (1..256)."""

MAX_WAITING_REQUESTS: Final = 256
"""Requests a runner holds for one packaged engine beyond those it is serving.
The same figure as the supervisor's task channel, which held the excess before
the runner queued it itself. A request past it fails at once."""

WAITING_LIMIT_MESSAGE: Final = (
    "This model's engine package already has "
    f"{MAX_WAITING_REQUESTS} requests waiting. Retry shortly."
)
"""What a request past ``MAX_WAITING_REQUESTS`` is told."""

DEFAULT_CACHE_PRECISION: Final = "default"
"""Prompt-cache precision stated at load until a card carries one."""


def _host_parallel_streams_cap() -> int:
    """Optional host admission ceiling for packaged engine parallel streams."""
    raw = os.environ.get(MAX_PARALLEL_STREAMS_ENV, "").strip()
    if not raw:
        return MAX_PARALLEL_STREAMS
    try:
        parsed = int(raw)
    except ValueError:
        return MAX_PARALLEL_STREAMS
    if parsed < 1:
        return 1
    return min(parsed, MAX_PARALLEL_STREAMS)


def resolve_parallel_streams(
    descriptor: EnginePackageDescriptor | None,
    *,
    max_parallel_streams: int | None = None,
) -> int:
    """Resolve admitted ``parallel_streams`` for a packaged engine build.

    Protocol 1 / Schema 1 packages (``descriptor is None``) and Protocol 2
    packages that do not declare ``multi_stream`` with ``max_parallel_streams > 1``
    stay strictly at ``1``. Multi-stream Protocol 2 builds are bounded by their
    descriptor's ``max_parallel_streams``, any explicit/host cap, and ``256``.
    """
    host_cap = _host_parallel_streams_cap()
    effective_cap = (
        min(max(1, max_parallel_streams), host_cap)
        if max_parallel_streams is not None
        else host_cap
    )
    return negotiated_chat_parallel_streams(descriptor, max_limit=effective_cap)


def package_load_request(
    shard: ShardMetadata,
    context_token_limit: int | None,
    drafting: bool,
    *,
    descriptor: EnginePackageDescriptor | None = None,
    max_parallel_streams: int | None = None,
) -> tuple[ModelIdentity, LoadSettings]:
    """Return the model and the admitted settings for a placement's load.

    Args:
        shard: The placement's shard on this node; its card names the model.
        context_token_limit: The instance's stamped serving window, or ``None``
            when placement stamped none.
        drafting: Whether the installed build's signed manifest says it drafts.
            Whether drafting helps depends on the engine build, so the build's
            publisher states it and nothing else turns it on. With it on, the
            engine drafts with what the model's own files bring (a draft head,
            or copies from the prompt) and checks each drafted token.
        descriptor: Verified Schema 2 package descriptor, or ``None`` for
            Schema 1 / Protocol 1 builds.
        max_parallel_streams: Optional caller/instance upper bound on
            concurrent streams.

    Returns:
        The model's identity with its directory on this node, and the
        settings the engine must be launched with.
    """
    card = shard.model_card
    options_digest = verify_stamped_engine_options(
        shard.engine_options, shard.engine_options_digest
    )
    directory = build_model_path(
        ModelId(card.model_id),
        card.source_revision,
        card.artifact_bundle.root if card.artifact_bundle is not None else None,
    )
    return (
        ModelIdentity(
            model_id=str(card.model_id),
            source_revision=card.source_revision,
            directory=str(directory.resolve()),
        ),
        LoadSettings(
            context_tokens=serving_n_ctx(context_token_limit, logits_all=False),
            parallel_streams=resolve_parallel_streams(
                descriptor, max_parallel_streams=max_parallel_streams
            ),
            cache_precision=DEFAULT_CACHE_PRECISION,
            drafting=drafting,
            options=dict(shard.engine_options),
            options_digest=options_digest,
        ),
    )
