"""Adapt a pinned Hub listing and Skulk's authenticated transport to Scout."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from urllib.parse import quote

from anyio import to_thread
from foxlight_card_compiler.compiler import PROJECTOR_GGUF
from foxlight_card_compiler.domain import ArtifactBundleFile
from foxlight_card_compiler.snapshot import (
    Snapshot,
    compile_selection,
    observe_selection,
)

from skulk.shared.models.model_cards import (
    CARD_GENERATOR_REVISION,
    ModelCard,
    card_requires_newer_skulk,
    gguf_shard_group,
    select_preferred_gguf,
    select_requested_gguf,
    with_owner_gguf_preference,
)

if TYPE_CHECKING:
    from huggingface_hub import ModelInfo

    from skulk.shared.types.common import ModelId


def _snapshot(model_id: ModelId, revision: str, info: ModelInfo) -> Snapshot:
    if info.sha != revision:
        raise ValueError("Hub response does not match the pinned revision")
    files: list[ArtifactBundleFile] = []
    for item in info.siblings or ():
        if item.size is None:
            raise ValueError("Incomplete Hub file metadata")
        identity = None
        if item.lfs is not None:
            identity = f"sha256:{item.lfs.sha256}"
        elif item.blob_id:
            identity = f"git-sha1:{item.blob_id}"
        files.append(
            ArtifactBundleFile(
                path=item.rfilename, size_bytes=item.size, object_id=identity
            )
        )
    base = info.card_data.base_model if info.card_data else None
    if isinstance(base, list):
        base = next(iter(base), None)
    return Snapshot(
        str(model_id),
        revision,
        tuple(files),
        pipeline=info.pipeline_tag,
        library=info.library_name,
        tags=tuple(info.tags or ()),
        base_model=base,
    )


def _selection(
    snapshot: Snapshot, requested: str | None
) -> tuple[str | None, frozenset[str]]:
    weights = [
        (f.path, f.size_bytes)
        for f in snapshot.files
        if f.path.endswith(".gguf") and not PROJECTOR_GGUF.search(f.path)
    ]
    selected = {
        f.path
        for f in snapshot.files
        if not f.path.lower().endswith((".gguf", ".bin", ".safetensors"))
    }
    if not weights:
        if requested is not None:
            raise ValueError(
                f"Requested GGUF file {requested!r}, but {snapshot.repository} has no GGUF weights"
            )
        selected.update(
            f.path for f in snapshot.files if f.path.endswith(".safetensors")
        )
        return None, frozenset(selected)
    entry = (
        select_requested_gguf(requested, weights)
        if requested is not None
        else select_preferred_gguf(weights)
    )
    selected.update(gguf_shard_group(entry, weights))
    selected.update(
        f.path
        for f in snapshot.files
        if f.path.endswith(".gguf") and PROJECTOR_GGUF.search(f.path)
    )
    return entry, frozenset(selected)


async def compile_hub_model(
    model_id: ModelId, revision: str, info: ModelInfo, gguf_file: str | None
) -> ModelCard:
    """Compile the chosen variant under local custom-card authority."""
    from skulk.download.download_utils import range_read

    snapshot = _snapshot(model_id, revision, info)
    entry, selected = _selection(snapshot, gguf_file)

    async def read(path: str, offset: int, count: int) -> bytes:
        return await range_read(
            model_id, revision, quote(path, safe="/"), offset, count
        )

    observation = await observe_selection(snapshot, selected, read)
    unidentified = all(item.object_id is None for item in snapshot.files)
    canonical = await to_thread.run_sync(
        lambda: compile_selection(
            observation,
            selected,
            allow_unidentified=unidentified,
            requested_entry=entry,
        )
    )
    if canonical.artifact.selected_file != entry:
        raise ValueError("Compiled card does not match the requested file")
    payload = dict(
        canonical.card,
        model_id=canonical.alias,
        source_repository=str(model_id),
        is_custom=True,
        generator_revision=CARD_GENERATOR_REVISION,
    )
    card = ModelCard.model_validate_json(json.dumps(payload))
    card.require_immutable_external_companions(context="Add Model")
    if reason := card_requires_newer_skulk(card):
        raise ValueError(reason)
    return with_owner_gguf_preference(card)
