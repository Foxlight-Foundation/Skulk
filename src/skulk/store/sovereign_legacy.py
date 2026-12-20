"""Read-only execution metadata for pre-card Sovereign Hub captures."""

from __future__ import annotations

import asyncio
from pathlib import Path

from foxlight_card_compiler.canonical import canonical_card_bytes
from foxlight_card_compiler.domain import ArtifactBundleFile
from foxlight_card_compiler.snapshot import (
    Snapshot,
    compile_selection,
    observe_selection,
)
from foxlight_model_preservation.assurance import retain_card
from foxlight_model_preservation.cards import load_card
from foxlight_model_preservation.local_host.selection import (
    NOTICE,
    NOTICE_PATH,
    hub_recipe,
)
from foxlight_model_preservation.models import Manifest, PreservationError
from foxlight_model_preservation.signing import digest, strict_json
from foxlight_model_preservation.storage import directory, object_path, open_file


def project_owner_capture(store: Path, manifest: Manifest) -> Manifest:
    """Derive a local card from one exact selection, only after owner verification.

    The result is for admission in memory. It must never be signed, persisted
    as the original manifest, or treated as registry evidence. Placement
    independently rechecks the original signed capture and all file bytes.
    """
    member = manifest.members[0]
    if (
        len(manifest.members) != 1
        or member.retained_card is not None
        or member.format != "huggingface"
        or member.role != "base"
        or member.member_id != "base"
        or member.loader_root is not None
        or member.dependencies
        or member.intake.audience != "private"
        or manifest.workloads not in (("text-generation",), ("model",))
    ):
        raise PreservationError("explicit_admission_required")
    files = {item.path: item for item in member.files}
    notice = files.pop(NOTICE_PATH, None)
    if notice is None or notice.sha256 != digest(NOTICE) or notice.size != len(NOTICE):
        raise PreservationError("explicit_admission_required")
    recipe, _ = hub_recipe(
        member.origin_repository,
        member.origin_revision,
        {name: (item.size, item.sha256) for name, item in files.items()},
    )
    if member.artifact_identity != recipe.members[0].artifact_identity:
        raise PreservationError("selection_changed")
    snapshot = Snapshot(
        member.origin_repository,
        member.origin_revision,
        tuple(
            ArtifactBundleFile(
                path=name, size_bytes=item.size, object_id="sha256:" + item.sha256
            )
            for name, item in files.items()
        ),
        pipeline="text-generation"
        if manifest.workloads == ("text-generation",)
        else None,
    )
    selected = frozenset(files)
    tensors = {name for name in files if name.lower().endswith(".safetensors")}
    mlx: set[str] = set()
    with directory(store) as root:

        async def read(path: str, offset: int, length: int) -> bytes:
            # The shared compiler bounds each read and their aggregate. Its
            # tensor parser reads the eight-byte size then the JSON header.
            item = files[path]
            with open_file(root, object_path(item.sha256)) as source:
                source.seek(offset)
                data = source.read(length)
            if path in tensors and offset == 8:
                header = strict_json(data, maximum_bytes=length)
                metadata = (
                    header.get("__metadata__") if isinstance(header, dict) else None
                )
                if isinstance(metadata, dict) and metadata.get("format") == "mlx":
                    mlx.add(path)
            return data

        observation = asyncio.run(observe_selection(snapshot, selected, read))
    # Older copies lack Hub library tags. Require an explicit, consistent
    # MLX declaration in every shard. Never infer it from a repository name.
    if tensors:
        if mlx != tensors or any(p.lower().endswith(".gguf") for p in files):
            raise PreservationError("explicit_admission_required")
        observation.metadata["library_name"] = "mlx"
    card = load_card(canonical_card_bytes(compile_selection(observation, selected)))
    bundle = card.artifact.bundle
    if bundle is None or card.artifact.format not in {"mlx", "gguf"}:
        raise PreservationError("explicit_admission_required")
    projected = member.model_copy(
        update={
            "artifact_identity": bundle.bundle_id,
            "loader_root": bundle.root,
            "format": card.artifact.format,
            "retained_card": retain_card(card).model_dump(mode="json"),
        }
    )
    return manifest.model_copy(update={"members": (projected,)})
