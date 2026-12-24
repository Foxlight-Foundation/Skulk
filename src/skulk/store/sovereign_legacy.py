"""Read-only execution metadata for saved copies whose signed facts are too old."""

from __future__ import annotations

from collections.abc import Coroutine, Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

from foxlight_card_compiler.canonical import canonical_card_bytes
from foxlight_card_compiler.domain import ArtifactBundleFile, DiscoveryObservation
from foxlight_card_compiler.snapshot import (
    Snapshot,
    compile_selection,
    observe_selection,
)
from foxlight_model_preservation.assurance import load_retained_card, retain_card
from foxlight_model_preservation.cards import (
    ModelCardEnvelope,
    card_identity,
    identity_json,
    load_card,
)
from foxlight_model_preservation.local_host.selection import (
    NOTICE,
    NOTICE_PATH,
    hub_recipe,
)
from foxlight_model_preservation.models import (
    FileIdentity,
    Manifest,
    ManifestMember,
    PreservationError,
)
from foxlight_model_preservation.signing import digest, strict_json
from foxlight_model_preservation.storage import directory, object_path, open_file
from pydantic import JsonValue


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
    card, mlx = _compile(store, manifest, member, files, {})
    bundle = card.artifact.bundle
    tensors = {
        item.path
        for item in (bundle.files if bundle else ())
        if item.path.lower().endswith(".safetensors")
    }
    # Older copies lack Hub library tags. Call a copy MLX only when every shard
    # says so. Never infer it from a repository name. Ordinary tensors are fine
    # as they are, once the compiler knows an engine that reads them.
    allowed = {
        "mlx": bool(tensors) and tensors <= mlx,
        "gguf": not any(p.lower().endswith(".safetensors") for p in files),
        "safetensors": tensors.isdisjoint(mlx) and bool(_engines(card)),
    }.get(card.artifact.format, False)
    if bundle is None or not allowed:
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


def lacks_engines(member: ManifestMember) -> bool:
    """Say whether :func:`project_missing_engines` could help this member.

    Reads only the card the copy carries, so a caller can skip dearer checks
    for the ordinary copies that already name an engine.
    """
    return _card_without_engines(member) is not None


def _card_without_engines(member: ManifestMember) -> ModelCardEnvelope | None:
    """Return the owner's own signed card when it names no engine at all."""
    if (
        member.retained_card is None
        or member.role != "base"
        or member.dependencies
        or member.intake.audience != "private"
    ):
        return None
    try:
        retained = load_retained_card(identity_json(member.retained_card))
    except (ValueError, TypeError, LookupError, RecursionError):
        return None
    card = retained.envelope
    if (
        retained.registry_proof is not None
        or card.artifact.bundle is None
        or _engines(card)
        or member.artifact_identity != card.artifact.bundle.bundle_id
    ):
        return None
    return card


def project_missing_engines(store: Path, manifest: Manifest) -> Manifest | None:
    """Fill in the engines of a copy that was saved before its model was known.

    A card compiler that did not know a model signed an empty engine list into
    the copy, so no machine can ever run it. Compile the same files again with
    this build's compiler and take only the engine list from the result, with
    the MLX format that goes with it. Every other signed statement stays as it
    is. Return ``None`` when the owner's own card already names an engine, when
    registry evidence came with it, or when the new card disagrees about the
    files, the task or repository code.

    The result is for admission in memory, as in :func:`project_owner_capture`.
    Its card differs from the signed one, so the owner approves it separately.
    """
    member = manifest.members[0]
    signed = _card_without_engines(member) if len(manifest.members) == 1 else None
    if signed is None or (bundle := signed.artifact.bundle) is None:
        return None
    files = {item.path: item for item in member.files if item.path != NOTICE_PATH}
    # The signed card may name a small file by its Hub Git ID. The bundle's own
    # identity covers those IDs, so compile from the same ones.
    named = {item.path: item.object_id for item in bundle.files if item.object_id}
    compiled, _ = _compile(store, manifest, member, files, named)
    engines = _engines(compiled)
    found = compiled.artifact.bundle
    if (
        not engines
        or found is None
        or (found.bundle_id, found.root) != (bundle.bundle_id, bundle.root)
        or (signed.artifact.format, compiled.artifact.format)
        not in {("mlx", "mlx"), ("gguf", "gguf"), ("safetensors", "mlx")}
        or any(
            compiled.card.get(fact) != signed.card.get(fact)
            for fact in ("tasks", "trust_remote_code")
        )
    ):
        return None
    placement = signed.card.get("placement")
    document = signed.model_dump(mode="json", exclude={"card_id"})
    document["card"] = signed.card | {
        "placement": (placement if isinstance(placement, dict) else {})
        | {"compatible_backends": engines}
    }
    # An unknown model's tensors were signed as plain safetensors.
    document["artifact"] = signed.artifact.model_dump(mode="json") | {
        "format": compiled.artifact.format
    }
    document["card_id"] = card_identity(document)
    card = retain_card(ModelCardEnvelope.model_validate_json(identity_json(document)))
    projected = member.model_copy(
        update={
            "format": compiled.artifact.format,
            "retained_card": card.model_dump(mode="json"),
        }
    )
    return manifest.model_copy(update={"members": (projected,)})


def _finish[Result](work: Coroutine[object, object, Result]) -> Result:
    """Run a coroutine whose reads never wait, with or without an event loop.

    The compiler only awaits the reader it is given, and a saved copy is read
    directly, so the work completes in one step. Callers may already be inside
    an event loop, where ``asyncio.run`` is refused.
    """
    try:
        work.send(None)
    except StopIteration as done:
        return cast("Result", done.value)
    finally:
        work.close()
    raise RuntimeError("the card compiler waited for something else")


def _engines(card: ModelCardEnvelope) -> JsonValue:
    """Return the engine list a card carries, empty or absent alike as falsy."""
    placement = card.card.get("placement")
    return placement.get("compatible_backends") if isinstance(placement, dict) else None


type _Headers = Mapping[str, Mapping[str, Mapping[str, JsonValue]]]
"""Per tensor file: tensor name to its type and shape."""


def _layouts(headers: _Headers, names: set[str]) -> list[str]:
    """Return the type and shape of every tensor in these files, in one order."""
    return sorted(
        f"{tensor['dtype']} {tensor['shape']}"
        for name in names
        for tensor in headers[name].values()
    )


def _second_copy(observation: DiscoveryObservation) -> set[str]:
    """Name the file that repeats weights an index already lists in parts.

    Mistral publishes the same weights twice: in numbered parts with an index,
    which every engine here loads, and as ``consolidated.safetensors`` for its
    own tools. The second file is left out only when the index accounts for
    every other tensor file, those files hold exactly the tensors it names, and
    both sets agree on the type and shape of every tensor. Anything else stays
    an ambiguous selection, which the compiler refuses.
    """
    second = "consolidated.safetensors"
    read = cast(
        "Mapping[str, Mapping[str, object]]", observation.metadata["artifact_headers"]
    )
    headers = {
        name: cast("Mapping[str, Mapping[str, JsonValue]]", header["tensors"])
        for name, header in read.items()
        if header.get("kind") == "safetensors"
    }
    parts = set(headers) - {second}
    documents = cast(
        "Mapping[str, Mapping[str, JsonValue]]",
        observation.metadata["bundle_documents"],
    )
    weights = documents.get("model.safetensors.index.json", {}).get("weight_map")
    if (
        second not in headers
        or not parts
        or not isinstance(weights, dict)
        or {(tensor, name) for name in parts for tensor in headers[name]}
        != set(weights.items())
        or _layouts(headers, parts) != _layouts(headers, {second})
    ):
        return set()
    return {second}


def _compile(
    store: Path,
    manifest: Manifest,
    member: ManifestMember,
    files: dict[str, FileIdentity],
    object_ids: dict[str, str],
) -> tuple[ModelCardEnvelope, set[str]]:
    """Compile a card from a copy's own files.

    Also name the tensor files that declare themselves to be in MLX format.
    """
    snapshot = Snapshot(
        member.origin_repository,
        member.origin_revision,
        tuple(
            ArtifactBundleFile(
                path=name,
                size_bytes=item.size,
                object_id=object_ids.get(name, "sha256:" + item.sha256),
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

        observation = _finish(observe_selection(snapshot, selected, read))
        if repeated := _second_copy(observation):
            selected -= repeated
            tensors -= repeated
            snapshot = replace(
                snapshot,
                files=tuple(f for f in snapshot.files if f.path not in repeated),
            )
            observation = _finish(observe_selection(snapshot, selected, read))
    if tensors and tensors <= mlx:
        observation.metadata["library_name"] = "mlx"
    card = load_card(canonical_card_bytes(compile_selection(observation, selected)))
    return card, mlx
