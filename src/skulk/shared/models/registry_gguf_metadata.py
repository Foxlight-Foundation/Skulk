"""Strict wire contract for independently signed GGUF header metadata."""

import json
from datetime import datetime
from typing import Annotated, Final, Literal, cast, final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

GGUF_SCALAR_FIELDS: Final = frozenset(
    {
        "block_count",
        "embedding_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "full_attention_interval",
        "nextn_predict_layers",
        "ssm.conv_kernel",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.group_count",
        "ssm.time_step_rank",
    }
)


@final
class RegistryGgufHeaderMetadata(BaseModel):
    """
    Bounded facts read from one exact artifact's complete GGUF metadata area.

    The digest covers the file prefix through the last metadata value, including
    the GGUF preamble. It is evidence identity, not a full-artifact checksum.
    Consumers own architecture-specific interpretation and engine allocation.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    architecture: str = Field(min_length=1, max_length=128)
    scalars: dict[str, int] = Field(
        max_length=len(GGUF_SCALAR_FIELDS),
        description="Architecture-relative integer GGUF fields, without defaults.",
    )
    has_recurrent_layer_override: bool = Field(
        description="Whether an explicit attention.recurrent_layers field exists.",
    )
    metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metadata_bytes: int = Field(ge=24, le=2**63 - 1)
    """Size of the artifact's GGUF metadata area, recorded with its digest.

    Descriptive evidence only: Skulk never reads or allocates the header
    from this number. Large vocabularies put real headers well past 16 MiB,
    so the only bound is the integer range; a smaller cap would make whole
    model families unlistable.
    """

    @field_validator("scalars")
    @classmethod
    def validate_scalars(cls, values: dict[str, int]) -> dict[str, int]:
        """Keep only the bounded, unsigned integer vocabulary this version reads."""
        if not set(values).issubset(GGUF_SCALAR_FIELDS):
            raise ValueError("unknown GGUF scalar field")
        if any(value < 0 or value > 2**64 - 1 for value in values.values()):
            raise ValueError("GGUF scalar lies outside unsigned 64-bit range")
        return values


@final
class RegistryGgufArtifactMetadata(BaseModel):
    """Header evidence bound to one immutable repository file."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    repository: str = Field(min_length=3, max_length=512)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    selected_file: str = Field(min_length=1, max_length=4096)
    header: RegistryGgufHeaderMetadata


@final
class RegistryGgufMetadata(BaseModel):
    """One verified auxiliary target bound to its catalog and signed role version."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    schema_version: Literal[1, 2]
    snapshot_id: str = Field(min_length=1, max_length=120)
    target_version: int = Field(ge=1)
    generated_at: datetime
    artifacts: dict[
        Annotated[str, Field(pattern=r"^card_[a-z2-7]{52}$")],
        RegistryGgufArtifactMetadata,
    ]


GGUF_METADATA_CARD_ID_PATTERN: Final = r"^card_[a-z2-7]{52}$"


@final
class _RegistryGgufMetadataEnvelope(BaseModel):
    """The target's top-level binding fields, validated before any entry."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    schema_version: Literal[1, 2]
    snapshot_id: str = Field(min_length=1, max_length=120)
    target_version: int = Field(ge=1)
    generated_at: datetime


@final
class _RegistryGgufCardId(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    card_id: str = Field(pattern=GGUF_METADATA_CARD_ID_PATTERN)


def parse_registry_gguf_metadata(
    payload: bytes,
) -> tuple[RegistryGgufMetadata, tuple[str, ...]]:
    """Parse a signed header-facts target, keeping every entry this build reads.

    The target is auxiliary evidence: an entry this build cannot read costs
    only that card's header-derived geometry, never the catalog. The binding
    fields (schema, snapshot, signed version) still decide whether the file
    can be used at all, because without them no entry can be trusted to
    belong to the catalog it is paired with.

    Args:
        payload: The TUF-verified target bytes.

    Returns:
        The usable metadata and one reason per dropped entry.

    Raises:
        ValueError: When the payload is not a JSON object or its binding
            fields are invalid.
    """
    raw_object = cast(object, json.loads(payload))
    if not isinstance(raw_object, dict):
        raise ValueError("GGUF metadata target root must be a JSON object")
    raw = cast(dict[str, object], raw_object)
    raw_artifacts = raw.pop("artifacts", None)
    if not isinstance(raw_artifacts, dict):
        raise ValueError("GGUF metadata artifacts must be an object")
    # JSON mode keeps the wire rules: an ISO string is a datetime, but a
    # quoted number is never an integer.
    envelope = _RegistryGgufMetadataEnvelope.model_validate_json(json.dumps(raw))
    kept: dict[str, RegistryGgufArtifactMetadata] = {}
    dropped: list[str] = []
    for card_id, entry in cast(dict[object, object], raw_artifacts).items():
        try:
            _RegistryGgufCardId(card_id=cast(str, card_id))
            kept[cast(str, card_id)] = RegistryGgufArtifactMetadata.model_validate(
                entry, strict=True
            )
        except ValidationError as error:
            fields = ", ".join(
                ".".join(str(part) for part in item["loc"]) or "entry"
                for item in error.errors()
            )
            dropped.append(f"{card_id}: {fields}")
    metadata = RegistryGgufMetadata(
        schema_version=envelope.schema_version,
        snapshot_id=envelope.snapshot_id,
        target_version=envelope.target_version,
        generated_at=envelope.generated_at,
        artifacts=kept,
    )
    return metadata, tuple(dropped)
