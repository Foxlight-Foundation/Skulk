"""Signed whole-file memory bounds for a single, fixed unified-memory load.

One exact inventory, context and options digest per profile. No remote code,
model-specific formulas or guessed savings. Packages without a matching profile
remain on the ordinary full-weight path.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import Field, ValidationError

from skulk.utils.pydantic_ext import FrozenModel

if TYPE_CHECKING:
    from skulk.engines.descriptor import EnginePackageDescriptor
    from skulk.shared.models.model_cards import ModelCard

# The existing open host inventory is readable by clients whose strictly
# decoded placement settings predate FileReservation.
RESERVATION_READER: Final = "host:whole-file-v1"


def reservations_enabled() -> bool:
    """Return whether this process permits disk-backed package reservations."""
    return os.environ.get("SKULK_DISABLE_FILE_RESERVATIONS") != "1"


RESIDENCY_EXTENSION: Final = "foxlight.whole_file_v1"
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
PositiveBytes = Annotated[int, Field(gt=0, le=(1 << 60))]


def reservation_reader_classes() -> frozenset[str]:
    """Advertise support for reading reservations independently of compute."""
    return frozenset({RESERVATION_READER}) if reservations_enabled() else frozenset()


class FileProfile(FrozenModel):
    """Publisher's complete limits for one immutable chat configuration."""

    mode: Literal["unified_disk_rows"]
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    inventory: Digest
    """Digest of the complete ordered file selection including tokenizer assets."""
    weight: Digest
    """SHA-256 of the one file read on demand."""
    resident: Digest
    """SHA-256 of the other weight file, charged in full."""
    options: Digest
    """Canonical digest of the exact effective package options."""
    context: int = Field(gt=0, le=1 << 24)
    load: PositiveBytes
    """Upper bound in bytes through conversion and load."""
    steady: PositiveBytes
    """Upper bound in bytes while serving at the admitted context."""
    scratch: PositiveBytes
    """Free temporary disk bytes required before any conversion."""

    def covers(self, pool: str | None, load: int | None, steady: int | None) -> bool:
        """Require a known positive host estimate within both signed bounds."""
        return (
            pool == "host"
            and load is not None
            and 0 < load <= self.load
            and steady is not None
            and 0 < steady <= self.steady
        )


class FileReservation(FrozenModel):
    """Placement evidence derived from a specific package and card."""

    build: Digest
    backend: str = Field(min_length=1, max_length=96)
    profile: FileProfile
    eligible: PositiveBytes
    """Bytes already included in storage that the engine reads on demand."""


def inventory_digest(card: ModelCard) -> str:
    """Bind the ordered selection independently of an asserted bundle ID."""
    bundle = card.artifact_bundle
    if bundle is None:
        return ""
    rows = sorted((item.path, item.size_bytes, item.object_id) for item in bundle.files)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def file_reservation(
    descriptor: EnginePackageDescriptor | None,
    card: ModelCard,
    *,
    backend: str,
    build: str,
    context: int | None,
    options: str | None,
) -> FileReservation | None:
    """Resolve an opt-in whole-file bound or conservatively decline the saving."""
    if descriptor is None or not backend.endswith("-metal"):
        return None
    raw = descriptor.extensions.get(RESIDENCY_EXTENSION)
    bundle = card.artifact_bundle
    chat = descriptor.operations.get("chat")
    if (
        raw is None
        or bundle is None
        or bundle.root is not None
        or card.registry_card_id is None
        or card.registry_artifact_format not in descriptor.artifact_formats
        or chat is None
        or chat.max_parallel_streams != 1
        or "TextGeneration" not in card.tasks
        or bundle.download_size < card.storage_size.in_bytes
        or not bundle.files
        or len(bundle.files) > 256
        or any(not item.object_id or item.size_bytes <= 0 for item in bundle.files)
        or len({item.object_id for item in bundle.files}) != len(bundle.files)
    ):
        return None
    try:
        profile = FileProfile.model_validate(raw)
        if (
            profile.context != context
            or profile.options != options
            or profile.revision != card.source_revision
            or profile.inventory != inventory_digest(card)
        ):
            return None
        (weight,) = (
            item
            for item in bundle.files
            if item.object_id == "sha256:" + profile.weight
        )
        (resident,) = (
            item
            for item in bundle.files
            if item.object_id == "sha256:" + profile.resident
        )
        if (
            weight == resident
            or weight.size_bytes + resident.size_bytes != card.storage_size.in_bytes
        ):
            return None
        return FileReservation(
            build=build, backend=backend, profile=profile, eligible=weight.size_bytes
        )
    except (ValidationError, ValueError):
        return None
