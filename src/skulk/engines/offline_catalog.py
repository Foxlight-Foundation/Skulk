"""Bind offline placement to a catalog target and an independent file selection.

The digest must come from the host's trusted target metadata. A fixture may
supply an out-of-band digest for a simulated catalog. This module does not
refresh TUF or accept evidence on a placement command.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TypedDict, cast, final

from pydantic import JsonValue

from skulk.engines.artifact_facts import (
    ArtifactBinding,
    ArtifactEvidence,
    ArtifactSelection,
    read_artifact_facts,
)
from skulk.shared.models.model_cards import (
    ModelCard,
    authorized_model_card_digest,
    registry_model_cards,
    same_authorized_model_card,
)
from skulk.shared.models.registry import RegistryCatalog


class _Target(TypedDict):
    card_metadata: dict[str, dict[str, JsonValue]]


def _unique(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("ambiguous catalog target")
    return data


@final
@dataclass(frozen=True)
class AuthorizedArtifact:
    """Card approval and optional evidence have independent lifetimes."""

    card_sha256: str
    selection_sha256: str | None
    evidence: ArtifactEvidence


def _binding(card: ModelCard, selection: ArtifactSelection) -> ArtifactBinding:
    bundle = card.artifact_bundle
    if (
        not card.registry_card_id
        or selection.repository != str(card.artifact_repository)
        or selection.revision != card.source_revision
        or selection.root != (bundle.root if bundle else None)
        or selection.selected_file != card.gguf_file
    ):
        raise ValueError("selection_source_changed")
    if bundle is not None:
        selected = {item.path: item for item in selection.files}
        if len(selected) != len(bundle.files) or any(
            (obj := selected.get(item.path)) is None
            or item.size_bytes != obj.size_bytes
            or (item.object_id is not None and item.object_id != obj.object_id)
            for item in bundle.files
        ):
            raise ValueError("selection_bundle_changed")
    return ArtifactBinding.from_selection(
        selection,
        card_id=card.registry_card_id,
        bundle_id=bundle.bundle_id if bundle else None,
    )


@final
class CatalogSnapshot:
    """A complete pinned target. Preserve the existing host's card projection."""

    def __init__(self, document: bytes, *, expected_sha256: str) -> None:
        if hashlib.sha256(document).hexdigest() != expected_sha256:
            raise ValueError("catalog_digest_mismatch")
        catalog = RegistryCatalog.model_validate_json(document)
        target = cast(_Target, json.loads(document, object_pairs_hook=_unique))
        if len({card.card_id for card in catalog.cards}) != len(catalog.cards):
            raise ValueError("duplicate catalog card ID")
        self._cards: dict[str, ModelCard] = {}
        self._summaries: dict[str, JsonValue] = {}
        for card in registry_model_cards(catalog):
            key = card.registry_card_id
            assert key is not None
            self._cards[key] = card
            self._summaries[key] = target["card_metadata"][key].get("artifact_facts")

    def card(self, card_id: str) -> ModelCard:
        """Return a detached copy for a request, never the authorization source."""
        return self._cards[card_id].model_copy(deep=True)

    def authorize(
        self, card: ModelCard, selection: ArtifactSelection | None
    ) -> AuthorizedArtifact:
        """Use only the local target's summary for the exact authorized card."""
        key = card.registry_card_id
        if not key or key not in self._cards:
            raise ValueError("card_unauthorized")
        authorized = self._cards[key]
        if not same_authorized_model_card(card, authorized):
            raise ValueError("card_unauthorized")
        binding = _binding(authorized, selection) if selection else None
        evidence = read_artifact_facts(
            self._summaries[key],
            expected=binding,
            artifact_format=authorized.registry_artifact_format,
        )
        return AuthorizedArtifact(
            authorized_model_card_digest(authorized),
            binding.selection_sha256 if binding else None,
            evidence,
        )
