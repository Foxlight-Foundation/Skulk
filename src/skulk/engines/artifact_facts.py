"""Offline reader for optional artifact facts from a verified catalog.

The caller supplies the independently established identity of the inputs the
loader selected. No catalog refresh, file access or model-card mutation occurs.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self, final

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

_MAX_SUMMARY_BYTES: Final = 8192
_INTEGER_FIELDS: Final = frozenset(
    {
        "hidden_size",
        "layers",
        "attention_heads",
        "kv_heads",
        "bits",
        "group_size",
        "gate_rows",
        "gate_cols",
        "experts",
        "gate_bits",
        "gate_group_size",
    }
)
_TEXT_FIELDS: Final = frozenset(
    {"format", "container", "architecture", "model_type", "scheme", "gate_dtype"}
)
_BOOLEAN_FIELDS: Final = frozenset({"tie_word_embeddings"})
_COMPONENTS: Final = frozenset({"config", "tokenizer"})
_TOKEN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

type FactValue = int | str | bool


def validate_fact(field: str, value: FactValue) -> None:
    """Reject unknown fields and values outside the shared v1 predicate domains.

    Gate dimensions refer to the physical layer-zero MLP router weight. Text
    tokens are case-sensitive. Only the root config.json model_type is the
    model_type fact. Never infer it from architecture or a nested text config.
    A missing fact has no entry in the mapping.
    """
    if field in _INTEGER_FIELDS:
        if type(value) is not int or not 1 <= value <= 2**31 - 1:
            raise ValueError(f"invalid integer for {field}")
    elif field in _BOOLEAN_FIELDS:
        if type(value) is not bool:
            raise ValueError(f"invalid boolean for {field}")
    elif field in _TEXT_FIELDS:
        if not isinstance(value, str) or not _TOKEN.fullmatch(value):
            raise ValueError(f"invalid token for {field}")
    elif field in _COMPONENTS:
        if value not in ("present", "absent"):
            raise ValueError(f"invalid component status for {field}")
    else:
        raise ValueError("unknown artifact fact")


def _relative_path(value: str) -> str:
    if (
        not unicodedata.is_normalized("NFC", value)
        or "\\" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(unicodedata.category(char) in {"Cc", "Cs"} for char in value)
    ):
        raise ValueError("expected a canonical repository-relative NFC path")
    return value


_Path = Annotated[
    str, Field(min_length=1, max_length=4096), AfterValidator(_relative_path)
]
_Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
_Repository = Annotated[
    str,
    Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", max_length=512),
    AfterValidator(_relative_path),
]
_Version = Annotated[int, Field(ge=1, le=1)]


class _Wire(BaseModel):
    """Immutable registry evidence with exact field names and scalar types."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


@final
class _SelectedFile(_Wire):
    """Exact source object identity in a complete loader selection."""

    path: _Path = Field(description="Repository-relative path for the selected object.")
    size_bytes: int = Field(
        ge=0, le=2**53 - 1, description="Exact file length in bytes before loading."
    )
    object_id: str = Field(
        pattern=r"^(sha256:[0-9a-f]{64}|git-sha1:[0-9a-f]{40})$",
        description="SHA-256 of file bytes or Git blob object ID, including its algorithm prefix.",
    )


class _Source(_Wire):
    """Shared repository identity, preserving explicit null selectors."""

    repository: _Repository = Field(
        description="Repository recorded by the authenticated card."
    )
    revision: _Revision = Field(
        description="Immutable source commit selected by the card."
    )
    root: _Path | None = Field(
        description="Optional repository subdirectory containing the bundle."
    )
    selected_file: _Path | None = Field(
        description="Explicit single-file selector, or null for a directory selection."
    )


@final
class ArtifactSelection(_Source):
    """Verified loader inventory including the selected index and ancillary files."""

    index_file: _Path | None = Field(
        description="Repository-relative path to the selected shard index, if present."
    )
    files: tuple[_SelectedFile, ...] = Field(
        min_length=1,
        description="Complete inventory including companions and configuration files.",
    )

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        """Require unique paths under the loader root and both selectors in scope."""
        paths = {item.path for item in self.files}
        if len(paths) != len(self.files):
            raise ValueError("duplicate file in selection")
        if self.root is not None and any(
            not path.startswith(self.root + "/") for path in paths
        ):
            raise ValueError("file outside loader root")
        for selector in (self.selected_file, self.index_file):
            if selector is not None and selector not in paths:
                raise ValueError("selection omits a named file")
        return self

    def selection_sha256(self) -> str:
        """Digest the v1 selection with UTF-8 paths sorted by their exact bytes."""
        ordered = tuple(sorted(self.files, key=lambda item: item.path.encode("utf-8")))
        document = self.model_copy(update={"files": ordered}).model_dump(mode="json")
        return hashlib.sha256(
            b"foxlight-selection-v1\n" + _canonical_utf8(document)
        ).hexdigest()


def _canonical_utf8(value: object) -> bytes:
    # Engine package JSON escapes non-ASCII characters. The registry hashes
    # the UTF-8 bytes of the original NFC paths instead.
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


@final
class ArtifactBinding(_Source):
    """Trusted card identity and independently resolved selection for comparison."""

    card_id: str = Field(
        pattern=r"^card_[a-z2-7]{52}$",
        description="Canonical identifier of the authorized card.",
    )
    bundle_id: Annotated[str, Field(pattern=r"^bundle_[a-z2-7]{52}$")] | None = Field(
        description="Bound artifact bundle identifier, or null for an unbundled selection."
    )
    selection_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the normalized selection, independent of file enumeration order.",
    )

    @classmethod
    def from_selection(
        cls, selection: ArtifactSelection, *, card_id: str, bundle_id: str | None
    ) -> Self:
        """Bind a verified selection to its authorized card and optional bundle."""
        return cls(
            card_id=card_id,
            bundle_id=bundle_id,
            repository=selection.repository,
            revision=selection.revision,
            root=selection.root,
            selected_file=selection.selected_file,
            selection_sha256=selection.selection_sha256(),
        )


@final
class _Summary(_Wire):
    """Bounded artifact_facts object inside signed per-card metadata."""

    schema_version: _Version = Field(description="Artifact facts wire version.")
    extractor_version: _Version = Field(
        description="Version of the registry extraction rules."
    )
    binding: ArtifactBinding = Field(
        description="Identity and selection proven by this observation."
    )
    complete_components: tuple[Literal["config", "tokenizer"], ...] = Field(
        max_length=2,
        description="Component inventories that can establish absence as well as presence.",
    )
    facts: dict[str, FactValue] = Field(
        max_length=len(_INTEGER_FIELDS | _TEXT_FIELDS | _BOOLEAN_FIELDS | _COMPONENTS),
        description="Verified technical properties. Omitted keys remain unknown.",
    )

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        """Only a complete component inventory can prove absence."""
        if len(set(self.complete_components)) != len(self.complete_components):
            raise ValueError("duplicate component scope")
        for field, value in self.facts.items():
            validate_fact(field, value)
            if (
                field in _COMPONENTS
                and value == "absent"
                and field not in self.complete_components
            ):
                raise ValueError("component absence without complete evidence")
        return self


@final
@dataclass(frozen=True)
class ArtifactEvidence:
    """An immutable projection or an empty projection with a diagnostic.

    The evidence digest covers the full summary, including the binding,
    extractor version and coverage. It does not authorize a card or a load.
    """

    facts: Mapping[str, FactValue]
    evidence_sha256: str | None
    reason_code: Literal["facts_missing", "facts_invalid", "facts_unbound"] | None


def read_artifact_facts(
    record: JsonValue,
    *,
    expected: ArtifactBinding | None,
    artifact_format: str | None = None,
) -> ArtifactEvidence:
    """Read one optional summary from a verified catalog for offline evaluation.

    Supply the independently verified binding, or None for an ambiguous
    selection. When available, pass the signed envelope's artifact format
    separately. A conflicting optional record cannot contribute a match or
    exclusion. The digest covers the summary as supplied before projection.
    """
    if record is None:
        return ArtifactEvidence(MappingProxyType({}), None, "facts_missing")
    try:
        encoded = _canonical_utf8(record)
        if len(encoded) > _MAX_SUMMARY_BYTES:
            return ArtifactEvidence(MappingProxyType({}), None, "facts_invalid")
        summary = _Summary.model_validate_json(encoded)
        if artifact_format is not None:
            validate_fact("format", artifact_format)
    except (ValueError, RecursionError):
        return ArtifactEvidence(MappingProxyType({}), None, "facts_invalid")
    if summary.binding != expected:
        return ArtifactEvidence(MappingProxyType({}), None, "facts_unbound")
    facts = summary.facts
    if artifact_format is not None:
        if facts.get("format", artifact_format) != artifact_format:
            return ArtifactEvidence(MappingProxyType({}), None, "facts_unbound")
        facts = {**facts, "format": artifact_format}
    return ArtifactEvidence(
        MappingProxyType(facts), hashlib.sha256(encoded).hexdigest(), None
    )
