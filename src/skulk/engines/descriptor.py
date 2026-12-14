"""Signed bounded capability and options descriptor for Manifest Schema 2 packages.

Manifest Schema 2 pairs a signed ``manifest.json`` with a signed, size-bounded
``descriptor.json`` pinned by exact byte size and SHA-256 inside the manifest's
canonical claims. Keeping rich implementation metadata in a separate pinned
file keeps ``index-v1.json`` small and wire-unchanged while letting a host read
operations, broad format/architecture/encoding rules, declarative package
options, and optional ``inspect`` / ``prepare`` capabilities from disk without
starting an adapter process.

Broad compatibility is structural here: a descriptor states reusable
implementation facts (artifact formats, model architectures, weight encodings,
required checkpoint components, and technical runtime requirements) and has no
field for repository or model-ID allowlists.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal, Self, cast, final

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    model_validator,
)

from skulk.extensions.runtime_artifacts import canonical_json
from skulk.provisioning.engine_packages import (
    MAX_ENGINE_DESCRIPTOR_BYTES,
    EnginePackageClaims,
    EnginePackageRefusedError,
)

SCHEMAS_DIR: Final = Path(__file__).resolve().parent / "schemas"
"""Frozen JSON Schema documents for Manifest Schema 2 and Descriptor Schema 2."""

MAX_OPTIONS_SCHEMA_BYTES: Final = 16 * 1024
"""Largest canonical JSON representation of ``options_schema`` (16 KiB)."""

MAX_OPTIONS_VALUE_BYTES: Final = 16 * 1024
"""Largest canonical JSON representation of ``option_defaults`` or resolved options."""

MAX_OPTIONS_DEPTH: Final = 4
"""Deepest container nesting permitted in ``options_schema`` and option values."""

MAX_EXTENSIONS_BYTES: Final = 16 * 1024
"""Largest canonical JSON representation of a namespaced ``extensions`` map."""

MAX_OPTION_PROPERTIES: Final = 64
"""Most properties one ``object`` node in ``options_schema`` may declare."""

MAX_OPTION_ENUM_VALUES: Final = 64
"""Most values one ``enum`` constraint in ``options_schema`` may list."""

MAX_OPTION_ARRAY_ITEMS: Final = 256
"""Most items one ``array`` option value may hold."""

NAMESPACED_EXTENSION_KEY_PATTERN: Final = r"^[a-z0-9_]+\.[a-z0-9_.-]+$"
"""Namespaced extension keys: ``<namespace>.<name>``."""

FEATURE_NAME_PATTERN: Final = r"^[a-z0-9_]+(?:\.[a-z0-9_.-]+)?$"
"""Built-in feature identifier or namespaced extension feature."""

OPERATION_NAME_PATTERN: Final = r"^[a-z0-9_]+(?:\.[a-z0-9_.-]+)?$"
"""Operation identifier, such as ``chat`` or a namespaced operation."""

V1_CHAT_OPERATION_FEATURES: Final[frozenset[str]] = frozenset(
    {"text", "usage", "reasoning"}
)
"""Standard feature vocabulary for the ``chat`` operation at interface version 1."""

CHAT_OPERATION_FEATURES: Final[frozenset[str]] = frozenset(
    {
        "text",
        "usage",
        "reasoning",
        "tools",
        "images",
        "logprobs",
        "multi_stream",
    }
)
"""Standard feature vocabulary for the ``chat`` operation at interface version 2."""

IMPLEMENTED_CHAT_OPERATION_FEATURES: Final[frozenset[str]] = CHAT_OPERATION_FEATURES
"""Chat features implemented by the host engine-package runner at interface version 2."""

_OPTION_PROPERTY_NAME: Final = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_PRIMITIVE_OPTION_TYPES: Final[frozenset[str]] = frozenset(
    {"boolean", "integer", "number", "string"}
)
_ALL_OPTION_TYPES: Final[frozenset[str]] = _PRIMITIVE_OPTION_TYPES | {
    "object",
    "array",
}
_ALLOWED_SCHEMA_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "enum",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "default",
        "description",
        "title",
    }
)


def _reject_repo_identifier(value: str) -> str:
    """Forbid repository paths (``org/model``) and single-card pins (``unknown:id``)."""
    if "/" in value or ":" in value:
        raise ValueError(
            "architectures must name reusable model architectures, never repository or model IDs"
        )
    return value


OperationName = Annotated[
    str, Field(min_length=1, max_length=64, pattern=OPERATION_NAME_PATTERN)
]
FeatureName = Annotated[
    str, Field(min_length=1, max_length=96, pattern=FEATURE_NAME_PATTERN)
]
ExtensionKey = Annotated[
    str, Field(min_length=3, max_length=128, pattern=NAMESPACED_EXTENSION_KEY_PATTERN)
]
ArtifactFormatName = Annotated[
    str, Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_.-]*$")
]
ArchitectureName = Annotated[
    str,
    Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"),
    AfterValidator(_reject_repo_identifier),
]
EncodingName = Annotated[
    str, Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_.-]*$")
]
StructuralTag = Annotated[
    str, Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_.-]*$")
]
ComponentName = Annotated[
    str, Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_.-]*$")
]
InstructionSetName = Annotated[
    str, Field(min_length=1, max_length=32, pattern=r"^[a-z0-9][a-z0-9_.-]*$")
]


def _distinct(values: tuple[str, ...], field_name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not repeat values")


def _distinct_ci(values: tuple[str, ...], field_name: str) -> None:
    lowered = [value.lower() for value in values]
    if len(set(lowered)) != len(lowered):
        raise ValueError(f"{field_name} must not repeat values")


def _check_extensions_size(extensions: Mapping[str, JsonValue]) -> None:
    if len(canonical_json(dict(extensions))) > MAX_EXTENSIONS_BYTES:
        raise ValueError(f"extensions exceed {MAX_EXTENSIONS_BYTES} canonical bytes")


def _contains_url_scheme(text: str) -> bool:
    lowered = text.lower()
    return "http://" in lowered or "https://" in lowered


def _value_depth(value: JsonValue, *, _raw_guard: int = 0) -> int:
    """Container nesting depth of an option JSON value (scalars=0, flat dict/list=1)."""
    if _raw_guard > MAX_OPTIONS_DEPTH + 4:
        return _raw_guard
    if isinstance(value, dict):
        if not value:
            return 1
        return 1 + max(
            _value_depth(child, _raw_guard=_raw_guard + 1) for child in value.values()
        )
    if isinstance(value, list):
        if not value:
            return 1
        return 1 + max(
            _value_depth(child, _raw_guard=_raw_guard + 1) for child in value
        )
    return 0


def _is_int(value: JsonValue) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: JsonValue) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_value_against_node(
    node: Mapping[str, JsonValue],
    value: JsonValue,
    path: str,
    *,
    allow_missing_required: bool,
) -> JsonValue:
    """Validate one option value against a pre-validated declarative schema node."""
    kind = node["type"]
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"{path} must be a boolean")
    elif kind == "integer":
        if not _is_int(value):
            raise ValueError(f"{path} must be an integer")
        assert isinstance(value, int)
        minimum = node.get("minimum")
        maximum = node.get("maximum")
        if _is_int(minimum) and isinstance(minimum, int) and value < minimum:
            raise ValueError(f"{path} must be >= {minimum}")
        if _is_int(maximum) and isinstance(maximum, int) and value > maximum:
            raise ValueError(f"{path} must be <= {maximum}")
    elif kind == "number":
        if not _is_number(value):
            raise ValueError(f"{path} must be a finite number")
        assert isinstance(value, (int, float))
        minimum = node.get("minimum")
        maximum = node.get("maximum")
        if (
            _is_number(minimum)
            and isinstance(minimum, (int, float))
            and value < minimum
        ):
            raise ValueError(f"{path} must be >= {minimum}")
        if (
            _is_number(maximum)
            and isinstance(maximum, (int, float))
            and value > maximum
        ):
            raise ValueError(f"{path} must be <= {maximum}")
    elif kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path} must be a string")
        min_length = node.get("minLength")
        max_length = node.get("maxLength")
        if (
            _is_int(min_length)
            and isinstance(min_length, int)
            and len(value) < min_length
        ):
            raise ValueError(f"{path} length must be >= {min_length}")
        if (
            _is_int(max_length)
            and isinstance(max_length, int)
            and len(value) > max_length
        ):
            raise ValueError(f"{path} length must be <= {max_length}")
    elif kind == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} must be an array")
        if len(value) > MAX_OPTION_ARRAY_ITEMS:
            raise ValueError(f"{path} exceeds {MAX_OPTION_ARRAY_ITEMS} items")
        min_items = node.get("minItems")
        max_items = node.get("maxItems")
        if _is_int(min_items) and isinstance(min_items, int) and len(value) < min_items:
            raise ValueError(f"{path} must have at least {min_items} items")
        if _is_int(max_items) and isinstance(max_items, int) and len(value) > max_items:
            raise ValueError(f"{path} must have at most {max_items} items")
        item_schema = node["items"]
        assert isinstance(item_schema, dict)
        validated_items: list[JsonValue] = [
            _validate_value_against_node(
                item_schema,
                item,
                f"{path}[{index}]",
                allow_missing_required=allow_missing_required,
            )
            for index, item in enumerate(value)
        ]
        value = validated_items
    elif kind == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")
        properties = node.get("properties", {})
        assert isinstance(properties, dict)
        unknown = sorted(set(value) - set(properties))
        if unknown:
            raise ValueError(f"{path} contains unknown option {unknown[0]!r}")
        if not allow_missing_required:
            required = node.get("required", [])
            assert isinstance(required, list)
            for req in required:
                assert isinstance(req, str)
                if req not in value:
                    raise ValueError(f"{path} is missing required option {req!r}")
        validated_object: dict[str, JsonValue] = {}
        for key, child in value.items():
            prop_schema = properties[key]
            assert isinstance(prop_schema, dict)
            validated_object[key] = _validate_value_against_node(
                prop_schema,
                child,
                f"{path}.{key}",
                allow_missing_required=allow_missing_required,
            )
        value = validated_object

    allowed = node.get("enum")
    if isinstance(allowed, list) and not any(
        type(candidate) is type(value) and candidate == value
        if isinstance(value, bool) or isinstance(candidate, bool)
        else candidate == value
        for candidate in allowed
    ):
        raise ValueError(f"{path} is not one of the allowed enum values")
    return value


def _validate_schema_node(
    node: Mapping[str, JsonValue],
    path: str,
    *,
    container_depth: int,
    inside_array_items: bool,
) -> None:
    """Validate one node of the bounded declarative JSON Schema subset."""
    unknown_keywords = sorted(set(node) - _ALLOWED_SCHEMA_KEYWORDS)
    if unknown_keywords:
        raise ValueError(
            f"{path} uses unsupported schema keyword {unknown_keywords[0]!r}"
        )
    kind = node.get("type")
    if not isinstance(kind, str) or kind not in _ALL_OPTION_TYPES:
        raise ValueError(f"{path}.type must be one of {sorted(_ALL_OPTION_TYPES)}")
    if inside_array_items and kind not in _PRIMITIVE_OPTION_TYPES:
        raise ValueError(f"{path}.type inside array items must be a primitive type")
    if kind in ("object", "array") and container_depth > MAX_OPTIONS_DEPTH:
        raise ValueError(
            f"{path} exceeds maximum options nesting depth of {MAX_OPTIONS_DEPTH}"
        )

    for text_key, limit in (("title", 128), ("description", 512)):
        if text_key in node:
            text_val = node[text_key]
            if not isinstance(text_val, str) or len(text_val) > limit:
                raise ValueError(
                    f"{path}.{text_key} must be a string of at most {limit} characters"
                )
            if _contains_url_scheme(text_val):
                raise ValueError(f"{path}.{text_key} must not contain HTTP(S) URLs")

    if kind == "object":
        forbidden = set(node) & {
            "items",
            "minItems",
            "maxItems",
            "enum",
            "minimum",
            "maximum",
            "minLength",
            "maxLength",
        }
        if forbidden:
            raise ValueError(
                f"{path} object schema cannot use {sorted(forbidden)[0]!r}"
            )
        if node.get("additionalProperties") is not False:
            raise ValueError(f"{path}.additionalProperties must be false")
        properties = node.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError(f"{path}.properties must be an object")
        if len(properties) > MAX_OPTION_PROPERTIES:
            raise ValueError(
                f"{path}.properties exceeds {MAX_OPTION_PROPERTIES} entries"
            )
        for prop_name, prop_schema in properties.items():
            if _OPTION_PROPERTY_NAME.fullmatch(prop_name) is None:
                raise ValueError(f"{path}.properties has invalid key {prop_name!r}")
            if _contains_url_scheme(prop_name):
                raise ValueError(f"{path}.properties key must not contain URLs")
            if not isinstance(prop_schema, dict):
                raise ValueError(f"{path}.properties.{prop_name} must be an object")
            child_kind = prop_schema.get("type")
            next_depth = (
                container_depth + 1
                if child_kind in ("object", "array")
                else container_depth
            )
            _validate_schema_node(
                prop_schema,
                f"{path}.properties.{prop_name}",
                container_depth=next_depth,
                inside_array_items=False,
            )
        if "required" in node:
            required = node["required"]
            if not isinstance(required, list) or not all(
                isinstance(item, str) for item in required
            ):
                raise ValueError(f"{path}.required must be an array of strings")
            req_names = [item for item in required if isinstance(item, str)]
            if len(set(req_names)) != len(req_names):
                raise ValueError(f"{path}.required must not repeat property names")
            missing_props = sorted(set(req_names) - set(properties))
            if missing_props:
                raise ValueError(
                    f"{path}.required names undeclared property {missing_props[0]!r}"
                )
    elif kind == "array":
        forbidden = set(node) & {
            "properties",
            "required",
            "additionalProperties",
            "enum",
            "minimum",
            "maximum",
            "minLength",
            "maxLength",
        }
        if forbidden:
            raise ValueError(f"{path} array schema cannot use {sorted(forbidden)[0]!r}")
        items = node.get("items")
        if not isinstance(items, dict):
            raise ValueError(f"{path}.items must be a primitive schema object")
        _validate_schema_node(
            items,
            f"{path}.items",
            container_depth=container_depth,
            inside_array_items=True,
        )
        min_items = node.get("minItems")
        max_items = node.get("maxItems")
        if min_items is not None and (
            not _is_int(min_items)
            or not isinstance(min_items, int)
            or not 0 <= min_items <= MAX_OPTION_ARRAY_ITEMS
        ):
            raise ValueError(
                f"{path}.minItems must be an integer in 0..{MAX_OPTION_ARRAY_ITEMS}"
            )
        if max_items is not None and (
            not _is_int(max_items)
            or not isinstance(max_items, int)
            or not 0 <= max_items <= MAX_OPTION_ARRAY_ITEMS
        ):
            raise ValueError(
                f"{path}.maxItems must be an integer in 0..{MAX_OPTION_ARRAY_ITEMS}"
            )
        if (
            isinstance(min_items, int)
            and isinstance(max_items, int)
            and min_items > max_items
        ):
            raise ValueError(f"{path}.minItems exceeds maxItems")
    else:
        forbidden = set(node) & {
            "properties",
            "required",
            "additionalProperties",
            "items",
            "minItems",
            "maxItems",
        }
        if forbidden:
            raise ValueError(
                f"{path} {kind} schema cannot use {sorted(forbidden)[0]!r}"
            )
        if kind in ("integer", "number"):
            if set(node) & {"minLength", "maxLength"}:
                raise ValueError(
                    f"{path} {kind} schema cannot use string length bounds"
                )
            check_num = _is_int if kind == "integer" else _is_number
            minimum = node.get("minimum")
            maximum = node.get("maximum")
            if minimum is not None and not check_num(minimum):
                raise ValueError(f"{path}.minimum must match type {kind}")
            if maximum is not None and not check_num(maximum):
                raise ValueError(f"{path}.maximum must match type {kind}")
            if (
                isinstance(minimum, (int, float))
                and isinstance(maximum, (int, float))
                and minimum > maximum
            ):
                raise ValueError(f"{path}.minimum exceeds maximum")
        elif kind == "string":
            if set(node) & {"minimum", "maximum"}:
                raise ValueError(f"{path} string schema cannot use numeric bounds")
            min_length = node.get("minLength")
            max_length = node.get("maxLength")
            for bound_name, bound_val in (
                ("minLength", min_length),
                ("maxLength", max_length),
            ):
                if bound_val is not None and (
                    not _is_int(bound_val)
                    or not isinstance(bound_val, int)
                    or not 0 <= bound_val <= MAX_OPTIONS_VALUE_BYTES
                ):
                    raise ValueError(
                        f"{path}.{bound_name} must be an integer in 0..{MAX_OPTIONS_VALUE_BYTES}"
                    )
            if (
                isinstance(min_length, int)
                and isinstance(max_length, int)
                and min_length > max_length
            ):
                raise ValueError(f"{path}.minLength exceeds maxLength")
        elif kind == "boolean" and set(node) & {
            "minimum",
            "maximum",
            "minLength",
            "maxLength",
        }:
            raise ValueError(
                f"{path} boolean schema cannot use numeric or length bounds"
            )

    if "enum" in node:
        enum_vals = node["enum"]
        if (
            not isinstance(enum_vals, list)
            or not 1 <= len(enum_vals) <= MAX_OPTION_ENUM_VALUES
        ):
            raise ValueError(
                f"{path}.enum must be a non-empty array of at most {MAX_OPTION_ENUM_VALUES} values"
            )
        seen_canonical: set[bytes] = set()
        node_without_enum = {
            k: v for k, v in node.items() if k not in ("enum", "default")
        }
        for idx, candidate in enumerate(enum_vals):
            if isinstance(candidate, str) and _contains_url_scheme(candidate):
                raise ValueError(f"{path}.enum[{idx}] must not contain HTTP(S) URLs")
            _validate_value_against_node(
                node_without_enum,
                candidate,
                f"{path}.enum[{idx}]",
                allow_missing_required=False,
            )
            encoded = canonical_json(candidate)
            if encoded in seen_canonical:
                raise ValueError(f"{path}.enum must not repeat values")
            seen_canonical.add(encoded)

    if "default" in node:
        default_val = node["default"]
        if isinstance(default_val, str) and _contains_url_scheme(default_val):
            raise ValueError(f"{path}.default must not contain HTTP(S) URLs")
        node_without_default = {k: v for k, v in node.items() if k != "default"}
        _validate_value_against_node(
            node_without_default,
            default_val,
            f"{path}.default",
            allow_missing_required=False,
        )


def validate_options_schema(schema: Mapping[str, JsonValue]) -> None:
    """Validate an ``options_schema`` mapping against the bounded declarative subset.

    Raises:
        ValueError: When ``schema`` exceeds 16 KiB, exceeds nesting depth 4, is
            not rooted at an ``object`` with ``additionalProperties: false``,
            uses non-subset keywords (``$ref``, ``pattern``, ``anyOf``, UI
            hooks), or embeds ``http://`` / ``https://`` URLs.
    """
    raw = canonical_json(dict(schema))
    if len(raw) > MAX_OPTIONS_SCHEMA_BYTES:
        raise ValueError(
            f"options_schema is {len(raw)} canonical bytes; the limit is {MAX_OPTIONS_SCHEMA_BYTES}"
        )
    if schema.get("type") != "object":
        raise ValueError("options_schema root must have type 'object'")
    _validate_schema_node(
        schema,
        "options_schema",
        container_depth=1,
        inside_array_items=False,
    )


def _extract_schema_defaults(node: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Extract property-level ``default`` declarations from an object schema."""
    if "default" in node and isinstance(node["default"], dict):
        return copy.deepcopy(node["default"])
    properties = node.get("properties")
    if not isinstance(properties, dict):
        return {}
    defaults: dict[str, JsonValue] = {}
    for key, prop_schema in properties.items():
        if not isinstance(prop_schema, dict):
            continue
        if "default" in prop_schema:
            defaults[key] = copy.deepcopy(prop_schema["default"])
        elif prop_schema.get("type") == "object":
            nested = _extract_schema_defaults(prop_schema)
            if nested:
                defaults[key] = nested
    return defaults


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


@final
class OperationDescriptor(_Contract):
    """One operation an engine build serves, with negotiable feature declarations."""

    interface_version: int = Field(
        default=2,
        ge=1,
        le=65535,
        description="Data-plane dialect/interface version for this operation.",
    )
    features: frozenset[FeatureName] = Field(
        default_factory=frozenset,
        max_length=64,
        description="Features this package implements for the operation.",
    )
    required_features: frozenset[FeatureName] = Field(
        default_factory=frozenset,
        max_length=64,
        description=(
            "Features the host must understand to use this operation. An unknown "
            "required feature marks only this operation unsupported."
        ),
    )
    max_parallel_streams: int | None = Field(
        default=None,
        ge=1,
        le=256,
        description="Upper bound on concurrent streams per loaded instance, when bounded.",
    )
    extensions: dict[ExtensionKey, JsonValue] = Field(
        default_factory=dict,
        max_length=32,
        description="Namespaced extension fields ignored when unrecognized.",
    )

    @model_validator(mode="after")
    def bounded_extensions(self) -> Self:
        _check_extensions_size(self.extensions)
        return self


@final
class RuntimeTechnicalRequirements(_Contract):
    """Technical host requirements beyond OS, accelerator lane and compiled targets."""

    min_driver_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[0-9]+(?:\.[0-9A-Za-z_+-]+)*$",
        description="Minimum accelerator driver version required by the build, if any.",
    )
    instruction_sets: tuple[InstructionSetName, ...] = Field(
        default=(),
        max_length=32,
        description="Required CPU instruction sets (for example 'avx2' or 'neon').",
    )
    min_device_memory_bytes: int | None = Field(
        default=None,
        ge=1,
        le=16 * 1024**4,
        description="Technical minimum accelerator/pool memory needed to initialize.",
    )
    requires_unified_memory: bool = Field(
        default=False,
        description="Whether the build requires unified host/GPU memory.",
    )

    @model_validator(mode="after")
    def distinct_instruction_sets(self) -> Self:
        _distinct(self.instruction_sets, "instruction_sets")
        return self


@final
class InspectDescriptor(_Contract):
    """Declaration of optional metadata-only ``inspect`` support on the adapter."""

    supported: bool = Field(
        default=False,
        description="Whether the adapter answers protocol 2 inspect requests.",
    )
    timeout_seconds: int = Field(
        default=10,
        ge=1,
        le=60,
        description="Bounded timeout for one inspect call; timeout degrades to unknown.",
    )


@final
class PrepareDescriptor(_Contract):
    """Declaration of optional load-time artifact preparation support on the adapter."""

    supported: bool = Field(
        default=False,
        description="Whether the adapter answers protocol 2 prepare requests.",
    )
    max_bytes: int = Field(
        default=2 * 1024**3,
        ge=1,
        le=64 * 1024**3,
        description="Maximum workspace bytes one prepared artifact cache may occupy.",
    )
    timeout_seconds: int = Field(
        default=300,
        ge=1,
        le=1800,
        description="Bounded timeout in seconds for one prepare call.",
    )


@final
class EnginePackageDescriptor(_Contract):
    """Signed bounded capability, compatibility and options descriptor (Schema 2)."""

    schema_version: Literal[2] = Field(description="Descriptor schema version.")
    operations: dict[OperationName, OperationDescriptor] = Field(
        min_length=1,
        max_length=16,
        description="Operations this package build exposes, keyed by operation name.",
    )
    artifact_formats: tuple[ArtifactFormatName, ...] = Field(
        min_length=1,
        max_length=16,
        description="Checkpoint container formats this build reads (e.g. 'safetensors', 'gguf').",
    )
    architectures: tuple[ArchitectureName, ...] = Field(
        default=(),
        max_length=512,
        description=(
            "Model architectures this build implements (e.g. 'llama', 'qwen2'). "
            "Derivatives sharing an architecture match automatically; repository "
            "allowlists are forbidden."
        ),
    )
    allow_unlisted_architectures: bool = Field(
        default=False,
        description=(
            "True for general format loaders that can inspect or attempt "
            "architectures not enumerated in architectures."
        ),
    )
    encodings: tuple[EncodingName, ...] = Field(
        default=(),
        max_length=128,
        description=(
            "Supported weight/quantization encodings. Empty admits any encoding "
            "not listed in excluded_encodings."
        ),
    )
    excluded_encodings: tuple[EncodingName, ...] = Field(
        default=(),
        max_length=128,
        description="Weight/quantization encodings this build cannot execute.",
    )
    structural_requirements: tuple[StructuralTag, ...] = Field(
        default=(),
        max_length=64,
        description="Structural checkpoint properties required by this implementation.",
    )
    excluded_structural_features: tuple[StructuralTag, ...] = Field(
        default=(),
        max_length=64,
        description="Structural checkpoint features this implementation cannot execute.",
    )
    required_components: tuple[ComponentName, ...] = Field(
        default=(),
        max_length=32,
        description="Checkpoint components that must be present (e.g. 'tokenizer').",
    )
    runtime_requirements: RuntimeTechnicalRequirements = Field(
        default_factory=RuntimeTechnicalRequirements,
        description="Technical driver, ISA, or memory requirements of the binary.",
    )
    options_schema: dict[str, JsonValue] | None = Field(
        default=None,
        description=(
            "Bounded declarative JSON Schema (<= 16 KiB, max depth 4) for "
            "package-specific configuration options."
        ),
    )
    option_defaults: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Default option values validated against options_schema.",
    )
    inspect: InspectDescriptor = Field(
        default_factory=InspectDescriptor,
        description="Optional metadata-only inspect capability and timeout bound.",
    )
    prepare: PrepareDescriptor = Field(
        default_factory=PrepareDescriptor,
        description="Optional bounded load-time cache preparation capability.",
    )
    extensions: dict[ExtensionKey, JsonValue] = Field(
        default_factory=dict,
        max_length=32,
        description="Namespaced vendor or experimental fields ignored when unrecognized.",
    )

    @model_validator(mode="after")
    def consistent(self) -> Self:
        _distinct(self.artifact_formats, "artifact_formats")
        _distinct_ci(self.architectures, "architectures")
        _distinct_ci(self.encodings, "encodings")
        _distinct_ci(self.excluded_encodings, "excluded_encodings")
        _distinct(self.structural_requirements, "structural_requirements")
        _distinct(self.excluded_structural_features, "excluded_structural_features")
        _distinct(self.required_components, "required_components")
        if not self.allow_unlisted_architectures and not self.architectures:
            raise ValueError(
                "architectures must not be empty when allow_unlisted_architectures is false"
            )
        overlap_enc = {e.lower() for e in self.encodings} & {
            e.lower() for e in self.excluded_encodings
        }
        if overlap_enc:
            raise ValueError("encodings and excluded_encodings must be disjoint")
        if set(self.structural_requirements) & set(self.excluded_structural_features):
            raise ValueError(
                "structural_requirements and excluded_structural_features must be disjoint"
            )
        _check_extensions_size(self.extensions)

        if self.options_schema is None:
            if self.option_defaults:
                raise ValueError(
                    "option_defaults requires options_schema to be declared"
                )
        else:
            validate_options_schema(self.options_schema)
            defaults_bytes = canonical_json(self.option_defaults)
            if len(defaults_bytes) > MAX_OPTIONS_VALUE_BYTES:
                raise ValueError(
                    f"option_defaults exceeds {MAX_OPTIONS_VALUE_BYTES} canonical bytes"
                )
            if _value_depth(self.option_defaults) > MAX_OPTIONS_DEPTH:
                raise ValueError(
                    f"option_defaults exceeds maximum nesting depth of {MAX_OPTIONS_DEPTH}"
                )
            _validate_value_against_node(
                self.options_schema,
                self.option_defaults,
                "option_defaults",
                allow_missing_required=True,
            )
        return self


def parse_engine_descriptor(document: bytes) -> EnginePackageDescriptor:
    """Parse and validate a signed ``descriptor.json`` byte payload.

    Args:
        document: Raw UTF-8 JSON bytes of the descriptor file.

    Returns:
        The validated descriptor.

    Raises:
        EnginePackageRefusedError: ``descriptor_invalid`` when ``document`` is
            empty, exceeds ``MAX_ENGINE_DESCRIPTOR_BYTES``, or violates the
            Schema 2 descriptor contract.
    """
    if not document or len(document) > MAX_ENGINE_DESCRIPTOR_BYTES:
        raise EnginePackageRefusedError(
            "descriptor_invalid",
            f"the package descriptor must be between 1 and {MAX_ENGINE_DESCRIPTOR_BYTES} bytes",
        )
    try:
        return EnginePackageDescriptor.model_validate_json(document)
    except ValidationError as error:
        raise EnginePackageRefusedError(
            "descriptor_invalid",
            f"the package descriptor does not fit schema 2 ({error.error_count()} problems)",
        ) from None


# --- Operation & feature negotiation (VE4, EX1) -------------------------------

OperationRefusalCode = Literal[
    "operation_unsupported",
    "interface_version_unsupported",
    "feature_unsupported",
]


@final
@dataclass(frozen=True)
class HostOperationSpec:
    """Interface versions, features, and stream limit a host reader implements."""

    interface_versions: frozenset[int]
    supported_features: frozenset[str]
    max_parallel_streams: int | None = None
    version_features: Mapping[int, frozenset[str]] | None = None


DEFAULT_HOST_OPERATIONS: Final[dict[str, HostOperationSpec]] = {
    "chat": HostOperationSpec(
        interface_versions=frozenset({1, 2}),
        supported_features=IMPLEMENTED_CHAT_OPERATION_FEATURES,
        max_parallel_streams=None,
        version_features={
            1: V1_CHAT_OPERATION_FEATURES,
            2: IMPLEMENTED_CHAT_OPERATION_FEATURES,
        },
    ),
}


@final
@dataclass(frozen=True)
class NegotiatedOperation:
    """Outcome of negotiating one operation declared in ``descriptor.json``."""

    operation: str
    supported: bool
    interface_version: int
    negotiated_features: frozenset[str]
    ignored_features: frozenset[str]
    missing_required_features: frozenset[str]
    max_parallel_streams: int | None
    refusal_code: OperationRefusalCode | None = None
    reason: str | None = None


@final
@dataclass(frozen=True)
class NegotiatedDescriptor:
    """Per-operation negotiation across every operation in a descriptor."""

    operations: dict[str, NegotiatedOperation]

    @property
    def supported_operations(self) -> dict[str, NegotiatedOperation]:
        """Operations this host can invoke on the package."""
        return {name: op for name, op in self.operations.items() if op.supported}

    @property
    def unsupported_operations(self) -> dict[str, NegotiatedOperation]:
        """Operations marked unsupported on this host, with typed refusal reasons."""
        return {name: op for name, op in self.operations.items() if not op.supported}

    @property
    def usable(self) -> bool:
        """True when at least one declared operation is supported on this host."""
        return bool(self.supported_operations)

    @property
    def unusable_code(self) -> OperationRefusalCode | None:
        """Typed refusal code when zero supported operations remain, else ``None``."""
        if self.usable:
            return None
        for op in self.operations.values():
            if op.refusal_code == "feature_unsupported":
                return "feature_unsupported"
        first = next(iter(self.operations.values()), None)
        return None if first is None else first.refusal_code


def _effective_parallel_streams(
    declared: int | None, host_limit: int | None
) -> int | None:
    if declared is not None and host_limit is not None:
        return min(declared, host_limit)
    return declared if declared is not None else host_limit


def negotiate_operation(
    descriptor: EnginePackageDescriptor,
    operation: str,
    *,
    host_operations: Mapping[str, HostOperationSpec] = DEFAULT_HOST_OPERATIONS,
) -> NegotiatedOperation:
    """Negotiate one operation against the host's supported operation vocabulary.

    Unknown optional features and namespaced extensions are ignored harmlessly.
    An unknown ``required_feature`` marks only this operation unsupported with
    ``refusal_code='feature_unsupported'``.
    """
    declared = descriptor.operations.get(operation)
    if declared is None:
        return NegotiatedOperation(
            operation=operation,
            supported=False,
            interface_version=0,
            negotiated_features=frozenset(),
            ignored_features=frozenset(),
            missing_required_features=frozenset(),
            max_parallel_streams=None,
            refusal_code="operation_unsupported",
            reason=f"package descriptor does not declare operation {operation!r}",
        )
    host_spec = host_operations.get(operation)
    if host_spec is None:
        return NegotiatedOperation(
            operation=operation,
            supported=False,
            interface_version=declared.interface_version,
            negotiated_features=frozenset(),
            ignored_features=declared.features,
            missing_required_features=declared.required_features,
            max_parallel_streams=declared.max_parallel_streams,
            refusal_code="operation_unsupported",
            reason=f"host does not support operation {operation!r}",
        )
    effective_streams = _effective_parallel_streams(
        declared.max_parallel_streams, host_spec.max_parallel_streams
    )
    if declared.interface_version not in host_spec.interface_versions:
        return NegotiatedOperation(
            operation=operation,
            supported=False,
            interface_version=declared.interface_version,
            negotiated_features=frozenset(),
            ignored_features=declared.features,
            missing_required_features=frozenset(),
            max_parallel_streams=effective_streams,
            refusal_code="interface_version_unsupported",
            reason=(
                f"operation {operation!r} requires interface version "
                f"{declared.interface_version}, host supports "
                f"{sorted(host_spec.interface_versions)}"
            ),
        )
    version_supported = (
        host_spec.version_features.get(
            declared.interface_version, host_spec.supported_features
        )
        if host_spec.version_features is not None
        else host_spec.supported_features
    )
    all_declared = declared.features | declared.required_features
    negotiated = all_declared & version_supported
    ignored = all_declared - version_supported
    missing_required = declared.required_features - version_supported
    if missing_required:
        missing_list = ", ".join(sorted(missing_required))
        return NegotiatedOperation(
            operation=operation,
            supported=False,
            interface_version=declared.interface_version,
            negotiated_features=frozenset(),
            ignored_features=ignored,
            missing_required_features=missing_required,
            max_parallel_streams=effective_streams,
            refusal_code="feature_unsupported",
            reason=(
                f"operation {operation!r} requires unsupported feature(s): "
                f"{missing_list}"
            ),
        )
    return NegotiatedOperation(
        operation=operation,
        supported=True,
        interface_version=declared.interface_version,
        negotiated_features=negotiated,
        ignored_features=ignored,
        missing_required_features=frozenset(),
        max_parallel_streams=effective_streams,
    )


def negotiate_descriptor(
    descriptor: EnginePackageDescriptor,
    *,
    host_operations: Mapping[str, HostOperationSpec] = DEFAULT_HOST_OPERATIONS,
) -> NegotiatedDescriptor:
    """Negotiate all operations declared by ``descriptor``."""
    return NegotiatedDescriptor(
        operations={
            name: negotiate_operation(descriptor, name, host_operations=host_operations)
            for name in descriptor.operations
        }
    )


# --- Broad compatibility evaluation (CM1-CM3, BC1-BC6) ------------------------

CompatibilityResult = Literal["compatible", "unknown", "incompatible"]


@final
@dataclass(frozen=True)
class ModelCompatibilityVerdict:
    """Static three-valued compatibility verdict from a descriptor and model facts."""

    result: CompatibilityResult
    reason_code: str | None = None
    detail: str = ""


def classify_model_compatibility(
    descriptor: EnginePackageDescriptor,
    *,
    artifact_format: str | None,
    architecture: str | None,
    encoding: str | None = None,
    structural_features: AbstractSet[str] = frozenset(),
    available_components: AbstractSet[str] | None = None,
    operation: str = "chat",
    host_operations: Mapping[str, HostOperationSpec] = DEFAULT_HOST_OPERATIONS,
) -> ModelCompatibilityVerdict:
    """Classify a model as ``compatible``, ``unknown`` or ``incompatible``.

    Uses only implementation properties (operation, format, encoding, required
    components, structural tags and architecture). Model repository names never
    enter this decision, so derivatives, fine-tunes, merges and re-quantizations
    sharing an architecture match automatically, while general format loaders
    (``allow_unlisted_architectures=True``) return ``unknown`` rather than
    ``incompatible`` for unlisted families.
    """
    op = negotiate_operation(descriptor, operation, host_operations=host_operations)
    if not op.supported:
        return ModelCompatibilityVerdict(
            result="incompatible",
            reason_code=op.refusal_code,
            detail=op.reason or f"operation {operation!r} is unsupported",
        )

    supported_formats = {fmt.lower() for fmt in descriptor.artifact_formats}
    if artifact_format is not None and artifact_format.lower() not in supported_formats:
        return ModelCompatibilityVerdict(
            result="incompatible",
            reason_code="artifact_format_unsupported",
            detail=f"artifact format {artifact_format!r} is not in {sorted(supported_formats)}",
        )

    if encoding is not None:
        enc = encoding.lower()
        excluded = {item.lower() for item in descriptor.excluded_encodings}
        if enc in excluded:
            return ModelCompatibilityVerdict(
                result="incompatible",
                reason_code="encoding_excluded",
                detail=f"encoding {encoding!r} is excluded by this build",
            )
        allowed = {item.lower() for item in descriptor.encodings}
        if allowed and enc not in allowed:
            return ModelCompatibilityVerdict(
                result="incompatible",
                reason_code="encoding_unsupported",
                detail=f"encoding {encoding!r} is not in {sorted(allowed)}",
            )

    if descriptor.excluded_structural_features and (
        set(structural_features) & set(descriptor.excluded_structural_features)
    ):
        clash = sorted(
            set(structural_features) & set(descriptor.excluded_structural_features)
        )[0]
        return ModelCompatibilityVerdict(
            result="incompatible",
            reason_code="structural_feature_excluded",
            detail=f"structural feature {clash!r} is excluded by this build",
        )

    if available_components is not None and descriptor.required_components:
        missing_comp = sorted(
            set(descriptor.required_components) - set(available_components)
        )
        if missing_comp:
            return ModelCompatibilityVerdict(
                result="incompatible",
                reason_code="missing_required_component",
                detail=f"checkpoint lacks required component {missing_comp[0]!r}",
            )

    if artifact_format is None:
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code="artifact_format_unknown",
            detail="model artifact format is not stated in metadata",
        )

    declared_archs = {
        arch.lower().replace("-", "_").replace(".", "_")
        for arch in descriptor.architectures
    }
    arch_known = architecture is not None and not architecture.lower().startswith(
        "unknown:"
    )
    if not arch_known:
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code="architecture_unknown",
            detail="model architecture is not curated in metadata",
        )
    assert architecture is not None
    normalized_arch = architecture.lower().replace("-", "_").replace(".", "_")
    if normalized_arch not in declared_archs:
        if descriptor.allow_unlisted_architectures:
            return ModelCompatibilityVerdict(
                result="unknown",
                reason_code="architecture_unlisted",
                detail=(
                    f"architecture {architecture!r} is unlisted; general format "
                    "loader may inspect or attempt load"
                ),
            )
        return ModelCompatibilityVerdict(
            result="incompatible",
            reason_code="architecture_unsupported",
            detail=f"architecture {architecture!r} is not supported by this build",
        )

    if descriptor.structural_requirements and not (
        set(descriptor.structural_requirements) <= set(structural_features)
    ):
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code="structural_requirements_unverified",
            detail="structural checkpoint requirements need inspect or load verification",
        )
    if available_components is None and descriptor.required_components:
        return ModelCompatibilityVerdict(
            result="unknown",
            reason_code="components_unverified",
            detail="required checkpoint components need inspect or load verification",
        )
    return ModelCompatibilityVerdict(result="compatible")


# --- Options resolution, digesting & cache keys (OP1, OP2, OP3) ---------------


@final
class EngineOptionsError(Exception):
    """Engine options violated ``options_schema``, bounds, or stamped digest."""

    def __init__(
        self,
        message: str,
        *,
        code: Literal["settings_invalid"] = "settings_invalid",
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code: Final[Literal["settings_invalid"]] = code
        self.message: Final[str] = message


@final
@dataclass(frozen=True)
class ResolvedEngineOptions:
    """Merged, schema-validated engine options and their canonical SHA-256 digest."""

    options: dict[str, JsonValue]
    options_digest: str


def canonical_options_digest(options: Mapping[str, JsonValue]) -> str:
    """Compute the deterministic SHA-256 over canonical JSON of ``options``."""
    try:
        encoded = canonical_json(dict(options))
    except (TypeError, ValueError) as error:
        raise EngineOptionsError(
            f"engine options are not valid canonical JSON ({error})"
        ) from None
    if len(encoded) > MAX_OPTIONS_VALUE_BYTES:
        raise EngineOptionsError(
            f"engine options are {len(encoded)} canonical bytes; "
            f"the limit is {MAX_OPTIONS_VALUE_BYTES}"
        )
    if _value_depth(dict(options)) > MAX_OPTIONS_DEPTH:
        raise EngineOptionsError(
            f"engine options exceed maximum nesting depth of {MAX_OPTIONS_DEPTH}"
        )
    return hashlib.sha256(encoded).hexdigest()


def verify_stamped_engine_options(
    options: Mapping[str, JsonValue],
    options_digest: str | None,
) -> str | None:
    """Verify stamped ``options`` and ``options_digest`` agree on a placement shard.

    Returns ``None`` when no options or digest were stamped (`options == {}` and
    `options_digest is None`); otherwise returns the verified SHA-256 digest or
    raises ``EngineOptionsError(code='settings_invalid')`` on drift or bounds
    violation.
    """
    if not options and options_digest is None:
        return None
    computed = canonical_options_digest(options)
    if options_digest is not None and options_digest != computed:
        raise EngineOptionsError(
            "stamped engine_options_digest does not match canonical engine_options"
        )
    return computed


def _merge_option_maps(
    base: Mapping[str, JsonValue],
    override: Mapping[str, JsonValue],
    schema_node: Mapping[str, JsonValue],
    path: str,
) -> dict[str, JsonValue]:
    """Deep-merge ``override`` onto ``base`` following ``object`` nodes in ``schema_node``."""
    properties = schema_node.get("properties", {})
    assert isinstance(properties, dict)
    merged: dict[str, JsonValue] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key not in properties:
            raise EngineOptionsError(f"{path} contains unknown option {key!r}")
        prop_schema = properties[key]
        if (
            isinstance(prop_schema, dict)
            and prop_schema.get("type") == "object"
            and isinstance(merged.get(key), dict)
            and isinstance(value, dict)
        ):
            existing = merged[key]
            assert isinstance(existing, dict)
            merged[key] = _merge_option_maps(
                existing, value, prop_schema, f"{path}.{key}"
            )
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_engine_options(
    descriptor: EnginePackageDescriptor | None,
    *,
    model_options: Mapping[str, JsonValue] | None = None,
    launch_overrides: Mapping[str, JsonValue] | None = None,
) -> ResolvedEngineOptions:
    """Merge ``package defaults -> model_options -> launch_overrides`` and validate.

    Args:
        descriptor: Schema 2 package descriptor, or ``None`` for a Schema 1
            package (which admits no options).
        model_options: Per-model option values, if any.
        launch_overrides: Per-launch option overrides, if any.

    Returns:
        Validated ``ResolvedEngineOptions`` with deterministic ``options_digest``.

    Raises:
        EngineOptionsError: ``code='settings_invalid'`` on any unknown key,
            type/constraint mismatch, depth > 4, or canonical size > 16 KiB.
    """
    if descriptor is None or descriptor.options_schema is None:
        if model_options or launch_overrides:
            raise EngineOptionsError(
                "this engine package declares no configurable options"
            )
        empty: dict[str, JsonValue] = {}
        return ResolvedEngineOptions(
            options=empty,
            options_digest=canonical_options_digest(empty),
        )

    schema = descriptor.options_schema
    merged = _extract_schema_defaults(schema)
    for label, layer in (
        ("option_defaults", descriptor.option_defaults),
        ("model_options", model_options),
        ("launch_overrides", launch_overrides),
    ):
        if layer is None:
            continue
        if _value_depth(dict(layer)) > MAX_OPTIONS_DEPTH:
            raise EngineOptionsError(
                f"{label} exceeds maximum nesting depth of {MAX_OPTIONS_DEPTH}"
            )
        merged = _merge_option_maps(merged, layer, schema, "options")

    return validate_resolved_engine_options(descriptor, merged)


def validate_resolved_engine_options(
    descriptor: EnginePackageDescriptor,
    options: Mapping[str, JsonValue],
) -> ResolvedEngineOptions:
    """Validate an already-merged options mapping against ``descriptor.options_schema``."""
    if descriptor.options_schema is None:
        if options:
            raise EngineOptionsError(
                "this engine package declares no configurable options"
            )
        empty: dict[str, JsonValue] = {}
        return ResolvedEngineOptions(
            options=empty,
            options_digest=canonical_options_digest(empty),
        )
    if _value_depth(dict(options)) > MAX_OPTIONS_DEPTH:
        raise EngineOptionsError(
            f"engine options exceed maximum nesting depth of {MAX_OPTIONS_DEPTH}"
        )
    try:
        validated = _validate_value_against_node(
            descriptor.options_schema,
            dict(options),
            "options",
            allow_missing_required=False,
        )
    except ValueError as error:
        raise EngineOptionsError(str(error)) from None
    assert isinstance(validated, dict)
    digest = canonical_options_digest(validated)
    return ResolvedEngineOptions(options=validated, options_digest=digest)


def prepare_cache_key(
    *,
    build_digest: str,
    model_id: str,
    source_revision: str | None,
    options_digest: str | None,
) -> str:
    """Deterministic cache key for load-time ``prepare`` workspaces (OP3)."""
    payload: dict[str, JsonValue] = {
        "build_digest": build_digest,
        "model_id": model_id,
        "source_revision": source_revision,
        "options_digest": options_digest,
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest()


# --- Frozen JSON Schema generation --------------------------------------------


def manifest_v2_json_schema() -> dict[str, JsonValue]:
    """Generate the canonical JSON Schema document for ``EnginePackageClaims`` (v1/v2)."""
    raw = EnginePackageClaims.model_json_schema()
    schema: dict[str, JsonValue] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://schemas.foxlight.ai/skulk/engine-package/manifest-v2.schema.json",
        **cast("dict[str, JsonValue]", json.loads(json.dumps(raw, sort_keys=True))),
    }
    return schema


def descriptor_v2_json_schema() -> dict[str, JsonValue]:
    """Generate the canonical JSON Schema document for ``EnginePackageDescriptor`` (v2)."""
    raw = EnginePackageDescriptor.model_json_schema()
    schema: dict[str, JsonValue] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://schemas.foxlight.ai/skulk/engine-package/descriptor-v2.schema.json",
        **cast("dict[str, JsonValue]", json.loads(json.dumps(raw, sort_keys=True))),
    }
    return schema
