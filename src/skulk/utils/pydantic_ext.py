# pyright: reportAny=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

import os
from typing import Any, Self, get_args

import msgspec
from pydantic import (
    BaseModel,
    ConfigDict,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    TypeAdapter,
    model_serializer,
    model_validator,
)
from pydantic.alias_generators import to_camel
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema
from pydantic_core.core_schema import (
    SerializerFunctionWrapHandler,
    ValidatorFunctionWrapHandler,
)

# Attribute docstrings populate OpenAPI / JSON-schema descriptions in the API
# node and docs exporter, but AST-parsing every source file costs ~1.7 s per
# process at import time. Spawned runner subprocesses never serve OpenAPI, so
# they opt out via ``SKULK_RUNNER_PROCESS=1``.
_USE_ATTRIBUTE_DOCSTRINGS: bool = os.environ.get("SKULK_RUNNER_PROCESS") != "1"


class CamelCaseModel(BaseModel):
    """
    A model whose fields are aliased to camel-case from snake-case.
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        extra="forbid",
        strict=True,
        # Include each field's attribute docstring as its JSON-schema description,
        # so in-code field docs (e.g. on ModelCard) become the published OpenAPI
        # reference instead of needing a parallel hand-maintained description.
        use_attribute_docstrings=_USE_ATTRIBUTE_DOCSTRINGS,
        # Build each model's validator and serializer on first use, not when the
        # class is defined. Built eagerly, every class carried its own copy of
        # every nested schema (State inside each event and command), so merely
        # importing the event definitions took 500 MB in each runner and the
        # node took 746 MB at startup; deferred, they take about 120 and 200.
        defer_build=True,
    )


class FrozenModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        extra="forbid",
        strict=True,
        frozen=True,
        use_attribute_docstrings=_USE_ATTRIBUTE_DOCSTRINGS,
        # See CamelCaseModel: schemas are built on first use.
        defer_build=True,
    )


class TaggedModel(CamelCaseModel):
    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler):
        inner = handler(self)
        return {self.__class__.__name__: inner}

    @model_validator(mode="wrap")
    @classmethod
    def _validate(cls, v: Any, handler: ValidatorFunctionWrapHandler) -> Self:
        if isinstance(v, dict) and len(v) == 1 and cls.__name__ in v:
            return handler(v[cls.__name__])

        return handler(v)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({super().__str__()})"


def _flatten_union_members(union_type: Any) -> tuple[type[Any], ...]:
    """Flatten nested union annotations into concrete model classes."""
    members: list[type[Any]] = []
    pending = list(get_args(union_type))
    while pending:
        item = pending.pop(0)
        nested = get_args(item)
        if nested:
            pending[0:0] = list(nested)
        elif isinstance(item, type):
            members.append(item)
    return tuple(dict.fromkeys(members))


def tagged_union_dispatch(
    union_type: Any,
    *,
    exclude: tuple[type[Any], ...] = (),
    field_hints: dict[str, type[Any]] | None = None,
    lazy: bool = True,
) -> type[Any]:
    """Build a Pydantic metadata annotation that dispatches ``TaggedModel`` unions in O(1).

    Uses the existing ``{ClassName: {...}}`` single-key wire envelope to route
    validation directly to the matching branch instead of trying every union
    candidate sequentially, while falling back to the original union schema for
    unwrapped legacy inputs and preserving the exact public JSON schema.

    Args:
        union_type: The Python union type alias whose branches are ``TaggedModel``
            subclasses (optionally mixed with plain models via ``field_hints``).
        exclude: Optional variant classes to omit from direct dispatch (kept in
            the fallback union).
        field_hints: Optional mapping of distinctive top-level dict field names
            to non-``TaggedModel`` variant classes for O(1) dispatch.
        lazy: When ``True`` (default), validate each branch lazily through its
            own model validator instead of embedding a compiled copy of every
            union variant into each enclosing wrapper model. Use ``lazy=False``
            for small, ultra-hot unions (e.g. token chunks / telemetry) where
            keeping validation purely inside Rust avoids per-call Python hops.

    Returns:
        An annotation class suitable for ``Annotated[UnionType, ...]``.
    """
    excluded = set(exclude)
    hints = dict(field_hints) if field_hints else {}
    all_members = _flatten_union_members(union_type)

    if not lazy:

        class _EagerTaggedUnionDispatch:
            @classmethod
            def __get_pydantic_core_schema__(
                cls, source: object, handler: GetCoreSchemaHandler
            ) -> core_schema.CoreSchema:
                original = handler(source)
                variants = tuple(
                    variant
                    for variant in all_members
                    if variant not in excluded and issubclass(variant, TaggedModel)
                )
                choices: dict[str, core_schema.CoreSchema] = {
                    variant.__name__: handler.generate_schema(variant)
                    for variant in variants
                }
                eager_hint_targets: list[tuple[str, str]] = []
                for field_name, target_cls in hints.items():
                    if target_cls in excluded:
                        continue
                    target_name = target_cls.__name__
                    if target_name not in choices:
                        choices[target_name] = handler.generate_schema(target_cls)
                    eager_hint_targets.append((field_name, target_name))

                def tag(value: object) -> str:
                    if isinstance(value, BaseModel):
                        key = type(value).__name__
                        return key if key in choices else ""
                    if isinstance(value, dict):
                        if len(value) == 1:
                            key = next(iter(value))
                            if isinstance(key, str) and key in choices:
                                return key
                        for field_name, target_name in eager_hint_targets:
                            if field_name in value:
                                return target_name
                    return ""

                choices[""] = original
                return core_schema.tagged_union_schema(choices, tag)

            @classmethod
            def __get_pydantic_json_schema__(
                cls, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
            ) -> JsonSchemaValue:
                if schema["type"] == "tagged-union":
                    return handler(schema["choices"][""])
                return handler(schema)

        return _EagerTaggedUnionDispatch

    member_types = frozenset(all_members)
    tagged_by_name: dict[str, type[BaseModel]] = {
        variant.__name__: variant
        for variant in all_members
        if variant not in excluded and issubclass(variant, TaggedModel)
    }
    hint_targets: tuple[tuple[str, type[BaseModel]], ...] = tuple(
        (field_name, target_cls)
        for field_name, target_cls in hints.items()
        if target_cls not in excluded and issubclass(target_cls, BaseModel)
    )
    fallback_adapter: TypeAdapter[Any] | None = None

    def _get_fallback_adapter() -> TypeAdapter[Any]:
        nonlocal fallback_adapter
        if fallback_adapter is None:
            fallback_adapter = TypeAdapter(union_type)
        return fallback_adapter

    def _validate_union(value: Any, info: core_schema.ValidationInfo) -> Any:
        if type(value) in member_types:
            return value
        if isinstance(value, dict):
            if len(value) == 1:
                key = next(iter(value))
                if isinstance(key, str):
                    target = tagged_by_name.get(key)
                    if target is not None:
                        if info.mode == "json":
                            return target.model_validate_json(
                                msgspec.json.encode(value)
                            )
                        return target.model_validate(value)
            for field_name, target in hint_targets:
                if field_name in value:
                    if info.mode == "json":
                        return target.model_validate_json(msgspec.json.encode(value))
                    return target.model_validate(value)
        adapter = _get_fallback_adapter()
        if info.mode == "json":
            return adapter.validate_json(msgspec.json.encode(value))
        return adapter.validate_python(value)

    def _serialize_union(value: Any, info: core_schema.SerializationInfo) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(
                mode=info.mode,
                by_alias=info.by_alias,
                exclude_unset=info.exclude_unset,
                exclude_defaults=info.exclude_defaults,
                exclude_none=info.exclude_none,
                round_trip=info.round_trip,
            )
        return value

    class _TaggedUnionDispatch:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: object, handler: GetCoreSchemaHandler
        ) -> core_schema.CoreSchema:
            del source, handler
            return core_schema.with_info_plain_validator_function(
                _validate_union,
                serialization=core_schema.plain_serializer_function_ser_schema(
                    _serialize_union,
                    info_arg=True,
                ),
            )

        @classmethod
        def __get_pydantic_json_schema__(
            cls, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
        ) -> JsonSchemaValue:
            del schema
            return handler(_get_fallback_adapter().core_schema)

    return _TaggedUnionDispatch
