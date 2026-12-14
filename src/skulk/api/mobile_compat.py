"""Released-mobile wire compatibility sanitizer for the operator relay gateway.

The released Skulk mobile app (``skulk-app`` ``main``) validates entire sync
responses (``/v1/models``, ``/store/registry``, ``/store/storage``, ``/state``)
with strict all-or-nothing schemas. A single unexpected enum value, ``null`` on
a non-nullable optional field, empty string on a ``min(1)`` field, or non-``Z``
UTC timestamp in any one model card or registry entry fails the entire initial
cluster sync and renders as a generic connection error.

Direct localhost, LAN, Tailscale, and dashboard callers continue to receive the
exact canonical API responses. Only authenticated ``GET`` JSON responses served
through :class:`~skulk.api.operator_gateway.OperatorGatewayAuthorization` pass
through this compatibility boundary so Skulk and signed model-registry updates
cannot break released mobile apps waiting on app-store review cycles.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Final, cast

MOBILE_COMPAT_PATHS: Final[frozenset[str]] = frozenset(
    {
        "/v1/models",
        "/models",
        "/store/registry",
        "/store/storage",
        "/state",
    }
)
"""Read paths normalized for released mobile operator clients on the relay."""

_RELEASED_CATALOG_SOURCES: Final[frozenset[str]] = frozenset(
    {"registry", "bundled", "custom"}
)
_RELEASED_PROVENANCES: Final[frozenset[str]] = frozenset(
    {"foxlight", "agent", "community"}
)
_RELEASED_VERIFICATIONS: Final[frozenset[str]] = frozenset(
    {"registry_verified", "local_legacy", "custom", "unresolved"}
)
_RELEASED_RECONCILIATION_STATES: Final[frozenset[str]] = frozenset(
    {"idle", "scanning", "importing", "complete", "failed"}
)
_RELEASED_LOCATION_KINDS: Final[frozenset[str]] = frozenset(
    {"store_local", "node_cache"}
)
_RELEASED_CACHE_INVENTORY_STATES: Final[frozenset[str]] = frozenset(
    {"syncing", "current", "degraded", "unavailable"}
)
_RELEASED_ADVISORY_SEVERITIES: Final[frozenset[str]] = frozenset(
    {"low", "moderate", "high", "critical"}
)

_MODEL_OPTIONAL_STRINGS: Final[tuple[str, ...]] = (
    "name",
    "description",
    "quantization",
    "base_model",
    "artifact_repository",
)
_MODEL_OPTIONAL_BOOLS: Final[tuple[str, ...]] = (
    "is_custom",
    "installed",
    "update_available",
    "remote_code_approval_required",
    "remote_code_approved_on_this_node",
)
_MODEL_OPTIONAL_STRING_LISTS: Final[tuple[str, ...]] = (
    "tasks",
    "tags",
    "capabilities",
)
_RESOLVED_CAPABILITY_BOOLS: Final[tuple[str, ...]] = (
    "supports_thinking",
    "supports_image_input",
    "supports_audio_input",
    "supports_speech_synthesis",
    "supports_transcription",
    "supports_speech_translation",
    "supports_audio_output",
    "supports_realtime_audio",
    "supports_tool_calling",
)
_AUDIO_OPTIONAL_BOOLS: Final[tuple[str, ...]] = (
    "supports_streaming",
    "supports_realtime",
)
_ENGINE_SUPPORT_REQUIRED_STRINGS: Final[tuple[str, ...]] = (
    "engine",
    "engine_build",
    "architecture",
    "artifact_format",
    "capability_id",
    "status",
    "evidence_kind",
    "evidence_trust",
    "source_url",
    "source_sha256",
    "claim_id",
    "recorded_by",
)
_ENGINE_SUPPORT_NULLABLE_NONEMPTY: Final[tuple[str, ...]] = (
    "artifact_card_id",
    "quantization",
    "supersedes_claim_id",
)
_INSTALLED_CARD_OPTIONAL_STRINGS: Final[tuple[str, ...]] = (
    "family",
    "quantization",
    "base_model",
    "baseModel",
)
_INSTALLED_CARD_OPTIONAL_STRING_LISTS: Final[tuple[str, ...]] = (
    "tasks",
    "capabilities",
)


def sanitize_mobile_gateway_json(path: str, payload: bytes) -> bytes:
    """Sanitize a canonical JSON response for released mobile operator clients.

    Returns the original bytes unchanged if the path is not a compatibility
    target or if ``payload`` is not valid JSON matching the expected top-level
    object structure.

    Args:
        path: Normalized ASGI request path.
        payload: Raw UTF-8 JSON response bytes produced by the canonical API.

    Returns:
        UTF-8 JSON bytes conforming to the frozen released-mobile contract.
    """
    if path not in MOBILE_COMPAT_PATHS:
        return payload
    try:
        decoded = cast(object, json.loads(payload))
    except (ValueError, UnicodeDecodeError):
        return payload
    if not isinstance(decoded, dict):
        return payload
    body = cast(dict[str, object], decoded)
    if path in {"/v1/models", "/models"}:
        sanitized = _sanitize_model_list(body)
    elif path == "/store/registry":
        sanitized = _sanitize_store_registry(body)
    elif path == "/store/storage":
        sanitized = _sanitize_store_storage(body)
    elif path == "/state":
        sanitized = _sanitize_state(body)
    else:
        return payload
    return json.dumps(
        sanitized,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sanitize_model_list(body: dict[str, object]) -> dict[str, object]:
    """Normalize ``/v1/models`` entries against the released mobile schema."""
    raw_data = body.get("data")
    if not isinstance(raw_data, list):
        return body
    models: list[object] = []
    for item in cast(list[object], raw_data):
        if not isinstance(item, dict):
            continue
        sanitized_entry = _sanitize_model_entry(cast(dict[str, object], item))
        if sanitized_entry is not None:
            models.append(sanitized_entry)
    return {**body, "data": models}


def _sanitize_model_entry(raw: dict[str, object]) -> dict[str, object] | None:
    """Normalize one ``/v1/models`` item, dropping only unusable non-id entries."""
    if not isinstance(raw.get("id"), str):
        return None
    entry = dict(raw)

    source = entry.get("catalog_source")
    if not isinstance(source, str) or source not in _RELEASED_CATALOG_SOURCES:
        entry.pop("catalog_source", None)

    provenance = entry.get("registry_provenance")
    if provenance is not None and (
        not isinstance(provenance, str) or provenance not in _RELEASED_PROVENANCES
    ):
        entry["registry_provenance"] = None

    verification = entry.get("installed_verification")
    if verification is not None and (
        not isinstance(verification, str) or verification not in _RELEASED_VERIFICATIONS
    ):
        entry["installed_verification"] = None

    arch = entry.get("registry_architecture")
    if arch is not None and (not isinstance(arch, str) or not arch):
        entry["registry_architecture"] = None

    for key in _MODEL_OPTIONAL_STRINGS:
        if key in entry and not isinstance(entry[key], str):
            entry.pop(key, None)

    for key in _MODEL_OPTIONAL_BOOLS:
        if key in entry and not isinstance(entry[key], bool):
            entry.pop(key, None)

    for key in _MODEL_OPTIONAL_STRING_LISTS:
        if key in entry:
            strings = _filter_strings(entry[key])
            if strings is None:
                entry.pop(key, None)
            else:
                entry[key] = strings

    if "context_length" in entry:
        ctx = entry["context_length"]
        if not _is_nonnegative_int(ctx):
            entry.pop("context_length", None)

    if "placement" in entry:
        placement = entry["placement"]
        if isinstance(placement, dict):
            placement_copy = dict(cast(dict[str, object], placement))
            if "compatible_backends" in placement_copy:
                backends = _filter_strings(placement_copy["compatible_backends"])
                if backends is None:
                    placement_copy.pop("compatible_backends", None)
                else:
                    placement_copy["compatible_backends"] = backends
            entry["placement"] = placement_copy
        else:
            entry.pop("placement", None)

    if "resolved_capabilities" in entry:
        resolved = entry["resolved_capabilities"]
        if isinstance(resolved, dict):
            entry["resolved_capabilities"] = _sanitize_resolved_capabilities(
                cast(dict[str, object], resolved)
            )
        elif resolved is not None:
            entry["resolved_capabilities"] = None

    if "audio" in entry:
        audio = entry["audio"]
        if isinstance(audio, dict):
            entry["audio"] = _sanitize_audio_section(cast(dict[str, object], audio))
        elif audio is not None:
            entry["audio"] = None

    if "capability_claims" in entry:
        entry["capability_claims"] = _sanitize_capability_claims(
            entry["capability_claims"]
        )

    if "engine_support" in entry:
        entry["engine_support"] = _sanitize_engine_support_claims(
            entry["engine_support"]
        )

    if "advisories" in entry:
        entry["advisories"] = _sanitize_advisories(entry["advisories"])

    return entry


def _sanitize_resolved_capabilities(raw: dict[str, object]) -> dict[str, object]:
    """Omit ``null`` values from non-nullable optional resolved capability fields."""
    section = dict(raw)
    if "family" in section and not isinstance(section["family"], str):
        section.pop("family", None)
    for key in _RESOLVED_CAPABILITY_BOOLS:
        if key in section and not isinstance(section[key], bool):
            section.pop(key, None)
    if "audio_response_formats" in section:
        formats = _filter_strings(section["audio_response_formats"])
        if formats is None:
            section.pop("audio_response_formats", None)
        else:
            section["audio_response_formats"] = formats
    default_fmt = section.get("default_audio_response_format")
    if default_fmt is not None and not isinstance(default_fmt, str):
        section["default_audio_response_format"] = None
    return section


def _sanitize_audio_section(raw: dict[str, object]) -> dict[str, object]:
    """Normalize ``audio`` metadata for released mobile non-nullable fields."""
    section = dict(raw)
    for key in _AUDIO_OPTIONAL_BOOLS:
        if key in section and not isinstance(section[key], bool):
            section.pop(key, None)
    for key in ("response_formats", "voices"):
        if key in section:
            strings = _filter_strings(section[key])
            if strings is None:
                section.pop(key, None)
            else:
                section[key] = strings
    if "sample_rates" in section:
        raw_rates = section["sample_rates"]
        if isinstance(raw_rates, list):
            section["sample_rates"] = [
                rate
                for rate in cast(list[object], raw_rates)
                if _is_positive_int(rate)
            ]
        else:
            section.pop("sample_rates", None)
    for nullable_str in ("kind", "default_response_format", "default_voice"):
        val = section.get(nullable_str)
        if val is not None and not isinstance(val, str):
            section[nullable_str] = None
    svl = section.get("supports_voice_listing")
    if svl is not None and not isinstance(svl, bool):
        section["supports_voice_listing"] = None
    return section


def _sanitize_capability_claims(raw: object) -> list[dict[str, object]]:
    """Keep only capability claims valid under the released mobile schema."""
    if not isinstance(raw, list):
        return []
    claims: list[dict[str, object]] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            continue
        claim = dict(cast(dict[str, object], item))
        cap_id = _wire_alias(claim, "capability_id", "capabilityId")
        scope = claim.get("scope")
        status = claim.get("status")
        source = claim.get("source")
        confidence = claim.get("confidence")
        if not (
            _is_nonempty_str(cap_id)
            and _is_nonempty_str(scope)
            and _is_nonempty_str(status)
            and _is_nonempty_str(source)
            and _is_unit_interval_number(confidence)
        ):
            continue
        for alias in ("reviewer_model", "reviewerModel"):
            if alias in claim:
                rv = claim[alias]
                if rv is not None and not _is_nonempty_str(rv):
                    claim[alias] = None
        for alias in (
            "evidence_urls",
            "evidenceUrls",
            "input_modalities",
            "inputModalities",
            "output_modalities",
            "outputModalities",
        ):
            if alias in claim:
                strings = _filter_strings(claim[alias])
                if strings is None:
                    claim.pop(alias, None)
                else:
                    claim[alias] = strings
        if "details" in claim and not isinstance(claim["details"], dict):
            claim.pop("details", None)
        claims.append(claim)
    return claims


def _sanitize_engine_support_claims(raw: object) -> list[dict[str, object]]:
    """Keep only engine-support claims valid under the released mobile schema."""
    if not isinstance(raw, list):
        return []
    claims: list[dict[str, object]] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            continue
        claim = dict(cast(dict[str, object], item))
        if not all(_is_nonempty_str(claim.get(k)) for k in _ENGINE_SUPPORT_REQUIRED_STRINGS):
            continue
        if not isinstance(claim.get("rationale"), str):
            continue
        created_at = _normalize_utc_z_datetime(claim.get("created_at"))
        if created_at is None:
            continue
        claim["created_at"] = created_at
        for key in _ENGINE_SUPPORT_NULLABLE_NONEMPTY:
            if key in claim:
                val = claim[key]
                if val is not None and not _is_nonempty_str(val):
                    claim[key] = None
        if "hardware_classes" in claim:
            classes = _filter_strings(claim["hardware_classes"])
            if classes is None:
                claim.pop("hardware_classes", None)
            else:
                claim["hardware_classes"] = classes
        claims.append(claim)
    return claims


def _sanitize_advisories(raw: object) -> list[dict[str, object]]:
    """Keep only advisories with valid severity and non-empty id/title."""
    if not isinstance(raw, list):
        return []
    advisories: list[dict[str, object]] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            continue
        advisory = dict(cast(dict[str, object], item))
        severity = advisory.get("severity")
        if not (
            _is_nonempty_str(advisory.get("advisory_id"))
            and _is_nonempty_str(advisory.get("title"))
            and isinstance(severity, str)
            and severity in _RELEASED_ADVISORY_SEVERITIES
        ):
            continue
        if "description" in advisory and not isinstance(advisory["description"], str):
            advisory["description"] = ""
        if "active" in advisory and not isinstance(advisory["active"], bool):
            advisory["active"] = True
        ref_url = advisory.get("reference_url")
        if ref_url is not None and not isinstance(ref_url, str):
            advisory["reference_url"] = None
        advisories.append(advisory)
    return advisories


def _sanitize_store_registry(body: dict[str, object]) -> dict[str, object]:
    """Normalize ``/store/registry`` against the released mobile schema."""
    result = dict(body)
    if "cache_inventory" in result:
        inv = result["cache_inventory"]
        if isinstance(inv, dict):
            inv_copy = dict(cast(dict[str, object], inv))
            state = inv_copy.get("state")
            if not isinstance(state, str) or state not in _RELEASED_CACHE_INVENTORY_STATES:
                inv_copy["state"] = "degraded"
            if "store_nodes" in inv_copy:
                nodes = _filter_strings(inv_copy["store_nodes"])
                if nodes is None:
                    inv_copy.pop("store_nodes", None)
                else:
                    inv_copy["store_nodes"] = nodes
            result["cache_inventory"] = inv_copy
        else:
            result.pop("cache_inventory", None)

    raw_entries = result.get("entries")
    if isinstance(raw_entries, list):
        entries: list[object] = []
        for item in cast(list[object], raw_entries):
            if not isinstance(item, dict):
                continue
            sanitized = _sanitize_registry_entry(cast(dict[str, object], item))
            if sanitized is not None:
                entries.append(sanitized)
        result["entries"] = entries
    return result


def _sanitize_registry_entry(raw: dict[str, object]) -> dict[str, object] | None:
    """Normalize one ``/store/registry`` entry."""
    if not isinstance(raw.get("model_id"), str):
        return None
    entry = dict(raw)
    recon = entry.get("reconciliation_state")
    if recon is not None and (
        not isinstance(recon, str) or recon not in _RELEASED_RECONCILIATION_STATES
    ):
        entry.pop("reconciliation_state", None)

    if "cached_on_nodes" in entry and isinstance(entry["cached_on_nodes"], list):
        nodes: list[dict[str, object]] = []
        for raw_node in cast(list[object], entry["cached_on_nodes"]):
            if not isinstance(raw_node, dict):
                continue
            node = dict(cast(dict[str, object], raw_node))
            loc = node.get("location_kind")
            if loc is not None and (
                not isinstance(loc, str) or loc not in _RELEASED_LOCATION_KINDS
            ):
                node.pop("location_kind", None)
            nodes.append(node)
        entry["cached_on_nodes"] = nodes

    if "advisories" in entry:
        entry["advisories"] = _sanitize_advisories(entry["advisories"])

    if "installed_card" in entry:
        ic = entry["installed_card"]
        if isinstance(ic, dict):
            entry["installed_card"] = _sanitize_installed_card(
                cast(dict[str, object], ic)
            )
        elif ic is not None:
            entry["installed_card"] = None
    return entry


def _sanitize_installed_card(raw: dict[str, object]) -> dict[str, object] | None:
    """Normalize one ``installed_card`` record inside ``/store/registry``."""
    card = dict(raw)
    if not (
        isinstance(card.get("installed_identity"), str)
        and isinstance(card.get("artifact_model_id"), str)
    ):
        return None
    verification = card.get("verification")
    if not isinstance(verification, str) or verification not in _RELEASED_VERIFICATIONS:
        card["verification"] = "unresolved"
    raw_mc = card.get("model_card")
    if not isinstance(raw_mc, dict):
        return None
    sanitized_mc = _sanitize_installed_model_card(cast(dict[str, object], raw_mc))
    if sanitized_mc is None:
        return None
    card["model_card"] = sanitized_mc
    for opt_str in ("artifact_role", "artifact_repository", "artifact_format", "quantization"):
        if opt_str in card and not isinstance(card[opt_str], str):
            card.pop(opt_str, None)
    return card


def _sanitize_installed_model_card(raw: dict[str, object]) -> dict[str, object] | None:
    """Normalize ``installed_card.model_card`` across snake_case and camelCase keys."""
    if not isinstance(_wire_alias(raw, "model_id", "modelId"), str):
        return None
    mc = dict(raw)
    for key in ("registry_provenance", "registryProvenance"):
        if key in mc:
            prov = mc[key]
            if prov is not None and (
                not isinstance(prov, str) or prov not in _RELEASED_PROVENANCES
            ):
                mc[key] = None
    for key in ("registry_architecture", "registryArchitecture"):
        if key in mc:
            arch = mc[key]
            if arch is not None and not _is_nonempty_str(arch):
                mc[key] = None
    for key in _INSTALLED_CARD_OPTIONAL_STRINGS:
        if key in mc and not isinstance(mc[key], str):
            mc.pop(key, None)
    for key in _INSTALLED_CARD_OPTIONAL_STRING_LISTS:
        if key in mc:
            strings = _filter_strings(mc[key])
            if strings is None:
                mc.pop(key, None)
            else:
                mc[key] = strings
    for key in ("context_length", "contextLength"):
        if key in mc and not _is_nonnegative_int(mc[key]):
            mc.pop(key, None)
    for key in ("is_custom", "isCustom"):
        if key in mc and not isinstance(mc[key], bool):
            mc.pop(key, None)
    for key in ("artifact_bundle", "artifactBundle"):
        if key in mc and mc[key] is not None:
            mc[key] = _sanitize_artifact_bundle(mc[key])
    for key in ("registry_capability_claims", "registryCapabilityClaims"):
        if key in mc:
            mc[key] = _sanitize_capability_claims(mc[key])
    return mc


def _sanitize_artifact_bundle(raw: object) -> dict[str, object] | None:
    """Keep an artifact bundle only if it satisfies released mobile constraints."""
    if not isinstance(raw, dict):
        return None
    bundle = dict(cast(dict[str, object], raw))
    bundle_id = _wire_alias(bundle, "bundle_id", "bundleId")
    download_size = _wire_alias(bundle, "download_size", "downloadSize")
    raw_files = bundle.get("files")
    if not (
        _is_nonempty_str(bundle_id)
        and _is_positive_int(download_size)
        and isinstance(raw_files, list)
    ):
        return None
    files: list[dict[str, object]] = []
    for raw_file in cast(list[object], raw_files):
        if not isinstance(raw_file, dict):
            continue
        fdict = dict(cast(dict[str, object], raw_file))
        fpath = fdict.get("path")
        fsize = _wire_alias(fdict, "size_bytes", "sizeBytes")
        if _is_nonempty_str(fpath) and _is_nonnegative_int(fsize):
            files.append(fdict)
    if not files:
        return None
    bundle["files"] = files
    if "root" in bundle and bundle["root"] is not None and not _is_nonempty_str(bundle["root"]):
        bundle["root"] = None
    return bundle


def _sanitize_store_storage(body: dict[str, object]) -> dict[str, object]:
    """Normalize ``/store/storage`` staged model entries."""
    raw_staged = body.get("stagedModels")
    if not isinstance(raw_staged, list):
        return body
    staged: list[object] = []
    for item in cast(list[object], raw_staged):
        if not isinstance(item, dict):
            continue
        entry = dict(cast(dict[str, object], item))
        ver = entry.get("verificationState")
        if ver is not None and (not isinstance(ver, str) or ver not in _RELEASED_VERIFICATIONS):
            entry["verificationState"] = None
        loc = entry.get("locationKind")
        if loc is not None and (not isinstance(loc, str) or loc not in _RELEASED_LOCATION_KINDS):
            entry.pop("locationKind", None)
        staged.append(entry)
    return {**body, "stagedModels": staged}


def _sanitize_state(body: dict[str, object]) -> dict[str, object]:
    """Normalize ``/state`` ``instanceFailures`` against the released mobile schema."""
    raw_failures = body.get("instanceFailures")
    if not isinstance(raw_failures, list):
        return body
    failures: list[dict[str, object]] = []
    for item in cast(list[object], raw_failures):
        if not isinstance(item, dict):
            continue
        failure = dict(cast(dict[str, object], item))
        recorded_at = _normalize_utc_z_datetime(failure.get("recordedAt"))
        affected = _filter_strings(failure.get("affectedNodeIds"))
        if not (
            _is_nonempty_str(failure.get("instanceId"))
            and _is_nonempty_str(failure.get("modelId"))
            and _is_nonempty_str(failure.get("errorCode"))
            and _is_nonempty_str(failure.get("errorMessage"))
            and recorded_at is not None
            and affected is not None
        ):
            continue
        failure["recordedAt"] = recorded_at
        failure["affectedNodeIds"] = affected
        sys_role = failure.get("systemRole")
        if sys_role is not None and not _is_nonempty_str(sys_role):
            failure["systemRole"] = None
        failures.append(failure)
    return {**body, "instanceFailures": failures}


def _wire_alias(record: dict[str, object], canonical: str, alias: str) -> object:
    """Read a wire field preferring the canonical snake_case name."""
    if canonical in record:
        return record[canonical]
    return record.get(alias)


def _filter_strings(value: object) -> list[str] | None:
    """Return all string elements from a list, or ``None`` if not a list."""
    if not isinstance(value, list):
        return None
    return [item for item in cast(list[object], value) if isinstance(item, str)]


def _is_nonempty_str(value: object) -> bool:
    """Return whether ``value`` is a non-empty string."""
    return isinstance(value, str) and len(value) > 0


def _is_nonnegative_int(value: object) -> bool:
    """Return whether ``value`` is a non-negative integer (excluding booleans)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: object) -> bool:
    """Return whether ``value`` is a positive integer (excluding booleans)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_unit_interval_number(value: object) -> bool:
    """Return whether ``value`` is a real number in ``[0, 1]``."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0.0 <= float(value) <= 1.0
    )


def _normalize_utc_z_datetime(value: object) -> str | None:
    """Normalize an ISO-8601 datetime string to UTC ``Z`` form for Zod ``datetime()``."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
