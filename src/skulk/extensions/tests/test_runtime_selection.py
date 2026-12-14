"""Stopped-owner activation, explicit rollback and interrupted local recovery."""

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import JsonValue

from skulk.extensions.runtime_artifacts import QualifiedHost
from skulk.extensions.runtime_files import RuntimeLock, read_private, write_private
from skulk.extensions.runtime_integrity import generation_directory
from skulk.extensions.runtime_selection import (
    RuntimeSelector,
    SelectionOperation,
    configuration_schema_compatible,
)
from skulk.extensions.tests.test_runtime_install import artifacts


async def test_selection_preserves_state_and_requires_explicit_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upgrades, rollback, revocation and duplicate IDs never discard logical state."""
    key = Ed25519PrivateKey.generate()
    first, trust, host = artifacts(tmp_path / "first", signing_key=key)
    second, _, _ = artifacts(
        tmp_path / "second",
        signing_key=key,
        sequence=2,
        permissions=("local synthetic operation", "another operation"),
    )
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    selector = RuntimeSelector(tmp_path / "installed")
    write_private(
        selector.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    write_private(selector.root / "identity", b"retained identity")
    write_private(selector.root / "receipts", b"retained cleanup obligation")
    stage_one = await selector.installer.stage(first, tmp_path / "first")
    stage_two = await selector.installer.stage(second, tmp_path / "second")
    owner = RuntimeLock(selector.root, "supervisor.lock")
    try:
        with pytest.raises(BlockingIOError):
            await selector.activate(stage_one.runtime_digest, expected_revision=0)
    finally:
        owner.close()
    assert selector.current() is None
    activated = await selector.activate(stage_one.runtime_digest, expected_revision=0)
    assert activated.state == "complete"
    with pytest.raises(ValueError, match="permissions"):
        await selector.activate(stage_two.runtime_digest, expected_revision=1)
    upgraded = await selector.activate(
        stage_two.runtime_digest,
        expected_revision=1,
        accept_permissions=True,
    )
    with pytest.raises(ValueError, match="rollback"):
        await selector.activate(stage_one.runtime_digest, expected_revision=2)
    rolled_back = await selector.activate(
        stage_one.runtime_digest,
        expected_revision=2,
        rollback=True,
    )
    assert rolled_back.selection.highest_sequence == 2
    assert rolled_back.selection.sequence == 1
    with pytest.raises(ValueError, match="rollback"):
        await selector.activate(stage_one.runtime_digest, expected_revision=3)
    assert (
        await selector.activate(
            stage_two.runtime_digest,
            expected_revision=1,
            operation_id=upgraded.operation_id,
            accept_permissions=True,
        )
        == upgraded
    )
    assert selector.current() == rolled_back.selection
    with pytest.raises(ValueError, match="revision"):
        selector.disable(expected_revision=2)
    revoked = trust.model_copy(
        update={"revision": 2, "revoked_artifacts": (stage_one.runtime_digest,)}
    )
    write_private(
        selector.root / "publisher-trust.json", revoked.model_dump_json().encode()
    )
    disabled = selector.disable(expected_revision=3)
    assert not disabled.selection.enabled
    legacy = disabled.model_dump_json()
    assert "verify_runtime" not in legacy
    assert SelectionOperation.model_validate_json(legacy) == disabled
    assert selector.current() == disabled.selection
    assert read_private(selector.root / "identity") == b"retained identity"
    assert read_private(selector.root / "receipts") == b"retained cleanup obligation"
    assert (generation_directory(selector.root, stage_one.runtime_digest)).is_dir()


@pytest.mark.parametrize("fault", ["before_publish", "after_publish"])
async def test_interrupted_selection_recovers_exact_local_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Recover across the atomic publication boundary without repeating acquisition."""
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    selector = RuntimeSelector(tmp_path / "installed")
    write_private(
        selector.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    staged = await selector.installer.stage(metadata, source)
    identifier = "a" * 32

    def fail_write(path: Path, value: bytes) -> None:
        if path == selector.root / "runtime-selection.json":
            raise OSError("synthetic disk failure")
        write_private(path, value)

    def fail_unlink(path: Path) -> None:
        raise OSError("synthetic directory sync failure")

    with monkeypatch.context() as failure:
        if fault == "before_publish":
            failure.setattr(
                "skulk.extensions.runtime_selection.write_private", fail_write
            )
        else:
            failure.setattr(
                "skulk.extensions.runtime_selection._remove_private", fail_unlink
            )
        with pytest.raises(OSError):
            await selector.activate(
                staged.runtime_digest, expected_revision=0, operation_id=identifier
            )
    assert selector.operation(identifier).state == "recovery_required"
    assert (selector.current() is None) == (fault == "before_publish")
    with pytest.raises(ValueError, match="recovery"):
        await selector.activate(
            staged.runtime_digest, expected_revision=0, operation_id=identifier
        )
    recovered = await selector.recover()
    assert recovered.state == "complete"
    assert recovered.operation_id == identifier
    assert recovered.selection.revision == 1
    assert selector.current() == recovered.selection
    assert not selector.pending.exists()


@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_disable_withdraws_revoked_interrupted_initial_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: bool, enabled: bool
) -> None:
    """An explicit stopped-state withdrawal never has to execute revoked code."""
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    selector = RuntimeSelector(tmp_path / "installed")
    write_private(
        selector.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    write_private(selector.root / "receipts", b"synthetic outstanding cleanup")
    staged = await selector.installer.stage(metadata, source)
    original_id, disable_id = "d" * 32, "e" * 32

    def fail_selection(path: Path, content: bytes) -> None:
        if path == selector.root / "runtime-selection.json":
            if published:
                write_private(path, content)
            raise OSError("interrupted publication")
        write_private(path, content)

    with monkeypatch.context() as failure:
        failure.setattr(
            "skulk.extensions.runtime_selection.write_private", fail_selection
        )
        with pytest.raises(OSError):
            await selector.activate(
                staged.runtime_digest,
                expected_revision=0,
                operation_id=original_id,
                enabled=enabled,
            )
    revoked = trust.model_copy(
        update={"revision": 2, "revoked_artifacts": (staged.runtime_digest,)}
    )
    write_private(
        selector.root / "publisher-trust.json", revoked.model_dump_json().encode()
    )
    with pytest.raises(ValueError, match="revocation"):
        await selector.recover()
    expected_revision = 1 if published else 0
    with pytest.raises(ValueError, match="identity"):
        selector.disable(expected_revision=expected_revision, operation_id=original_id)
    with pytest.raises(ValueError, match="revision"):
        selector.disable(
            expected_revision=expected_revision + 1, operation_id=disable_id
        )
    owner = RuntimeLock(selector.root, "supervisor.lock")
    try:
        with pytest.raises(BlockingIOError):
            selector.disable(
                expected_revision=expected_revision, operation_id=disable_id
            )
    finally:
        owner.close()
    # A second filesystem interruption must retain the new disable intent, not
    # resurrect the revoked activation when the process restarts.
    with monkeypatch.context() as failure:
        failure.setattr(
            "skulk.extensions.runtime_selection.write_private", fail_selection
        )
        with pytest.raises(OSError):
            selector.disable(
                expected_revision=expected_revision, operation_id=disable_id
            )
    pending = SelectionOperation.model_validate_json(read_private(selector.pending))
    assert pending.operation_id == disable_id
    assert pending.withdraws_operation_id == original_id
    assert not pending.selection.enabled
    recovered = await selector.recover()
    assert recovered.state == "complete"
    assert not recovered.selection.enabled
    assert selector.operation(original_id).state == (
        "complete" if published else "superseded"
    )
    assert (
        selector.disable(expected_revision=expected_revision, operation_id=disable_id)
        == recovered
    )
    assert read_private(selector.root / "receipts") == b"synthetic outstanding cleanup"
    assert (generation_directory(selector.root, staged.runtime_digest)).is_dir()
    assert not selector.pending.exists()


async def test_recovery_accepts_a_selection_journaled_under_the_legacy_platform_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pending selection from before the family was derived still recovers.

    It stores the old Ubuntu label; the same host now measures as
    linux-glibc-x86_64. Exact host equality refused that compatible generation
    even though verification treats the two names as equivalent.
    """
    source = tmp_path / "source"
    metadata, trust, legacy_host = artifacts(source, platform="ubuntu-24.04-x86_64")
    monkeypatch.setattr(
        "skulk.extensions.runtime_install.measure_host", lambda: legacy_host
    )
    selector = RuntimeSelector(tmp_path / "installed")
    write_private(
        selector.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    staged = await selector.installer.stage(metadata, source)

    def fail_write(path: Path, value: bytes) -> None:
        if path == selector.root / "runtime-selection.json":
            raise OSError("synthetic disk failure")
        write_private(path, value)

    with monkeypatch.context() as failure:
        failure.setattr("skulk.extensions.runtime_selection.write_private", fail_write)
        with pytest.raises(OSError):
            await selector.activate(staged.runtime_digest, expected_revision=0)
    assert selector.pending.exists()
    derived_host = QualifiedHost(
        "linux-glibc-x86_64",
        legacy_host.python_version,
        legacy_host.skulk_version,
        legacy_host.skulk_build_sha256,
    )
    monkeypatch.setattr(
        "skulk.extensions.runtime_install.measure_host", lambda: derived_host
    )
    recovered = await selector.recover()
    assert recovered.state == "complete"
    assert not selector.pending.exists()


SETTINGS: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "region": {"type": "string", "enum": ["one", "two"]},
        "limit": {"type": "integer", "minimum": 60, "default": 7200},
    },
    "required": ["region"],
    "additionalProperties": False,
}


def _settings(**changes: JsonValue) -> dict[str, JsonValue]:
    """SETTINGS with its properties replaced or extended by ``changes``."""
    properties = SETTINGS["properties"]
    assert isinstance(properties, dict)
    return {**SETTINGS, "properties": {**properties, **changes}}


@pytest.mark.parametrize(
    ("candidate", "compatible"),
    [
        (SETTINGS, True),
        ({**SETTINGS, "description": "Where and how long."}, True),
        (
            _settings(
                limit={
                    "type": "integer",
                    "minimum": 60,
                    "default": 86400,
                    "description": "The longest the release allows.",
                }
            ),
            True,
        ),
        (_settings(note={"type": "string"}), True),
        ({**SETTINGS, "required": []}, True),
        (_settings(region={"type": "string", "enum": ["one", "two", "three"]}), False),
        (_settings(limit={"type": "integer", "minimum": 30, "default": 7200}), False),
        (_settings(limit={"type": "number", "minimum": 60}), False),
        ({**SETTINGS, "required": ["region", "limit"]}, False),
        (
            {
                **SETTINGS,
                "properties": {"region": {"type": "string", "enum": ["one", "two"]}},
            },
            False,
        ),
        ({**_settings(note={"type": "string"}), "additionalProperties": True}, False),
    ],
)
def test_a_settings_schema_is_compatible_only_when_it_still_accepts_every_setting(
    candidate: dict[str, JsonValue], compatible: bool
) -> None:
    """Rewording, new defaults, optional additions and relaxed requirements carry;
    any changed constraint, new requirement, removal or opened object does not."""
    assert configuration_schema_compatible(SETTINGS, candidate) is compatible


def _with(keywords: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """SETTINGS with top-level keywords added or replaced."""
    return {**SETTINGS, **keywords}


_NESTED: dict[str, JsonValue] = {
    "type": "object",
    "properties": {"size": {"type": "integer"}},
}


@pytest.mark.parametrize(
    ("installed", "candidate", "compatible"),
    [
        # Under not, accepting more refuses more: a dropped nested requirement
        # makes the whole schema stricter, while wording stays free.
        (
            _with({"not": {"required": ["region", "limit"]}}),
            _with({"not": {"required": ["region"]}}),
            False,
        ),
        (
            _with({"not": {"required": ["limit"]}}),
            _with({"not": {"required": ["limit"], "description": "Never both."}}),
            True,
        ),
        # A wider oneOf branch can make a stored value match two branches.
        (
            _with(
                {"oneOf": [{"required": ["region", "limit"]}, {"required": ["note"]}]}
            ),
            _with({"oneOf": [{"required": ["region"]}, {"required": ["note"]}]}),
            False,
        ),
        # A wider if condition routes more stored values into then.
        (
            _with(
                {
                    "if": {"required": ["region", "limit"]},
                    "then": {"required": ["note"]},
                }
            ),
            _with({"if": {"required": ["region"]}, "then": {"required": ["note"]}}),
            False,
        ),
        # anyOf and allOf branches widen their parent.
        (
            _with(
                {"anyOf": [{"required": ["region", "limit"]}, {"required": ["note"]}]}
            ),
            _with({"anyOf": [{"required": ["region"]}, {"required": ["note"]}]}),
            True,
        ),
        (
            _with({"allOf": [{"required": ["region", "limit"]}]}),
            _with({"allOf": [{"required": ["region"]}]}),
            True,
        ),
        # A pattern may already admit the key a new property starts constraining.
        (
            _with({"patternProperties": {"^x_": {"type": "string"}}}),
            {
                **_settings(x_mode={"type": "string", "enum": ["fast"]}),
                "patternProperties": {"^x_": {"type": "string"}},
            },
            False,
        ),
        # A reference can reach a definition from any keyword: wording may
        # change, structure may not, and a new definition is unreachable.
        (
            _with({"$defs": {"Nested": _NESTED}}),
            _with({"$defs": {"Nested": {**_NESTED, "title": "Nested"}}}),
            True,
        ),
        (
            _with({"$defs": {"Nested": {**_NESTED, "required": ["size"]}}}),
            _with({"$defs": {"Nested": _NESTED}}),
            False,
        ),
        (
            SETTINGS,
            {
                **_settings(nested={"$ref": "#/$defs/Nested"}),
                "$defs": {"Nested": _NESTED},
            },
            True,
        ),
    ],
)
def test_only_widening_keywords_carry_a_loosened_subschema(
    installed: dict[str, JsonValue],
    candidate: dict[str, JsonValue],
    compatible: bool,
) -> None:
    """Loosening under not, oneOf, if, patterns or definitions still needs migration."""
    assert configuration_schema_compatible(installed, candidate) is compatible


def test_a_property_added_to_an_open_object_is_not_compatible() -> None:
    """Stored settings may already hold the key, so the new schema could refuse it."""
    open_settings = {**SETTINGS, "additionalProperties": True}
    extended = {**_settings(note={"type": "string"}), "additionalProperties": True}
    assert not configuration_schema_compatible(open_settings, extended)
    assert configuration_schema_compatible(None, None)
    assert not configuration_schema_compatible(None, SETTINGS)


async def test_a_compatible_settings_schema_upgrades_in_place_at_protocol_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only owners that carry settings may change the schema without migration."""
    key = Ed25519PrivateKey.generate()
    reworded = _settings(
        limit={"type": "integer", "minimum": 60, "default": 86400},
        note={"type": "string"},
        region={
            "anyOf": [{"type": "string", "enum": ["one", "two"]}, {"type": "null"}],
            "x-skulk-advanced": True,
        },
    )
    reworded["x-skulk-setup-credentials"] = ["connection-key"]
    releases = {
        name: artifacts(
            tmp_path / name,
            signing_key=key,
            sequence=sequence,
            manifest_extra={"protocol": protocol, "configuration_schema": schema},
        )
        for name, sequence, protocol, schema in (
            ("first", 1, 3, SETTINGS),
            ("previous-owner", 2, 2, reworded),
            ("reworded", 3, 3, reworded),
            ("retyped", 4, 3, _settings(limit={"type": "string"})),
        )
    }
    _, trust, host = releases["first"]
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    selector = RuntimeSelector(tmp_path / "installed")
    write_private(
        selector.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    staged = {
        name: await selector.installer.stage(metadata, tmp_path / name)
        for name, (metadata, _, _) in releases.items()
    }
    await selector.activate(staged["first"].runtime_digest, expected_revision=0)
    with pytest.raises(ValueError, match="configuration schema requires migration"):
        await selector.activate(
            staged["previous-owner"].runtime_digest, expected_revision=1
        )
    upgraded = await selector.activate(
        staged["reworded"].runtime_digest, expected_revision=1
    )
    assert upgraded.selection.configuration_schema == reworded
    with pytest.raises(ValueError, match="configuration schema requires migration"):
        await selector.activate(staged["retyped"].runtime_digest, expected_revision=2)


async def test_dates_gate_a_new_release_but_never_re_enabling_the_selected_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After every date passes, the selected release re-enables; an update is refused."""
    key = Ed25519PrivateKey.generate()
    first, trust, host = artifacts(tmp_path / "first", signing_key=key)
    second, _, _ = artifacts(tmp_path / "second", signing_key=key, sequence=2)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    selector = RuntimeSelector(tmp_path / "installed")
    write_private(
        selector.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    stage_one = await selector.installer.stage(first, tmp_path / "first")
    stage_two = await selector.installer.stage(second, tmp_path / "second")
    await selector.activate(stage_one.runtime_digest, expected_revision=0)
    selector.disable(expected_revision=1)
    assert not selector.introduces(stage_one.runtime_digest)
    assert selector.introduces(stage_two.runtime_digest)

    later = time.time() + 7200
    monkeypatch.setattr(
        "skulk.extensions.runtime_install.time", SimpleNamespace(time=lambda: later)
    )
    with pytest.raises(ValueError, match="trust refused"):
        await selector.preview(
            stage_two.runtime_digest, expected_revision=2, operation_id="b" * 32
        )
    with pytest.raises(ValueError, match="trust refused"):
        await selector.activate(stage_two.runtime_digest, expected_revision=2)
    re_enabled = await selector.activate(stage_one.runtime_digest, expected_revision=2)
    assert re_enabled.state == "complete"
    assert re_enabled.selection.enabled
    assert selector.current() == re_enabled.selection


@pytest.mark.parametrize(
    ("candidate", "compatible"),
    [
        ({"anyOf": [{"type": "string", "pattern": "^safe$"}, {"type": "null"}]}, True),
        (
            {
                "anyOf": [{"type": "null"}, {"type": "string", "pattern": "^safe$"}],
                "x-skulk-advanced": True,
            },
            True,
        ),
        (
            {"anyOf": [{"type": "string", "pattern": "^different$"}, {"type": "null"}]},
            False,
        ),
        (
            {
                "anyOf": [{"type": "string", "pattern": "^safe$"}, {"type": "null"}],
                "maxLength": 1,
            },
            False,
        ),
        ({"oneOf": [{"type": "string", "pattern": "^safe$"}, {"type": "null"}]}, False),
        (
            {
                "anyOf": [{"type": "string", "pattern": "^safe$"}, {"type": "null"}],
                "x-unknown-constraint": True,
            },
            False,
        ),
    ],
)
def test_nullable_scalar_preserves_the_entire_original_constraint(
    candidate: dict[str, JsonValue], compatible: bool
) -> None:
    original: dict[str, JsonValue] = {"type": "string", "pattern": "^safe$"}
    assert configuration_schema_compatible(original, candidate) is compatible
    assert not configuration_schema_compatible(candidate, original)
    # Negation and exclusive alternatives reverse or invalidate the widening.
    for keyword in ("not", "if"):
        assert not configuration_schema_compatible(
            {keyword: original}, {keyword: candidate}
        )
    assert not configuration_schema_compatible(
        {"oneOf": [original]}, {"oneOf": [candidate]}
    )


def test_known_dashboard_annotations_do_not_change_configuration_admission() -> None:
    candidate: dict[str, JsonValue] = {
        **SETTINGS,
        "x-skulk-setup-credentials": ["connection-key"],
        "x-skulk-guided": True,
        "x-skulk-unit": "seconds",
    }
    assert configuration_schema_compatible(SETTINGS, candidate)
    assert configuration_schema_compatible(candidate, SETTINGS)
    assert not configuration_schema_compatible(
        SETTINGS, {**SETTINGS, "x-unknown": True}
    )
