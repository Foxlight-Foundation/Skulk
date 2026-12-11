"""Generic signed runtime staging with real offline pip and durable refusal evidence."""

import asyncio
import hashlib
import importlib.metadata
import io
import json
import sqlite3
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import JsonValue, TypeAdapter

from skulk.extensions.runtime_artifacts import (
    QualifiedHost,
    RuntimeTrust,
    canonical_json,
    family_operating_system,
    verified_artifacts,
    verify_runtime,
)
from skulk.extensions.runtime_files import (
    private_directory,
    read_private,
    write_private,
)
from skulk.extensions.runtime_install import RuntimeInstaller
from skulk.extensions.runtime_integrity import (
    RuntimePathTooLongError,
    _paths_are_limited,  # pyright: ignore[reportPrivateUsage]
    claim_generation,
    generation_directory,
    runtime_path_excess,
    verify_installed_runtime,
)


def artifacts(
    directory: Path,
    *,
    dependency: str | None = None,
    sequence: int = 1,
    owner_entrypoint: bool = True,
    owner_source: str = "print('owner fixture')\n",
    setup_source: str | None = None,
    management_source: str | None = None,
    signing_key: Ed25519PrivateKey | None = None,
    permissions: tuple[str, ...] = ("local synthetic operation",),
    launcher: bool = False,
    duplicate_launcher: bool = False,
    platform: str = "macos-arm64",
    runtime_protocol: int = 2,
    application_roots: tuple[str, ...] | None = None,
    unrelated_wheel: bool = False,
    release_protocol: int = 1,
    bundle_id: str = "example.plugin",
    manifest_extra: dict[str, JsonValue] | None = None,
) -> tuple[bytes, RuntimeTrust, QualifiedHost]:
    """Create an independently signed generic package with no private SDK metadata."""
    private_directory(directory)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        prefix = "example_dep-1.0.dist-info/"
        files = {
            "example_dep/__init__.py": "VALUE = 7\n",
            prefix
            + "METADATA": "Metadata-Version: 2.1\nName: example-dep\nVersion: 1.0\n"
            + (f"Requires-Dist: {dependency}\n" if dependency else ""),
            prefix
            + "WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        if launcher:
            # A wheel that declares the owner launcher lets the bundle omit the
            # fixed shim; the launcher then comes from signed, pinned bytes.
            files[prefix + "entry_points.txt"] = (
                "[skulk.capability_runtime]\n"
                "owner = example_dep:main\n"
                "manage = example_dep:main\n"
                "setup = example_dep:main\n"
            )
        files[prefix + "RECORD"] = (
            "".join(f"{name},,\n" for name in files) + prefix + "RECORD,,\n"
        )
        for name, content in files.items():
            archive.writestr(name, content)
    wheel = buffer.getvalue()
    extra: bytes | None = None
    if duplicate_launcher or unrelated_wheel:
        # A second signed wheel claiming the same launcher: metadata order,
        # not the signature, would decide which owner starts.
        dup = io.BytesIO()
        dup_prefix = "example_dup-1.0.dist-info/"
        dup_files = {
            "example_dup/__init__.py": "",
            dup_prefix
            + "METADATA": "Metadata-Version: 2.1\nName: example-dup\nVersion: 1.0\n",
            dup_prefix
            + "WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        if duplicate_launcher:
            dup_files[dup_prefix + "entry_points.txt"] = (
                "[skulk.capability_runtime]\nowner = example_dup:main\n"
            )
        dup_files[dup_prefix + "RECORD"] = (
            "".join(f"{name},,\n" for name in dup_files) + dup_prefix + "RECORD,,\n"
        )
        with zipfile.ZipFile(dup, "w") as archive:
            for name, content in dup_files.items():
                archive.writestr(name, content)
        extra = dup.getvalue()
    bundle_buffer = io.BytesIO()
    with zipfile.ZipFile(bundle_buffer, "w") as archive:
        archive.writestr(
            "__owner__.py" if owner_entrypoint else "__main__.py",
            owner_source,
        )
        if setup_source is not None:
            archive.writestr("__setup__.py", setup_source)
        if management_source is not None:
            archive.writestr("__manage__.py", management_source)
    bundle = bundle_buffer.getvalue()
    write_private(directory / "bundle.pyz", bundle)
    filename = "example_dep-1.0-py3-none-any.whl"
    write_private(directory / filename, wheel)
    inventory: dict[str, JsonValue] = {"example-dep": "1.0"}
    wheel_claims: list[JsonValue] = [
        {
            "filename": filename,
            "sha256": hashlib.sha256(wheel).hexdigest(),
            "size": len(wheel),
        }
    ]
    if extra is not None:
        dup_name = "example_dup-1.0-py3-none-any.whl"
        write_private(directory / dup_name, extra)
        inventory["example-dup"] = "1.0"
        wheel_claims.append(
            {
                "filename": dup_name,
                "sha256": hashlib.sha256(extra).hexdigest(),
                "size": len(extra),
            }
        )
    now = int(time.time())
    host = QualifiedHost(platform, "3.13.13", "1.5.2", "a" * 64)
    key = signing_key or Ed25519PrivateKey.generate()
    trust = RuntimeTrust(
        revision=1,
        expires_at=now + 3600,
        publishers={"fixture": key.public_key().public_bytes_raw().hex()},
    )
    payload: dict[str, JsonValue] = {
        "protocol": runtime_protocol,
        "implementation": "cpython",
        "platform": host.platform,
        "release": {
            "protocol": release_protocol,
            "publisher": "fixture",
            "sequence": sequence,
            "created_at": now - 1,
            "expires_at": now + 3600,
            "artifact_name": "bundle.pyz",
            "artifact_size": len(bundle),
            "manifest": {
                "bundle_id": bundle_id,
                "bundle_version": "1.0.0",
                "skulk_requires": "==1.5.2",
                "executable": "bundle.pyz",
                "executable_sha256": hashlib.sha256(bundle).hexdigest(),
                "plugin_specific_policy": {"opaque": True},
                **(manifest_extra or {}),
            },
            "platforms": [family_operating_system(platform)],
            "python_requires": "==3.13.*",
            "skulk_build_sha256": host.skulk_build_sha256,
            "dependency_lock_sha256": hashlib.sha256(
                canonical_json(inventory)
            ).hexdigest(),
            "state_schema": "example.v1",
            "compatible_state_schemas": [],
            "permissions": list(permissions),
        },
        "wheels": wheel_claims,
    }
    if runtime_protocol == 3 or application_roots is not None:
        payload["application_roots"] = list(
            ("example-dep",) if application_roots is None else application_roots
        )
    signed = canonical_json(
        {"runtime": payload, "signature": key.sign(canonical_json(payload)).hex()}
    )
    return signed, trust, host


@pytest.mark.parametrize(
    "fault", ["signature", "expired", "revoked", "skulk", "platform", "python"]
)
def test_generic_runtime_refuses_untrusted_or_incompatible(
    tmp_path: Path, fault: str
) -> None:
    """Authenticated claims gate platform, Python and Skulk version before execution."""
    metadata, trust, host = artifacts(tmp_path)
    now = int(time.time())
    if fault == "signature":
        metadata = metadata.replace(
            b"local synthetic operation", b"other synthetic operation"
        )
    elif fault == "expired":
        now += 7200
    elif fault == "revoked":
        digest = verify_runtime(metadata, trust, host, now=now).digest
        trust = trust.model_copy(update={"revoked_artifacts": (digest,)})
    elif fault == "skulk":
        host = replace(host, skulk_version="1.6.0")
    elif fault == "platform":
        host = replace(host, platform="ubuntu-24.04-x86_64")
    else:
        host = replace(host, python_version="3.14.0")
    with pytest.raises(ValueError):
        verify_runtime(metadata, trust, host, now=now)


@pytest.mark.parametrize(
    "published", ["macos-arm64", "linux-glibc-x86_64", "ubuntu-24.04-x86_64"]
)
@pytest.mark.parametrize("windows", ["windows-x86_64", "windows-aarch64"])
def test_no_published_release_installs_on_a_windows_host(
    tmp_path: Path, published: str, windows: str
) -> None:
    """POSIX-only releases remain refused on Windows hosts."""
    metadata, trust, host = artifacts(tmp_path, platform=published)
    now = int(time.time())
    assert verify_runtime(metadata, trust, host, now=now).digest
    with pytest.raises(ValueError, match="compatibility"):
        verify_runtime(metadata, trust, replace(host, platform=windows), now=now)


def test_windows_release_installs_only_on_matching_windows_host(
    tmp_path: Path,
) -> None:
    """A release published for windows-x86_64 admits only windows-x86_64."""
    metadata, trust, host = artifacts(tmp_path, platform="windows-x86_64")
    now = int(time.time())
    assert verify_runtime(metadata, trust, host, now=now).digest
    for other in ("windows-aarch64", "macos-arm64", "linux-glibc-x86_64"):
        with pytest.raises(ValueError, match="compatibility"):
            verify_runtime(metadata, trust, replace(host, platform=other), now=now)


def test_a_skulk_update_keeps_an_installed_release_running(tmp_path: Path) -> None:
    """A release declares Skulk versions, not one build: an update stays inside it."""
    metadata, trust, host = artifacts(
        tmp_path, manifest_extra={"skulk_requires": ">=1.5.2,<2"}
    )
    now = int(time.time())
    updated = replace(host, skulk_version="1.9.4", skulk_build_sha256="f" * 64)
    assert verify_runtime(metadata, trust, updated, now=now).digest
    with pytest.raises(ValueError):
        verify_runtime(
            metadata, trust, replace(updated, skulk_version="2.0.0"), now=now
        )


@pytest.mark.parametrize(
    "roots",
    [
        (),
        ("missing",),
        ("example-dep", "example-dep"),
        ("Bad_Name",),
        ("example-dep[extra]",),
        tuple(f"root-{index}" for index in range(9)),
    ],
)
def test_v3_requires_bounded_unique_present_application_roots(
    tmp_path: Path, roots: tuple[str, ...]
) -> None:
    """Signed metadata cannot omit roots or grant unbounded dependency authority."""
    metadata, trust, host = artifacts(
        tmp_path, runtime_protocol=3, application_roots=roots
    )
    with pytest.raises(ValueError):
        verify_runtime(metadata, trust, host, now=int(time.time()))


def test_v2_keeps_original_wire_shape(tmp_path: Path) -> None:
    """Legacy records remain valid and cannot acquire unsigned new-version claims."""
    metadata, trust, host = artifacts(tmp_path, application_roots=("example-dep",))
    with pytest.raises(ValueError, match="v2"):
        verify_runtime(metadata, trust, host, now=int(time.time()))
    original, trust, host = artifacts(tmp_path / "legacy")
    runtime = verify_runtime(original, trust, host, now=int(time.time()))
    claims = TypeAdapter(dict[str, JsonValue]).validate_python(
        runtime.claims.model_dump(mode="json"), strict=True
    )
    assert claims["application_roots"] == []
    assert b"application_roots" not in runtime.payload


@pytest.mark.parametrize("protocol", [2, 3])
def test_v3_refuses_unreachable_packages_without_changing_v2(
    tmp_path: Path, protocol: int
) -> None:
    """V3's graph is exact while legacy admission continues to read existing bytes."""
    metadata, trust, host = artifacts(
        tmp_path, runtime_protocol=protocol, unrelated_wheel=True
    )
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    if protocol == 3:
        with pytest.raises(ValueError, match="undeclared"):
            verified_artifacts(runtime, tmp_path)
    else:
        assert len(verified_artifacts(runtime, tmp_path)) == 3


def test_v3_root_tampering_is_refused_before_claim_interpretation(
    tmp_path: Path,
) -> None:
    """A malformed changed claim is first a bad signature, never an unauthenticated hint."""
    metadata, trust, host = artifacts(tmp_path, runtime_protocol=3)
    metadata = metadata.replace(
        b'"application_roots":["example-dep"]', b'"application_roots":["missing"]'
    )
    with pytest.raises(ValueError, match="signature"):
        verify_runtime(metadata, trust, host, now=int(time.time()))


@pytest.mark.parametrize(
    "dependency",
    ["missing==1.0", "example-dep>=2", "other @ https://invalid.example/other.whl"],
)
def test_complete_wheel_closure_required(tmp_path: Path, dependency: str) -> None:
    """No missing, incompatible or externally fetched wheel dependency is admitted."""
    metadata, trust, host = artifacts(tmp_path, dependency=dependency)
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    with pytest.raises(ValueError, match="dependency"):
        verified_artifacts(runtime, tmp_path)


def test_owner_launcher_comes_from_a_shim_or_a_signed_wheel(tmp_path: Path) -> None:
    """A bundle supplies the owner shim or a signed wheel declares the launcher.

    Neither is a refusal: the bundle would carry the SDK's host machinery for no
    reason, or nothing would be able to start the owner at all.
    """
    metadata, trust, host = artifacts(tmp_path, owner_entrypoint=False)
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    with pytest.raises(ValueError, match="owner entrypoint"):
        verified_artifacts(runtime, tmp_path)
    declared = tmp_path / "declared"
    metadata, trust, host = artifacts(declared, owner_entrypoint=False, launcher=True)
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    assert "bundle.pyz" in verified_artifacts(runtime, declared)
    # Two signed wheels claiming the same launcher is an ambiguity, not a
    # choice: metadata order would pick the owner, and it is unbound by the
    # signature.
    ambiguous = tmp_path / "ambiguous"
    metadata, trust, host = artifacts(
        ambiguous, owner_entrypoint=False, launcher=True, duplicate_launcher=True
    )
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    with pytest.raises(ValueError, match="twice"):
        verified_artifacts(runtime, ambiguous)


def test_launcher_declarations_follow_importlib_not_a_narrower_grammar() -> None:
    """What ``EntryPoint.load`` resolves is accepted; what it cannot read is refused."""
    from skulk.extensions.runtime_artifacts import (
        runtime_launchers,
        valid_launcher_target,
    )

    assert valid_launcher_target("pkg.cli : Runner.main")
    assert valid_launcher_target("pkg:main")
    assert not valid_launcher_target("pkg.cli")
    assert not valid_launcher_target("pkg:main [extra]")
    assert not valid_launcher_target("pkg:Runner..main")
    # A combining mark is an identifier to str.isidentifier and not a word
    # character to EntryPoint.pattern; the latter decides at load().
    assert not valid_launcher_target("pkg:a\u0301")

    def wheel(declaration: bytes) -> zipfile.ZipFile:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("d-1.0.dist-info/entry_points.txt", declaration)
        return zipfile.ZipFile(io.BytesIO(buffer.getvalue()))

    assert runtime_launchers(
        wheel(
            b"[skulk.capability_runtime]\n# generated-by = tooling\n"
            b"owner = pkg.cli : Runner.main\n"
        )
    ) == ["owner"]
    # importlib.metadata treats a ";" line as a declaration, so a wheel
    # carrying one is refused here for the same reason load() would fail.
    with pytest.raises(ValueError, match="invalid launcher"):
        runtime_launchers(wheel(b"[skulk.capability_runtime]\n; note = kept\n"))
    # importlib.metadata decodes the installed metadata strictly, so a byte
    # accepted here would become an owner that exits on every start.
    with pytest.raises(ValueError, match="UTF-8"):
        runtime_launchers(wheel(b"[skulk.capability_runtime]\nowner = pkg:main\n\xff"))


def test_platform_family_is_derived_and_legacy_names_still_match() -> None:
    """The installer names any host and still installs already-signed releases."""
    from skulk.extensions.runtime_artifacts import canonical_platform, platform_matches

    assert canonical_platform("ubuntu-24.04-x86_64") == "linux-glibc-x86_64"
    assert platform_matches("ubuntu-24.04-x86_64", "linux-unknown-x86_64")
    assert platform_matches("linux-glibc-aarch64", "linux-glibc-aarch64")
    assert not platform_matches("linux-glibc-x86_64", "linux-glibc-aarch64")
    assert not platform_matches("macos-arm64", "macos-x86_64")


@pytest.mark.parametrize("runtime_protocol", [2, 3])
async def test_offline_stage_and_reconnect_leave_host_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_protocol: int
) -> None:
    """Install an exact wheel in a fresh environment, then reuse only cached bytes."""
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source, runtime_protocol=runtime_protocol)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    root = tmp_path / "installation"
    installer = RuntimeInstaller(root)
    write_private(root / "publisher-trust.json", trust.model_dump_json().encode())
    inventory = sorted(
        (d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
    )
    operation = await installer.stage(metadata, source, operation_id="1" * 32)
    assert operation.state == "staged"
    assert installer.operation(operation.operation_id) == operation
    assert (
        await installer.stage(
            metadata, tmp_path / "no-source", operation_id=operation.operation_id
        )
    ).state == "staged"
    assert inventory == sorted(
        (d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
    )
    assert not (root / "active.json").exists()
    generation = generation_directory(root, operation.runtime_digest)
    assert read_private(generation / "staged.json") == metadata
    write_private(generation / "artifacts" / "bundle.pyz", b"tampered")
    with pytest.raises(ValueError, match="bundle differs"):
        await installer.stage(metadata, source, operation_id=operation.operation_id)
    assert installer.operation(operation.operation_id).state == "recovery_required"


async def test_a_runtime_too_deep_for_the_machine_is_refused_before_it_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where paths are limited, staging refuses by name and creates no generation."""
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    installer = RuntimeInstaller(tmp_path / "installation")
    write_private(
        installer.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    # Where no limit applies, the check passes whatever the path.
    monkeypatch.setattr(
        "skulk.extensions.runtime_integrity._paths_are_limited", lambda: False
    )
    installer.check_path_room(runtime)
    # A Windows machine without long paths, and a ``pip`` deep enough that
    # this installation's folder cannot hold it.
    monkeypatch.setattr(
        "skulk.extensions.runtime_integrity._paths_are_limited", lambda: True
    )
    monkeypatch.setattr(
        "skulk.extensions.runtime_integrity._pip_depth", lambda: (400, 420)
    )
    generation = generation_directory(installer.root, runtime.digest)
    supplied = verified_artifacts(runtime, source)
    expected = runtime_path_excess(
        generation,
        tuple(supplied),
        tuple(content for name, content in supplied.items() if name.endswith(".whl")),
    )
    assert expected > 0 and any(name.endswith(".whl") for name in supplied)
    with pytest.raises(RuntimePathTooLongError) as before_download:
        installer.check_path_room(runtime)
    assert before_download.value.excess == expected
    with pytest.raises(RuntimePathTooLongError) as refused:
        await installer.stage(metadata, source, operation_id="1" * 32)
    assert refused.value.excess == expected
    assert not generation.exists()
    # The retained operation names the refusal and its count.
    retained = installer.operation("1" * 32)
    assert retained.state == "recovery_required"
    assert retained.error_code == "runtime_path_too_long"
    assert retained.path_excess == expected
    # Reading it again without recovery changes neither.
    assert await installer.stage(metadata, source, operation_id="1" * 32) == retained
    # The refusal held nothing: the same operation installs once paths fit.
    monkeypatch.setattr(
        "skulk.extensions.runtime_integrity._paths_are_limited", lambda: False
    )
    retried = await installer.stage(
        metadata, source, operation_id="1" * 32, recover=True
    )
    assert retried.state == "staged"
    assert retried.error_code is None and retried.path_excess is None


def test_a_staging_record_carries_a_path_excess_only_for_the_path_refusal() -> None:
    """Records written before the count existed still read; a stray count does not."""
    from skulk.extensions.runtime_install import RuntimeOperation

    identity = {"operation_id": "1" * 32, "runtime_digest": "a" * 64}
    earlier = RuntimeOperation.model_validate_json(
        json.dumps(
            {
                **identity,
                "state": "recovery_required",
                "error_code": "installation_failed",
            }
        )
    )
    assert earlier.path_excess is None
    named = RuntimeOperation.model_validate_json(
        json.dumps(
            {
                **identity,
                "state": "recovery_required",
                "error_code": "runtime_path_too_long",
                "path_excess": 9,
            }
        )
    )
    assert named.path_excess == 9
    for stray in (
        {"error_code": "installation_failed", "path_excess": 9},
        {"error_code": "runtime_path_too_long"},
        {"error_code": "runtime_path_too_long", "path_excess": 0},
        {"error_code": "runtime_path_too_long", "path_excess": 32768},
        {"error_code": None, "path_excess": 9},
    ):
        with pytest.raises(ValueError):
            RuntimeOperation.model_validate_json(
                json.dumps({**identity, "state": "recovery_required", **stray})
            )


@pytest.mark.skipif(
    sys.platform != "win32", reason="only Windows limits how long a path may be"
)
async def test_the_refusal_starts_exactly_where_an_install_stops_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The longest root the check accepts installs; one character more would not.

    Real installs on a machine without long paths. A machine with them on,
    which GitHub's Windows runners are, has no limit to find.
    """
    if not _paths_are_limited():
        pytest.skip("long paths are switched on, so no path is too long here")
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    supplied = verified_artifacts(runtime, source)
    wheels = tuple(
        content for name, content in supplied.items() if name.endswith(".whl")
    )
    # The excess grows by one with each character of the root, so one
    # measurement of a root far too long gives the longest that fits.
    probe = generation_directory(Path("r" * 250), runtime.digest)
    longest = 250 - runtime_path_excess(probe, tuple(supplied), wheels)

    def installer(length: int) -> RuntimeInstaller:
        """An installer whose root's path is exactly this long."""
        made = RuntimeInstaller(tmp_path / ("r" * (length - len(str(tmp_path)) - 1)))
        assert len(str(made.root)) == length
        write_private(
            made.root / "publisher-trust.json", trust.model_dump_json().encode()
        )
        return made

    fits = installer(longest)
    staged = await fits.stage(metadata, source, operation_id="1" * 32)
    assert staged.state == "staged"
    verify_installed_runtime(
        generation_directory(fits.root, runtime.digest), runtime.digest
    )

    too_long = installer(longest + 1)
    with pytest.raises(RuntimePathTooLongError) as refused:
        await too_long.stage(metadata, source, operation_id="1" * 32)
    assert refused.value.excess == 1
    assert not (generation_directory(too_long.root, runtime.digest)).exists()
    # Not a character early: left to try, that install fails.
    monkeypatch.setattr(
        "skulk.extensions.runtime_integrity._paths_are_limited", lambda: False
    )
    with pytest.raises(ValueError, match="runtime installer failed"):
        await too_long.stage(metadata, source, operation_id="2" * 32)


async def test_a_runtime_installs_under_a_short_name_and_another_never_takes_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows naming end to end: installed, found again, and never overwritten.

    The folder is named by half the digest. The digest stays the identity:
    staging, finding the generation again and recovery all refuse a folder
    that says it is another runtime's, and leave it exactly as it was.
    """
    monkeypatch.setattr(
        "skulk.extensions.runtime_integrity._names_are_short", lambda: True
    )
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    installer = RuntimeInstaller(tmp_path / "installation")
    write_private(
        installer.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    generation = installer.root / "generations" / runtime.digest[:32]
    assert generation_directory(installer.root, runtime.digest) == generation

    staged = await installer.stage(metadata, source, operation_id="1" * 32)
    assert staged.state == "staged" and staged.runtime_digest == runtime.digest
    assert read_private(generation / "runtime-digest") == runtime.digest.encode()
    assert read_private(generation / "staged.json") == metadata
    assert not (installer.root / "generations" / runtime.digest).exists()
    async with installer.locked_generation(runtime.digest) as (found, _):
        assert found.digest == runtime.digest
    # Staged again from the cached bytes alone, as a reconnect does.
    again = await installer.stage(
        metadata, tmp_path / "no-source", operation_id="1" * 32
    )
    assert again.state == "staged"

    def tree() -> dict[str, tuple[int, int]]:
        return {
            str(item.relative_to(generation)): (
                item.stat().st_size,
                item.stat().st_mtime_ns,
            )
            for item in generation.rglob("*")
            if item.is_file()
        }

    # The folder now says it is another runtime's: one whose digest starts
    # with the same 32 characters.
    other = runtime.digest[:32] + "f" * 32
    assert other != runtime.digest
    write_private(generation / "runtime-digest", other.encode())
    before = tree()
    with pytest.raises(ValueError, match="belongs to another runtime"):
        await installer.stage(metadata, source, operation_id="2" * 32)
    with pytest.raises(ValueError, match="belongs to another runtime"):
        await installer.stage(metadata, source, operation_id="2" * 32, recover=True)
    with pytest.raises(ValueError, match="belongs to another runtime"):
        async with installer.locked_generation(runtime.digest):
            raise AssertionError("another runtime's generation was opened")
    assert tree() == before
    assert not (installer.installer / "recovery").exists()
    # Readers of the installed generation are refused the same way: none
    # returns another runtime's metadata under this runtime's digest.
    from skulk.extensions.runtime_manager import RuntimeManager
    from skulk.extensions.runtime_selection import (
        RuntimeSelector,
        _retained_contract_identity,  # pyright: ignore[reportPrivateUsage]
    )

    write_private(generation / "runtime-digest", runtime.digest.encode())
    selector = RuntimeSelector(installer.root)
    await selector.activate(runtime.digest, expected_revision=0)
    selection = selector.current()
    assert selection is not None and selection.runtime_digest == runtime.digest
    manager = RuntimeManager.__new__(RuntimeManager)
    manager.release_identities = {}
    assert _retained_contract_identity(installer.root, selection)
    assert manager._release_identity(installer.root, runtime.digest) is not None  # pyright: ignore[reportPrivateUsage]
    manager.release_identities.clear()

    write_private(generation / "runtime-digest", other.encode())
    with pytest.raises(ValueError, match="belongs to another runtime"):
        _retained_contract_identity(installer.root, selection)
    assert manager._release_identity(installer.root, runtime.digest) is None  # pyright: ignore[reportPrivateUsage]


async def test_recovery_never_moves_another_runtimes_unfinished_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery sets an unfinished generation aside only when it is this runtime's."""
    monkeypatch.setattr(
        "skulk.extensions.runtime_integrity._names_are_short", lambda: True
    )
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    installer = RuntimeInstaller(tmp_path / "installation")
    write_private(
        installer.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    private_directory(installer.root / "generations")
    generation = generation_directory(installer.root, runtime.digest)
    # Another runtime with the same short name began here and did not finish.
    other = runtime.digest[:32] + "e" * 32
    claim_generation(generation, other)
    write_private(generation / "evidence", b"another runtime's unfinished work")
    for recover in (False, True):
        with pytest.raises(ValueError, match="belongs to another runtime"):
            await installer.stage(
                metadata, source, operation_id="3" * 32, recover=recover
            )
        assert sorted(item.name for item in generation.iterdir()) == [
            "evidence",
            "runtime-digest",
        ]
        assert read_private(generation / "evidence") == (
            b"another runtime's unfinished work"
        )
    assert not (installer.installer / "recovery").exists()
    # This runtime's own unfinished generation is still set aside and rebuilt.
    write_private(generation / "runtime-digest", runtime.digest.encode())
    rebuilt = await installer.stage(
        metadata, source, operation_id="3" * 32, recover=True
    )
    assert rebuilt.state == "staged"
    assert (installer.installer / "recovery" / ("3" * 32)).is_dir()
    assert not (generation / "evidence").exists()


async def test_interrupted_generation_is_retained_without_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial generation remains stopped and keeps evidence for explicit recovery."""
    metadata, trust, host = artifacts(tmp_path / "source")
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    installer = RuntimeInstaller(tmp_path / "installation")
    write_private(
        installer.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    runtime = verify_runtime(metadata, trust, host, now=int(time.time()))
    partial = generation_directory(installer.root, runtime.digest)
    private_directory(installer.root / "generations")
    # As the installer leaves a generation it began and did not finish.
    claim_generation(partial, runtime.digest)
    write_private(partial / "evidence", b"interrupted installation")
    operation = await installer.stage(metadata, tmp_path / "source")
    assert operation.state == "recovery_required"
    assert read_private(partial / "evidence") == b"interrupted installation"
    assert not (partial / "runtime").exists()
    assert (
        await installer.stage(
            metadata, tmp_path / "source", operation_id=operation.operation_id
        )
    ) == operation


async def test_refused_artifact_cannot_roll_back_observed_owner_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed install still retains the owner's newer trust revision."""
    metadata, trust, host = artifacts(tmp_path / "source")
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    installer = RuntimeInstaller(tmp_path / "installation")
    updated = trust.model_copy(update={"revision": 2})
    write_private(
        installer.root / "publisher-trust.json", updated.model_dump_json().encode()
    )
    with pytest.raises(ValueError, match="signature"):
        await installer.stage(
            metadata.replace(
                b"local synthetic operation", b"other synthetic operation"
            ),
            tmp_path / "source",
        )
    write_private(
        installer.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    with pytest.raises(ValueError, match="rollback"):
        await installer.stage(metadata, tmp_path / "source")
    changed = updated.model_copy(update={"expires_at": updated.expires_at + 1})
    write_private(
        installer.root / "publisher-trust.json", changed.model_dump_json().encode()
    )
    with pytest.raises(ValueError, match="equivocation"):
        await installer.stage(metadata, tmp_path / "source")


async def test_operation_conflict_does_not_rewrite_prior_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reusing an operation ID cannot change the operation the owner already observed."""
    metadata, trust, host = artifacts(tmp_path / "source")
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    installer = RuntimeInstaller(tmp_path / "installation")
    write_private(
        installer.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    with sqlite3.connect(installer.database) as connection:
        record = json.dumps(
            {
                "operation_id": "2" * 32,
                "runtime_digest": "b" * 64,
                "state": "staging",
                "error_code": None,
            }
        )
        connection.execute(
            "INSERT INTO operations VALUES (?,?,?)", ("2" * 32, "b" * 64, record)
        )
    before = installer.operation("2" * 32)
    with pytest.raises(ValueError, match="identity differs"):
        await installer.stage(metadata, tmp_path / "source", operation_id="2" * 32)
    assert installer.operation("2" * 32) == before


async def test_cancelled_request_retains_installer_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disconnect cannot release the installation fence while artifact work runs."""
    import threading

    from skulk.extensions import runtime_install

    metadata, trust, host = artifacts(tmp_path / "source")
    monkeypatch.setattr(runtime_install, "measure_host", lambda: host)
    entered, resume = threading.Event(), threading.Event()
    original = runtime_install.verified_artifacts

    def held_verify(
        runtime: runtime_install.VerifiedRuntime, directory: Path
    ) -> dict[str, bytes]:
        entered.set()
        assert resume.wait(10)
        return original(runtime, directory)

    monkeypatch.setattr(runtime_install, "verified_artifacts", held_verify)
    installer = RuntimeInstaller(tmp_path / "installation")
    write_private(
        installer.root / "publisher-trust.json", trust.model_dump_json().encode()
    )
    task = asyncio.create_task(
        installer.stage(metadata, tmp_path / "source", operation_id="3" * 32)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(BlockingIOError):
            await installer.stage(metadata, tmp_path / "source")
    finally:
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert installer.operation("3" * 32).state == "staged"


def test_the_explicit_migration_window_refuses_beyond_by_name(
    tmp_path: Path,
) -> None:
    """Keep legacy signing valid and refuse authenticated future versions by name.

    Native runtimes 3/4/5 have independent signed fixtures. The migration window
    retains old signed closures; envelope pairs are never a Cartesian product.
    """
    from skulk.extensions.runtime_artifacts import (
        ACCEPTED_RELEASE_PROTOCOLS,
        ACCEPTED_RUNTIME_PROTOCOLS,
        ProtocolUnsupportedError,
    )

    assert ACCEPTED_RELEASE_PROTOCOLS == (1, 2, 3)
    assert ACCEPTED_RUNTIME_PROTOCOLS == (2, 3, 4, 5)
    metadata, trust, host = artifacts(tmp_path / "legacy")
    assert verify_runtime(metadata, trust, host, now=int(time.time()))
    beyond = tmp_path / "beyond"
    metadata, trust, host = artifacts(
        beyond, runtime_protocol=max(ACCEPTED_RUNTIME_PROTOCOLS) + 1
    )
    with pytest.raises(ProtocolUnsupportedError) as refused:
        verify_runtime(metadata, trust, host, now=int(time.time()))
    # The refusal is typed and carries only the numbers, so every surface can
    # name it without disclosing anything else from the release.
    assert (refused.value.kind, refused.value.offered, refused.value.accepted) == (
        "runtime",
        max(ACCEPTED_RUNTIME_PROTOCOLS) + 1,
        ACCEPTED_RUNTIME_PROTOCOLS,
    )
    assert "is not accepted; this host accepts" in str(refused.value)
    metadata, trust, host = artifacts(
        tmp_path / "beyond-release",
        release_protocol=max(ACCEPTED_RELEASE_PROTOCOLS) + 1,
    )
    with pytest.raises(ProtocolUnsupportedError) as refused:
        verify_runtime(metadata, trust, host, now=int(time.time()))
    assert (refused.value.kind, refused.value.offered) == (
        "release",
        max(ACCEPTED_RELEASE_PROTOCOLS) + 1,
    )


def test_a_protocol_refusal_is_named_only_after_the_signature_verifies(
    tmp_path: Path,
) -> None:
    """A feed cannot forge upgrade guidance: an unsigned payload is a signature refusal."""
    from skulk.extensions.runtime_artifacts import ACCEPTED_RUNTIME_PROTOCOLS

    metadata, trust, host = artifacts(
        tmp_path, runtime_protocol=max(ACCEPTED_RUNTIME_PROTOCOLS) + 1
    )
    document = TypeAdapter(dict[str, JsonValue]).validate_json(metadata)
    document["signature"] = "0" * len(str(document["signature"]))
    with pytest.raises(ValueError, match="runtime signature refused"):
        verify_runtime(json.dumps(document).encode(), trust, host, now=int(time.time()))


def test_v3_admits_independent_multilevel_application_and_launcher_graphs(
    tmp_path: Path,
) -> None:
    """Normal transitive packages must be admitted, while a signed orphan is not."""
    key = Ed25519PrivateKey.generate()
    metadata, trust, host = artifacts(
        tmp_path,
        dependency="app-middle>=1",
        owner_entrypoint=False,
        signing_key=key,
        runtime_protocol=3,
        application_roots=("example-dep",),
    )
    objects = TypeAdapter(dict[str, JsonValue])
    document = objects.validate_json(metadata)
    runtime = objects.validate_python(document["runtime"], strict=True)
    release = objects.validate_python(runtime["release"], strict=True)
    wheels = TypeAdapter(list[JsonValue]).validate_python(
        runtime["wheels"], strict=True
    )
    inventory: dict[str, JsonValue] = {"example-dep": "1.0"}

    def add_wheel(
        name: str, dependency: str | None = None, *, owner: bool = False
    ) -> None:
        module = name.replace("-", "_")
        prefix = f"{module}-1.0.dist-info/"
        files = {
            f"{module}/__init__.py": "def main():\n    pass\n",
            prefix + "METADATA": (
                f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
                + (f"Requires-Dist: {dependency}\n" if dependency else "")
            ),
            prefix + "WHEEL": (
                "Wheel-Version: 1.0\nGenerator: test\n"
                "Root-Is-Purelib: true\nTag: py3-none-any\n"
            ),
        }
        if owner:
            files[prefix + "entry_points.txt"] = (
                f"[skulk.capability_runtime]\nowner = {module}:main\n"
                f"manage = {module}:main\n"
            )
        files[prefix + "RECORD"] = (
            "".join(f"{path},,\n" for path in files) + prefix + "RECORD,,\n"
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for path, content in files.items():
                archive.writestr(path, content)
        raw = buffer.getvalue()
        filename = f"{module}-1.0-py3-none-any.whl"
        write_private(tmp_path / filename, raw)
        wheels.append(
            {
                "filename": filename,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size": len(raw),
            }
        )
        inventory[name] = "1.0"

    def signed_graph() -> bytes:
        release["dependency_lock_sha256"] = hashlib.sha256(
            canonical_json(dict(sorted(inventory.items())))
        ).hexdigest()
        runtime["release"] = release
        runtime["wheels"] = wheels
        return json.dumps(
            {
                "runtime": runtime,
                "signature": key.sign(canonical_json(runtime)).hex(),
            }
        ).encode()

    add_wheel("app-middle", "app-leaf>=1")
    add_wheel("app-leaf")
    add_wheel("runtime-owner", "owner-leaf>=1", owner=True)
    add_wheel("owner-leaf")
    verified = verify_runtime(signed_graph(), trust, host, now=int(time.time()))
    assert len(verified_artifacts(verified, tmp_path)) == 6
    # Signing the orphan and updating the lock digest is insufficient: it must
    # still be reachable from the application or owner dependency graph.
    add_wheel("unreachable-extra")
    orphaned = verify_runtime(signed_graph(), trust, host, now=int(time.time()))
    with pytest.raises(ValueError, match="undeclared dependency"):
        verified_artifacts(orphaned, tmp_path)


def _later_than_every_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """Move the installer's clock past the fixture's trust and release expiry."""
    later = time.time() + 7200
    monkeypatch.setattr(
        "skulk.extensions.runtime_install.time", SimpleNamespace(time=lambda: later)
    )


@pytest.mark.parametrize("fault", ["none", "artifact", "publisher", "signature"])
def test_an_installed_release_answers_to_revocation_not_dates(
    tmp_path: Path, fault: str
) -> None:
    """Without date checks an expired release verifies; revocation still refuses it."""
    metadata, trust, host = artifacts(tmp_path)
    later = int(time.time()) + 7200
    with pytest.raises(ValueError, match="trust refused"):
        verify_runtime(metadata, trust, host, now=later)
    if fault == "artifact":
        digest = verify_runtime(
            metadata, trust, host, now=later, check_dates=False
        ).digest
        trust = trust.model_copy(update={"revoked_artifacts": (digest,)})
    elif fault == "publisher":
        trust = trust.model_copy(update={"revoked_publishers": ("fixture",)})
    elif fault == "signature":
        metadata = metadata.replace(
            b"local synthetic operation", b"other synthetic operation"
        )
    if fault == "none":
        assert verify_runtime(metadata, trust, host, now=later, check_dates=False)
    else:
        with pytest.raises(ValueError):
            verify_runtime(metadata, trust, host, now=later, check_dates=False)


async def test_an_installed_generation_keeps_verifying_after_its_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dates gate admission only; the installed generation stops only on revocation."""
    source = tmp_path / "source"
    metadata, trust, host = artifacts(source)
    monkeypatch.setattr("skulk.extensions.runtime_install.measure_host", lambda: host)
    root = tmp_path / "installation"
    installer = RuntimeInstaller(root)
    write_private(root / "publisher-trust.json", trust.model_dump_json().encode())
    staged = await installer.stage(metadata, source)
    _later_than_every_date(monkeypatch)

    async with installer.locked_generation(staged.runtime_digest) as (runtime, _):
        assert runtime.digest == staged.runtime_digest
    assert (await installer.inspect_metadata(metadata, check_dates=False)).digest
    with pytest.raises(ValueError, match="trust refused"):
        await installer.inspect_metadata(metadata)
    with pytest.raises(ValueError, match="trust refused"):
        async with installer.locked_generation(staged.runtime_digest, check_dates=True):
            pass
    with pytest.raises(ValueError, match="trust refused"):
        await installer.stage(metadata, source)

    revoked = trust.model_copy(
        update={"revision": 2, "revoked_artifacts": (staged.runtime_digest,)}
    )
    write_private(root / "publisher-trust.json", revoked.model_dump_json().encode())
    with pytest.raises(ValueError, match="revocation"):
        async with installer.locked_generation(staged.runtime_digest):
            pass
