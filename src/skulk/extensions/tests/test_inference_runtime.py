"""Signed inference admission is a distinct closure, never an execution grant."""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import JsonValue, TypeAdapter

from skulk.extensions.native_inference_contracts import (
    INFERENCE_KERNEL_VERSION,
    InferenceManifest,
    InferenceProfiles,
    inference_cohort,
    inference_native_wheel,
    inference_profile_readers,
)
from skulk.extensions.runtime_artifacts import (
    QualifiedHost,
    RuntimeTrust,
    VerifiedRuntime,
    canonical_json,
    verify_runtime,
)
from skulk.extensions.runtime_files import (
    read_private,
    write_private,
)
from skulk.extensions.runtime_install import inference_reader_probe
from skulk.extensions.runtime_integrity import claim_generation, generation_directory
from skulk.extensions.runtime_selection import (
    RuntimeSelection,
    RuntimeSelector,
    runtime_contract_identity,
)
from skulk.extensions.tests.test_call_runtime import call_fixture
from skulk.extensions.tests.test_native_runtime import OBJECT, sign


def inference_fixture(
    directory: Path,
    version: str = INFERENCE_KERNEL_VERSION,
) -> tuple[dict[str, JsonValue], Ed25519PrivateKey, RuntimeTrust, QualifiedHost]:
    """Independently select the new signed domains and actual published wheel."""
    payload, key, trust, host = call_fixture(directory)
    profiles = InferenceProfiles.qualified(version)
    release = OBJECT.validate_python(payload["release"], strict=True)
    wrapper = OBJECT.validate_python(release["manifest"], strict=True)
    manifest = OBJECT.validate_json(str(wrapper["canonical_json"]))
    manifest.update(
        protocol=6,
        contract_profile="skulk.managed/2",
        profile_digest=profiles.managed,
        effect="inference",
    )
    bounds = OBJECT.validate_python(manifest["bounds"], strict=True)
    bounds["inference_seconds"] = None
    manifest["bounds"] = bounds
    contracts = OBJECT.validate_python(manifest["contracts"], strict=True)
    contracts.update(
        protocol=6,
        contract_profile="skulk.portable/2",
        profile_digest=profiles.portable,
        descriptors=[
            {
                "contract_profile": "skulk.portable/2",
                "profile_digest": profiles.portable,
                "id": "example.generate",
                "version": "1.0.0",
                "title": "Generate",
                "description": "Independent synthetic inference",
                "behavior": "inference",
                "processing_domain": "local",
                "input_schema": True,
                "output_schema": True,
            }
        ],
    )
    manifest["contracts"] = contracts
    record = InferenceManifest.from_json(json.dumps(manifest))
    release.update(protocol=3, manifest={"canonical_json": record.canonical_json})
    filename, digest, size = inference_native_wheel(
        host.platform, version=profiles.version
    )
    wheels = payload["wheels"]
    assert isinstance(wheels, list)
    wheels[1] = {"filename": filename, "sha256": digest, "size": size}
    release["dependency_lock_sha256"] = hashlib.sha256(
        canonical_json(
            {"example-dep": "1.0", "skulk-capability-kernel": profiles.version}
        )
    ).hexdigest()
    payload.update(
        protocol=5,
        release=release,
        kernel=profiles.model_dump(mode="json"),
        control_profile="skulk.calls/2",
    )
    return payload, key, trust, host


@pytest.mark.parametrize(
    "version",
    ["0.7.0rc3", "0.7.0rc4", "0.7.0rc5", "0.7.0rc7", "0.7.0", "0.7.1", "0.7.2"],
)
def test_inference_closure_preserves_exact_domains_and_no_generation_ceiling(
    tmp_path: Path,
    version: str,
) -> None:
    """The real compiled reader accepts the new manifest without old identity reuse."""
    payload, key, trust, host = inference_fixture(tmp_path, version)
    runtime = verify_runtime(
        sign(payload, key, b"skulk.runtime/5\0"), trust, host, now=int(time.time())
    )
    assert runtime.signature_message == b"skulk.runtime/5\0" + canonical_json(payload)
    assert runtime.digest == hashlib.sha256(runtime.signature_message).hexdigest()
    release = OBJECT.validate_python(payload["release"], strict=True)
    assert (
        runtime.release_digest
        == hashlib.sha256(b"skulk.release/3\0" + canonical_json(release)).hexdigest()
    )
    assert isinstance(runtime.native_manifest, InferenceManifest)
    bounds = OBJECT.validate_python(
        runtime.native_manifest.value()["bounds"], strict=True
    )
    assert bounds["inference_seconds"] is None
    assert runtime.configuration_schema is True


@pytest.mark.parametrize(
    "version",
    ["0.7.0rc3", "0.7.0rc4", "0.7.0rc5", "0.7.0rc7", "0.7.0", "0.7.1", "0.7.2"],
)
@pytest.mark.parametrize(
    "source_version",
    ["0.7.0rc3", "0.7.0rc4", "0.7.0rc5", "0.7.0rc7", "0.7.0", "0.7.1", "0.7.2"],
)
def test_issued_inference_cohorts_bind_their_own_source(
    version: str, source_version: str
) -> None:
    """Equal profile semantics cannot substitute another issued source revision."""
    fields = InferenceProfiles.qualified(version).model_dump(mode="json")
    fields["source_commit"] = inference_cohort(source_version)["source_commit"]
    if version == source_version:
        assert InferenceProfiles.model_validate(fields, strict=True).version == version
    else:
        with pytest.raises(ValueError, match="source/version pair differs"):
            InferenceProfiles.model_validate(fields, strict=True)


@pytest.mark.parametrize(
    ("version", "count"),
    [
        ("0.7.0rc3", 13),
        ("0.7.0rc4", 13),
        ("0.7.0rc5", 13),
        ("0.7.0rc7", 14),
        ("0.7.0", 14),
        ("0.7.1", 14),
        ("0.7.2", 14),
    ],
)
def test_installed_reader_inventory_selects_the_issued_version(
    version: str, count: int
) -> None:
    """New profiles cannot change the installer's expectation for retained closures."""
    readers = inference_profile_readers(version)
    assert len(readers) == count
    assert (("skulk.discovery/1", "discovery_profile_digest") in readers) == (
        count == 14
    )
    with pytest.raises(ValueError, match="unqualified native inference reader"):
        inference_profile_readers("0.7.0rc6")


def test_real_isolated_installer_probe_reports_every_selected_binary_profile(
    tmp_path: Path,
) -> None:
    """Run the production probe against the actual installed compiled binary."""
    version = importlib.metadata.version("skulk-capability-kernel")
    payload, key, trust, host = inference_fixture(tmp_path / "source", version)
    runtime = verify_runtime(
        sign(payload, key, b"skulk.runtime/5\0"), trust, host, now=int(time.time())
    )
    assert runtime.native_manifest is not None
    write_private(
        tmp_path / "native-manifest.json",
        runtime.native_manifest.canonical_json.encode(),
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", inference_reader_probe()],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=30,
    )
    observed = OBJECT.validate_json(result.stdout)
    profiles = OBJECT.validate_python(observed["all_profiles"], strict=True)
    assert observed["version"] == version
    assert observed["manifest_digest"] == runtime.native_manifest.digest
    assert len(profiles) == (
        14 if version in {"0.7.0rc7", "0.7.0", "0.7.1", "0.7.2"} else 13
    )
    entries = TypeAdapter(list[dict[str, JsonValue]]).validate_python(
        inference_cohort(version)["profiles"], strict=True
    )
    assert profiles == {
        TypeAdapter(str).validate_python(entry["profile"], strict=True): entry[
            "profile_digest"
        ]
        for entry in entries
    }


@pytest.mark.parametrize("older_version", ["0.7.0rc3", "0.7.0rc4"])
def test_author_cohort_refuses_an_older_signed_binary(
    tmp_path: Path, older_version: str
) -> None:
    """A valid signature and equal profiles cannot relabel an older wheel as rc5."""
    payload, key, trust, host = inference_fixture(tmp_path, "0.7.0rc5")
    filename, digest, size = inference_native_wheel(
        host.platform, version=older_version
    )
    wheels = payload["wheels"]
    assert isinstance(wheels, list)
    wheels[1] = {"filename": filename, "sha256": digest, "size": size}
    with pytest.raises(ValueError, match="qualified kernel closure"):
        verify_runtime(
            sign(payload, key, b"skulk.runtime/5\0"), trust, host, now=int(time.time())
        )


@pytest.mark.parametrize(
    "fault",
    [
        "old-signature",
        "unprefixed",
        "old-control",
        "missing-control",
        "old-wheel",
        "old-author",
        "old-envelope",
        "old-release",
        "wrong-portable",
        "wrong-composition",
        "wrong-source",
        "float-protocol",
        "bool-protocol",
        "revoked",
        "duplicate",
    ],
)
def test_inference_closure_refuses_relabeling_and_substitution(
    tmp_path: Path,
    fault: str,
) -> None:
    """A signed label cannot translate old contracts or activate mismatched bytes."""
    payload, key, trust, host = inference_fixture(tmp_path)
    domain = b"skulk.runtime/5\0"
    if fault == "old-signature":
        domain = b"skulk.runtime/4\0"
    elif fault == "unprefixed":
        domain = b""
    elif fault == "old-control":
        payload["control_profile"] = "skulk.calls/1"
    elif fault == "missing-control":
        del payload["control_profile"]
    elif fault in ("old-wheel", "old-author"):
        old, _, _, _ = call_fixture(tmp_path / "old")
        if fault == "old-wheel":
            payload["wheels"] = old["wheels"]
        else:
            release = OBJECT.validate_python(payload["release"], strict=True)
            release["manifest"] = OBJECT.validate_python(old["release"], strict=True)[
                "manifest"
            ]
            payload["release"] = release
    elif fault == "old-envelope":
        payload["protocol"] = 4
        domain = b"skulk.runtime/4\0"
    elif fault == "old-release":
        release = OBJECT.validate_python(payload["release"], strict=True)
        release["protocol"] = 2
        payload["release"] = release
    elif fault.startswith("wrong-"):
        kernel = OBJECT.validate_python(payload["kernel"], strict=True)
        field = {
            "wrong-source": "source_commit",
            "wrong-composition": "composition",
            "wrong-portable": "portable",
        }[fault]
        kernel[field] = "a" * (40 if field == "source_commit" else 64)
        payload["kernel"] = kernel
    elif fault == "float-protocol":
        payload["protocol"] = 5.0
    elif fault == "bool-protocol":
        payload["protocol"] = True
    elif fault == "revoked":
        digest = hashlib.sha256(domain + canonical_json(payload)).hexdigest()
        trust = trust.model_copy(update={"revoked_artifacts": (digest,)})
    raw = sign(payload, key, domain)
    if fault == "duplicate":
        raw = raw.replace(b'"protocol":5', b'"protocol":4,"protocol":5')
    with pytest.raises(ValueError):
        verify_runtime(raw, trust, host, now=int(time.time()))


def test_equal_state_labels_do_not_authorize_an_inference_interpretation_upgrade(
    tmp_path: Path,
) -> None:
    """Native inference introduces a distinct migration boundary despite a shared label."""
    old, _, _, _ = call_fixture(tmp_path / "old")
    new, _, _, _ = inference_fixture(tmp_path / "new")
    assert (
        OBJECT.validate_python(old["release"], strict=True)["state_schema"]
        == OBJECT.validate_python(new["release"], strict=True)["state_schema"]
    )
    assert runtime_contract_identity(old) != runtime_contract_identity(new)
    assert runtime_contract_identity(new)[0] == "native-inference"


async def test_inference_update_preview_preserves_retained_identity_and_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retained inference generation can update without weakening its digest check.

    Only the installer's already-verified generation observation is injected;
    signatures, compiled admission and stopped selection compatibility are real.
    """
    payload, key, trust, host = inference_fixture(tmp_path / "source")
    metadata = sign(payload, key, b"skulk.runtime/5\0")
    previous = verify_runtime(metadata, trust, host, now=int(time.time()))
    release = OBJECT.validate_python(payload["release"], strict=True)
    release["sequence"] = 2
    payload["release"] = release
    candidate = verify_runtime(
        sign(payload, key, b"skulk.runtime/5\0"), trust, host, now=int(time.time())
    )
    selector = RuntimeSelector(tmp_path / "installation")
    selected = RuntimeSelection(
        revision=1,
        operation_id="a" * 32,
        runtime_digest=previous.digest,
        enabled=False,
        bundle_id=previous.claims.release.manifest.bundle_id,
        sequence=1,
        highest_sequence=1,
        state_schema=previous.claims.release.state_schema,
        permissions=previous.claims.release.permissions,
        configuration_schema=previous.configuration_schema,
        platform=host.platform,
        python_version=host.python_version,
        skulk_version=host.skulk_version,
        skulk_build_sha256=host.skulk_build_sha256,
    )
    generation = generation_directory(selector.root, previous.digest)
    claim_generation(generation, previous.digest)
    write_private(generation / "staged.json", metadata)
    before = selected.model_dump_json().encode()
    write_private(selector.root / "runtime-selection.json", before)
    canary = selector.root / "protected-state-canary"
    write_private(canary, b"Opaque retained application state.")

    @asynccontextmanager
    async def verified_candidate(
        _digest: str,
        *,
        check_dates: bool = False,
    ) -> AsyncIterator[tuple[VerifiedRuntime, QualifiedHost]]:
        yield candidate, host

    monkeypatch.setattr(selector.installer, "locked_generation", verified_candidate)
    preview = await selector.preview(
        candidate.digest, expected_revision=1, operation_id="b" * 32, enabled=False
    )
    assert preview.runtime_digest == candidate.digest and preview.sequence == 2
    assert read_private(selector.root / "runtime-selection.json") == before
    assert read_private(canary) == b"Opaque retained application state."
    altered = OBJECT.validate_json(metadata)
    altered["runtime"] = payload
    write_private(generation / "staged.json", canonical_json(altered))
    with pytest.raises(ValueError, match="selected contract metadata differs"):
        await selector.preview(
            candidate.digest, expected_revision=1, operation_id="c" * 32, enabled=False
        )


@pytest.mark.parametrize("version", ["0.7.1", "0.7.2"])
def test_inference_windows_x86_64_closure_requires_0_7_1(
    tmp_path: Path,
    version: str,
) -> None:
    """Windows x86_64 native inference runtimes verify on 0.7.1+ and refuse 0.7.0."""
    with pytest.raises(ValueError, match="unavailable for this platform"):
        inference_native_wheel("windows-x86_64", version="0.7.0")
    filename, digest, size = inference_native_wheel("windows-x86_64", version=version)
    assert filename == f"skulk_capability_kernel-{version}-cp313-abi3-win_amd64.whl"
    payload, key, trust, host = inference_fixture(tmp_path, version)
    payload["platform"] = "windows-x86_64"
    release = OBJECT.validate_python(payload["release"], strict=True)
    release["platforms"] = ["win32"]
    payload["release"] = release
    wheels = payload["wheels"]
    assert isinstance(wheels, list)
    wheels[1] = {"filename": filename, "sha256": digest, "size": size}
    win_host = QualifiedHost(
        platform="windows-x86_64",
        python_version=host.python_version,
        skulk_version=host.skulk_version,
        skulk_build_sha256=host.skulk_build_sha256,
    )
    verified = verify_runtime(
        sign(payload, key, b"skulk.runtime/5\0"),
        trust,
        win_host,
        now=int(time.time()),
    )
    assert verified.digest
