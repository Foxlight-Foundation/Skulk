# pyright: reportPrivateUsage=false
"""Pinned audio.cpp preparation, cache reuse, and offline failure behavior."""

import hashlib
import json
import os
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import pytest

from skulk.provisioning import audio_cpp

_SPECS_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "packaging/skulk-audio-cpp-cpu/src/skulk_audio_cpp_cpu/model_specs"
)


def _wheel(tmp_path: Path) -> tuple[audio_cpp.AudioCppWheel, Path]:
    wheel_path = tmp_path / "skulk_audio_cpp_cpu-0.8.2.post1-py3-none-macosx_15_0_arm64.whl"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        for member in audio_cpp._REQUIRED_MEMBERS:
            if member.endswith("audiocpp_server"):
                payload = b"#!/bin/sh\n"
            elif "/model_specs/" in member:
                payload = (_SPECS_SOURCE / Path(member).name).read_bytes()
            else:
                payload = b"{}"
            archive.writestr(member, payload)
    wheel = audio_cpp.AudioCppWheel(
        filename=wheel_path.name,
        sha256=hashlib.sha256(wheel_path.read_bytes()).hexdigest(),
    )
    return wheel, wheel_path


def _gpu_wheel(
    tmp_path: Path, variant: Literal["vulkan", "cuda"]
) -> tuple[audio_cpp.AudioCppWheel, Path]:
    """Make an independent GPU payload for cache isolation tests."""
    architecture = "x86_64" if variant == "vulkan" else "aarch64"
    wheel_path = tmp_path / f"skulk_audio_cpp_{variant}-0.8.2.post1-py3-none-manylinux_2_35_{architecture}.whl"
    provisional = audio_cpp.AudioCppWheel(filename=wheel_path.name, sha256="0" * 64)
    with zipfile.ZipFile(wheel_path, "w") as archive:
        for member in audio_cpp._required_members(provisional):
            if member.endswith("audiocpp_server"):
                payload = f"#!/bin/sh\n# {variant}\n".encode()
            elif "/model_specs/" in member:
                payload = (_SPECS_SOURCE / Path(member).name).read_bytes()
            else:
                payload = b"license\n"
            archive.writestr(member, payload)
    wheel = audio_cpp.AudioCppWheel(
        filename=wheel_path.name,
        sha256=hashlib.sha256(wheel_path.read_bytes()).hexdigest(),
    )
    return wheel, wheel_path


def _fixture_downloader(source: Path) -> Callable[[audio_cpp.AudioCppWheel, Path], None]:
    """Return a typed local substitute for the package-channel downloader."""

    def download(_wheel: audio_cpp.AudioCppWheel, destination: Path) -> None:
        destination.write_bytes(source.read_bytes())

    return download


def test_prepare_download_then_offline_cache_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One verified download gives an offline-ready executable thereafter."""
    wheel, source = _wheel(tmp_path)
    monkeypatch.setattr(audio_cpp, "SKULK_ENGINES_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio_cpp, "audio_cpp_wheel_for_host", lambda: wheel)
    monkeypatch.setattr(
        audio_cpp,
        "_download_wheel",
        _fixture_downloader(source),
    )
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    installed = audio_cpp.prepare_audio_cpp(allow_download=True, environ={})
    assert installed.is_file()
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    assert audio_cpp.prepare_audio_cpp(allow_download=False, environ={}) == installed
    assert audio_cpp.verified_cached_audio_cpp_binary(installed)
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    assert audio_cpp.rehydrate_cached_audio_cpp(environ={}) == installed
    assert os.environ["SKULK_AUDIO_CPP_BIN"] == str(installed)


def test_vulkan_variant_coexists_with_cpu_and_rehydrates_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preparing the GPU wheel cannot replace a pinned executable in use by CPU."""
    cpu_wheel, cpu_source = _wheel(tmp_path)
    vulkan_wheel, vulkan_source = _gpu_wheel(tmp_path, "vulkan")
    monkeypatch.setattr(audio_cpp, "SKULK_ENGINES_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio_cpp, "audio_cpp_wheel_for_host", lambda: cpu_wheel)
    monkeypatch.setattr(
        audio_cpp, "audio_cpp_vulkan_wheel_for_host", lambda: vulkan_wheel
    )
    sources = {cpu_wheel.filename: cpu_source, vulkan_wheel.filename: vulkan_source}

    def download(wheel: audio_cpp.AudioCppWheel, destination: Path) -> None:
        destination.write_bytes(sources[wheel.filename].read_bytes())

    monkeypatch.setattr(audio_cpp, "_download_wheel", download)
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    monkeypatch.delenv("SKULK_AUDIO_CPP_VULKAN_BIN", raising=False)
    cpu = audio_cpp.prepare_audio_cpp(allow_download=True, environ={})
    vulkan = audio_cpp.prepare_audio_cpp(
        allow_download=True, variant="vulkan",
        environ={"SKULK_AUDIO_CPP_BIN": str(cpu)},
    )
    assert cpu != vulkan
    assert cpu.is_file() and vulkan.is_file()
    assert audio_cpp.verified_cached_audio_cpp_binary(cpu)
    assert audio_cpp.verified_cached_audio_cpp_binary(vulkan)
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    monkeypatch.delenv("SKULK_AUDIO_CPP_VULKAN_BIN", raising=False)
    assert audio_cpp.rehydrate_cached_audio_cpp(environ={}) == cpu
    assert os.environ["SKULK_AUDIO_CPP_BIN"] == str(cpu)
    assert os.environ["SKULK_AUDIO_CPP_VULKAN_BIN"] == str(vulkan)
    assert audio_cpp.prepare_audio_cpp(
        allow_download=False, variant="vulkan", environ={}
    ) == vulkan


def test_cuda_variant_coexists_and_rehydrates_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The GB10 package has its own immutable cache and CUDA declaration."""
    cpu_wheel, cpu_source = _wheel(tmp_path)
    cuda_wheel, cuda_source = _gpu_wheel(tmp_path, "cuda")
    monkeypatch.setattr(audio_cpp, "SKULK_ENGINES_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio_cpp, "audio_cpp_wheel_for_host", lambda: cpu_wheel)
    monkeypatch.setattr(audio_cpp, "audio_cpp_cuda_wheel_for_host", lambda: cuda_wheel)
    sources = {cpu_wheel.filename: cpu_source, cuda_wheel.filename: cuda_source}

    def download(wheel: audio_cpp.AudioCppWheel, destination: Path) -> None:
        destination.write_bytes(sources[wheel.filename].read_bytes())

    monkeypatch.setattr(audio_cpp, "_download_wheel", download)
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    monkeypatch.delenv("SKULK_AUDIO_CPP_CUDA_BIN", raising=False)
    cpu = audio_cpp.prepare_audio_cpp(allow_download=True, environ={})
    cuda = audio_cpp.prepare_audio_cpp(allow_download=True, variant="cuda", environ={})
    assert cpu != cuda
    assert audio_cpp.verified_cached_audio_cpp_binary(cpu)
    assert audio_cpp.verified_cached_audio_cpp_binary(cuda)
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    monkeypatch.delenv("SKULK_AUDIO_CPP_CUDA_BIN", raising=False)
    assert audio_cpp.rehydrate_cached_audio_cpp(environ={}) == cpu
    assert os.environ["SKULK_AUDIO_CPP_CUDA_BIN"] == str(cuda)
    assert audio_cpp.prepare_audio_cpp(
        allow_download=False, variant="cuda", environ={}
    ) == cuda


def test_cuda_unsupported_host_fails_before_download() -> None:
    """An unrelated CPU architecture cannot reuse a CUDA package."""
    with pytest.raises(RuntimeError, match="No SHA-256-pinned audio.cpp CUDA"):
        audio_cpp.audio_cpp_cuda_wheel_for_host(system="linux", machine="ppc64le")


@pytest.mark.parametrize(
    ("system", "machines", "platform_tag", "expected_digest"),
    [
        (
            "darwin", ("arm64", "aarch64"), "macosx_15_0_arm64",
            "6029c852a2134b6da3f3ac7be14375eff9597b9ba4e5580f441e8cf8f8fdbd3b",
        ),
        (
            "linux", ("x86_64", "amd64", "AMD64"), "manylinux_2_35_x86_64",
            "2b0d76951ac68fdfb08beb2dcbf0fd0b8258985c97248df6f3a3c65113d0e334",
        ),
        (
            "linux", ("aarch64", "arm64"), "manylinux_2_35_aarch64",
            "40aeb29bd4fb11e0d70203f5424d91a8cd348f567fe805be269fe61742acf9bf",
        ),
    ],
)
def test_cpu_architecture_aliases_select_original_corrected_artifacts(
    system: str, machines: tuple[str, ...], platform_tag: str, expected_digest: str,
) -> None:
    """Every supported host alias selects the attested sampler-corrected bytes."""
    for machine in machines:
        wheel = audio_cpp.audio_cpp_wheel_for_host(system=system, machine=machine)
        assert wheel.filename == f"skulk_audio_cpp_cpu-0.8.2.post2-py3-none-{platform_tag}.whl"
        assert wheel.sha256 == expected_digest


def test_gb10_cuda_wheel_uses_exact_hardware_tested_artifact() -> None:
    """The arm64 CUDA lane selects only the GB10-tested wheel bytes."""
    wheel = audio_cpp.audio_cpp_cuda_wheel_for_host(system="linux", machine="aarch64")
    assert wheel.filename == (
        "skulk_audio_cpp_cuda-0.8.2.post1-py3-none-manylinux_2_35_aarch64.whl"
    )
    assert wheel.sha256 == "39d9f4e2f037ac808ba3588119e3d11a2437e3eb2d85e8bf5eecf63cc3c4c772"


@pytest.mark.parametrize("machine", ["x86_64", "amd64"])
def test_amd64_cuda_wheel_selects_attested_native_artifact(machine: str) -> None:
    """The amd64 CUDA pin cannot select or substitute the arm64 payload."""
    wheel = audio_cpp.audio_cpp_cuda_wheel_for_host(system="linux", machine=machine)
    assert wheel.filename == (
        "skulk_audio_cpp_cuda-0.8.2.post1-py3-none-manylinux_2_35_x86_64.whl"
    )
    assert wheel.sha256 == "102e7e3c9636136f514066a553e6a5750d41e24b2420fce689a364379f776209"


def test_strix_vulkan_wheel_uses_exact_listening_tested_artifact() -> None:
    """The Vulkan lane selects the sampler-corrected F32 wheel heard on Strix."""
    wheel = audio_cpp.audio_cpp_vulkan_wheel_for_host(
        system="linux", machine="x86_64"
    )
    assert wheel.filename == (
        "skulk_audio_cpp_vulkan-0.8.2.post4-py3-none-manylinux_2_35_x86_64.whl"
    )
    assert wheel.sha256 == "a077d3627b96430a8359c707e608296955501bc8042c7b1efe49f3e407fa1071"


@pytest.mark.parametrize("machine", ["x86_64", "amd64", "AMD64"])
def test_windows_audio_cpp_wheels_select_attested_win_amd64_artifacts(
    machine: str,
) -> None:
    """Windows x86_64 aliases select the attested CPU, Vulkan, and CUDA packages."""
    cpu = audio_cpp.audio_cpp_wheel_for_host(system="win32", machine=machine)
    assert cpu.filename == "skulk_audio_cpp_cpu-0.8.2.post3-py3-none-win_amd64.whl"
    assert cpu.sha256 == "537f33cee3afe6f10817ef4ecbefb4185699cc73e5587890a723547bed49a036"

    vulkan = audio_cpp.audio_cpp_vulkan_wheel_for_host(system="win32", machine=machine)
    assert vulkan.filename == "skulk_audio_cpp_vulkan-0.8.2.post5-py3-none-win_amd64.whl"
    assert vulkan.sha256 == "b27f3625030e9eec1310c712f0002f0fffa8e03a0c476117af7b8621e40a1341"

    cuda = audio_cpp.audio_cpp_cuda_wheel_for_host(system="win32", machine=machine)
    assert cuda.filename == "skulk_audio_cpp_cuda-0.8.2.post2-py3-none-win_amd64.whl"
    assert cuda.sha256 == "a990ce7d1307cd3924d6ea07df16734f6886c342b4e7c6cdefd68c2a4d4ac2bd"


def test_audio_cpp_wheel_filename_rejects_unbuilt_variant_versions() -> None:
    """Version validation cannot accept a plausible wheel from another lane."""
    with pytest.raises(ValueError, match="filename"):
        audio_cpp.AudioCppWheel(
            filename="skulk_audio_cpp_cuda-0.8.2.post3-py3-none-manylinux_2_35_aarch64.whl",
            sha256="0" * 64,
        )


def test_offline_miss_and_tampered_cache_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An offline miss or changed binary cannot become ready by cache presence."""
    wheel, source = _wheel(tmp_path)
    monkeypatch.setattr(audio_cpp, "SKULK_ENGINES_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio_cpp, "audio_cpp_wheel_for_host", lambda: wheel)
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    with pytest.raises(RuntimeError, match="not in the verified local cache"):
        audio_cpp.prepare_audio_cpp(allow_download=False, environ={})
    monkeypatch.setattr(audio_cpp, "_download_wheel", _fixture_downloader(source))
    installed = audio_cpp.prepare_audio_cpp(allow_download=True, environ={})
    installed.write_bytes(b"replaced executable")
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    with pytest.raises(RuntimeError, match="not in the verified local cache"):
        audio_cpp.prepare_audio_cpp(allow_download=False, environ={})


def test_editing_cache_record_cannot_approve_replaced_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rewritten cache record cannot attest to bytes absent from the pinned wheel."""
    wheel, source = _wheel(tmp_path)
    monkeypatch.setattr(audio_cpp, "SKULK_ENGINES_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio_cpp, "audio_cpp_wheel_for_host", lambda: wheel)
    monkeypatch.setattr(audio_cpp, "_download_wheel", _fixture_downloader(source))
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    installed = audio_cpp.prepare_audio_cpp(allow_download=True, environ={})
    installed.write_bytes(b"#!/bin/sh\n# replaced\n")
    record_path = installed.parents[2] / "provisioned.json"
    record = cast("dict[str, object]", json.loads(record_path.read_text()))
    record["binary_sha256"] = hashlib.sha256(installed.read_bytes()).hexdigest()
    member_hashes = cast("dict[str, str]", record["member_sha256"])
    member_hashes[audio_cpp._BINARY_MEMBER] = hashlib.sha256(installed.read_bytes()).hexdigest()
    record_path.write_text(json.dumps(record))
    assert not audio_cpp.verified_cached_audio_cpp_binary(installed)
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    with pytest.raises(RuntimeError, match="not in the verified local cache"):
        audio_cpp.prepare_audio_cpp(allow_download=False, environ={})


def test_explicit_override_cannot_hide_invalid_path(tmp_path: Path) -> None:
    """A bad operator override remains a mount error, without downloading."""
    with pytest.raises(RuntimeError, match="names no executable"):
        audio_cpp.prepare_audio_cpp(
            allow_download=True,
            environ={"SKULK_AUDIO_CPP_BIN": str(tmp_path / "missing")},
        )


def test_standalone_override_requires_pinned_model_specs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An operator binary may keep its specs outside wheel layout, but not drift."""
    binary = tmp_path / "build" / "bin" / "audiocpp_server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    specs = tmp_path / "source" / "model_specs"
    specs.mkdir(parents=True)
    for source in _SPECS_SOURCE.glob("*.json"):
        (specs / source.name).write_bytes(source.read_bytes())
    monkeypatch.setattr(
        audio_cpp, "audio_cpp_wheel_for_host",
        lambda: audio_cpp.AudioCppWheel(
            filename="skulk_audio_cpp_cpu-0.8.2.post1-py3-none-macosx_15_0_arm64.whl",
            sha256="a" * 64,
        ),
    )
    env = {
        "SKULK_AUDIO_CPP_BIN": str(binary),
        "SKULK_AUDIO_CPP_SPECS_DIR": str(specs),
    }
    assert audio_cpp.prepare_audio_cpp(allow_download=False, environ=env) == binary
    with pytest.raises(RuntimeError, match="paths must be absolute"):
        audio_cpp.prepare_audio_cpp(
            allow_download=False,
            environ={**env, "SKULK_AUDIO_CPP_SPECS_DIR": "relative/specs"},
        )
    (specs / "ace_step.json").write_text("{}")
    with pytest.raises(RuntimeError, match="differs from the pin"):
        audio_cpp.prepare_audio_cpp(allow_download=False, environ=env)


def _write_probe_stub(directory: Path, *, compute: str, device: str) -> Path:
    """Create a cross-platform probe executable stub for standalone override tests."""
    directory.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        binary = directory / "audiocpp_server.cmd"
        binary.write_text(
            "@echo off\n"
            'if "%~1"=="--version" (\n'
            f"  echo git: {audio_cpp.AUDIO_CPP_SOURCE_REVISION}\n"
            f"  echo backends: {compute}\n"
            ") else (\n"
            '  if "%~1"=="--list-devices" (\n'
            f"    echo {device}\n"
            "  )\n"
            ")\n"
        )
    else:
        binary = directory / "audiocpp_server"
        binary.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ]; then\n'
            f"  echo 'git: {audio_cpp.AUDIO_CPP_SOURCE_REVISION}'\n"
            f"  echo 'backends: {compute}'\n"
            'elif [ "$1" = "--list-devices" ]; then\n'
            f"  echo '{device}'\n"
            "fi\n"
        )
        binary.chmod(0o755)
    return binary


@pytest.mark.parametrize("compute", ["vulkan", "cpu"])
def test_primary_override_preserves_qualified_vulkan_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compute: str,
) -> None:
    """A standalone primary Vulkan build remains usable after adding the GPU wheel."""
    specs = tmp_path / "operator" / "model_specs"
    specs.mkdir(parents=True)
    for source in _SPECS_SOURCE.glob("*.json"):
        (specs / source.name).write_bytes(source.read_bytes())
    device = "VK:0 Radeon" if compute == "vulkan" else "CPU:0 Host"
    binary = _write_probe_stub(
        tmp_path / "operator" / "bin", compute=compute, device=device
    )

    def managed_fallback(**_kwargs: object) -> Path:
        raise RuntimeError("managed Vulkan fallback invoked")

    monkeypatch.setattr(audio_cpp, "_prepare_pinned_audio_cpp", managed_fallback)
    environment = {"SKULK_AUDIO_CPP_BIN": str(binary)}
    if compute == "vulkan":
        assert audio_cpp.prepare_audio_cpp(
            allow_download=False, variant="vulkan", environ=environment,
        ) == binary
    else:
        with pytest.raises(RuntimeError, match="managed Vulkan fallback invoked"):
            audio_cpp.prepare_audio_cpp(
                allow_download=False, variant="vulkan", environ=environment,
            )


def test_standalone_vulkan_override_outweighs_cached_vulkan_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup must not mask an explicit Vulkan build with a cached package."""
    wheel, source = _gpu_wheel(tmp_path, "vulkan")
    monkeypatch.setattr(audio_cpp, "SKULK_ENGINES_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio_cpp, "audio_cpp_vulkan_wheel_for_host", lambda: wheel)
    monkeypatch.setattr(audio_cpp, "_download_wheel", _fixture_downloader(source))
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    monkeypatch.delenv("SKULK_AUDIO_CPP_VULKAN_BIN", raising=False)
    cached = audio_cpp.prepare_audio_cpp(
        allow_download=True, variant="vulkan", environ={}
    )
    assert cached.is_file()
    monkeypatch.delenv("SKULK_AUDIO_CPP_VULKAN_BIN", raising=False)

    specs = tmp_path / "operator" / "model_specs"
    specs.mkdir(parents=True)
    for pinned in _SPECS_SOURCE.glob("*.json"):
        (specs / pinned.name).write_bytes(pinned.read_bytes())
    binary = _write_probe_stub(
        tmp_path / "operator" / "bin", compute="vulkan", device="VK:0 Radeon"
    )
    environment = {"SKULK_AUDIO_CPP_BIN": str(binary)}

    assert audio_cpp.rehydrate_cached_audio_cpp(environ=environment) is None
    assert "SKULK_AUDIO_CPP_VULKAN_BIN" not in os.environ
    assert audio_cpp.prepare_audio_cpp(
        allow_download=False, variant="vulkan", environ=environment,
    ) == binary


def test_cached_spec_mutation_invalidates_even_selected_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache record covers required model specs as well as the executable."""
    wheel, source = _wheel(tmp_path)
    monkeypatch.setattr(audio_cpp, "SKULK_ENGINES_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio_cpp, "audio_cpp_wheel_for_host", lambda: wheel)
    monkeypatch.setattr(audio_cpp, "_download_wheel", _fixture_downloader(source))
    monkeypatch.delenv("SKULK_AUDIO_CPP_BIN", raising=False)
    installed = audio_cpp.prepare_audio_cpp(allow_download=True, environ={})
    (installed.parent.parent / "model_specs" / "ace_step.json").write_text("tampered")
    with pytest.raises(RuntimeError, match="integrity verification"):
        audio_cpp.prepare_audio_cpp(
            allow_download=False,
            environ={"SKULK_AUDIO_CPP_BIN": str(installed)},
        )
