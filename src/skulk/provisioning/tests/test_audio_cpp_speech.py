# pyright: reportPrivateUsage=false
"""The audio.cpp speech server installs only from pinned, verified bytes."""

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import cast

import pytest

from skulk.provisioning import audio_cpp_speech, llama_server
from skulk.provisioning.audio_cpp_speech import AudioCppSpeechWheel

_PIN = (
    Path(__file__).resolve().parents[4]
    / "packaging"
    / "skulk-audio-cpp-speech"
    / "pin.json"
)
_NAME = "skulk_audio_cpp_speech_vulkan-0.9.7.post1-py3-none-manylinux_2_35_x86_64.whl"
_BINARY = b"#!/bin/sh\n# speech server\n"


def test_provisioning_pin_equals_the_package_pin() -> None:
    """The wheel build and the installer agree on source, families and specs."""
    pin = cast("dict[str, object]", json.loads(_PIN.read_text(encoding="utf-8")))

    assert pin["source_revision"] == audio_cpp_speech.AUDIO_CPP_SPEECH_SOURCE_REVISION
    assert pin["source_release"] == audio_cpp_speech.AUDIO_CPP_SPEECH_SOURCE_RELEASE
    assert pin["families"] == list(audio_cpp_speech.AUDIO_CPP_SPEECH_FAMILIES)
    assert pin["model_spec_sha256"] == audio_cpp_speech.AUDIO_CPP_SPEECH_MODEL_SPEC_SHA256
    assert str(pin["package_version"]).startswith("0.9.7.post")


def test_listed_wheels_name_their_own_variant_platform_and_package_version() -> None:
    """Every listed wheel matches its key and the package version of the pin."""
    pin = cast(
        "dict[str, object]",
        json.loads(
            (
                Path(__file__).resolve().parents[4]
                / "packaging/skulk-audio-cpp-speech/pin.json"
            ).read_text()
        ),
    )
    wheels = audio_cpp_speech.AUDIO_CPP_SPEECH_WHEELS
    for (variant, system, machine), wheel in wheels.items():
        assert wheel.variant == variant
        if system == "linux":
            assert wheel.filename.endswith(f"manylinux_2_35_{machine}.whl")
        else:
            assert system == "win32" and machine == "x86_64"
            assert wheel.filename.endswith("win_amd64.whl")
        assert f"-{pin['package_version']}-" in wheel.filename
        assert bool(wheel.cuda_targets) == (variant == "cuda")
    # One build per file: no two entries share a wheel or a server.
    assert len({wheel.sha256 for wheel in wheels.values()}) == len(wheels)
    assert len({wheel.binary_sha256 for wheel in wheels.values()}) == len(wheels)


@pytest.mark.parametrize(
    ("host_tags", "offered"),
    [
        (("manylinux_2_39_x86_64", "manylinux_2_35_x86_64", "linux_x86_64"), True),
        # Ubuntu 20.04: glibc 2.31 cannot load a manylinux_2_35 executable.
        (("manylinux_2_31_x86_64", "manylinux_2_17_x86_64", "linux_x86_64"), False),
        # Alpine: musl is a different C library altogether.
        (("musllinux_1_2_x86_64", "linux_x86_64"), False),
    ],
)
def test_wheel_is_offered_only_to_a_host_whose_loader_can_run_it(
    monkeypatch: pytest.MonkeyPatch, host_tags: tuple[str, ...], offered: bool
) -> None:
    """Skulk unpacks the wheel itself, so it makes the platform check pip would."""
    monkeypatch.setattr(audio_cpp_speech, "platform_tags", lambda: iter(host_tags))

    for variant in ("cpu", "vulkan"):
        wheel = audio_cpp_speech.audio_cpp_speech_wheel_for_host(
            variant, system="linux", machine="x86_64"
        )
        assert (wheel is not None) is offered


@pytest.mark.parametrize(
    ("host_tags", "offered"),
    [
        (("win_amd64",), True),
        (("win_arm64",), False),
    ],
)
def test_windows_wheel_is_offered_only_to_win_amd64_hosts(
    monkeypatch: pytest.MonkeyPatch, host_tags: tuple[str, ...], offered: bool
) -> None:
    """Windows x86_64 wheels are offered only when host platform tags include win_amd64."""
    monkeypatch.setattr(audio_cpp_speech, "platform_tags", lambda: iter(host_tags))

    for variant in ("cpu", "vulkan", "cuda"):
        wheel = audio_cpp_speech.audio_cpp_speech_wheel_for_host(
            variant, system="win32", machine="AMD64"
        )
        assert (wheel is not None) is offered


def test_the_published_wheels_are_the_ones_that_ran_on_hardware() -> None:
    """The listing is exactly the eight wheels whose bytes ran the models."""
    wheels = audio_cpp_speech.AUDIO_CPP_SPEECH_WHEELS
    assert set(wheels) == {
        ("cpu", "linux", "x86_64"),
        ("cpu", "linux", "aarch64"),
        ("vulkan", "linux", "x86_64"),
        ("cuda", "linux", "x86_64"),
        ("cuda", "linux", "aarch64"),
        ("cpu", "win32", "x86_64"),
        ("vulkan", "win32", "x86_64"),
        ("cuda", "win32", "x86_64"),
    }
    assert wheels[("cuda", "linux", "aarch64")].cuda_targets == {"nvidia:sm-12.1"}
    # The x86_64 builds carry code for these generations and no others: a
    # 9.0 or 10.0 GPU, or the GB10's 12.1, is not offered them.
    expected_x86_cuda = {
        "nvidia:sm-7.5",
        "nvidia:sm-8.0",
        "nvidia:sm-8.6",
        "nvidia:sm-8.9",
        "nvidia:sm-12.0",
    }
    assert wheels[("cuda", "linux", "x86_64")].cuda_targets == expected_x86_cuda
    assert wheels[("cuda", "win32", "x86_64")].cuda_targets == expected_x86_cuda
    assert (
        audio_cpp_speech.audio_cpp_speech_wheel_for_host(
            "vulkan", system="darwin", machine="arm64"
        )
        is None
    )


@pytest.fixture
def staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[AudioCppSpeechWheel, Path, list[str]]:
    """Publish one fake Vulkan wheel for this host and count downloads of it."""
    monkeypatch.setattr(
        audio_cpp_speech,
        "AUDIO_CPP_SPEECH_MODEL_SPEC_SHA256",
        {
            f"{family}.json": hashlib.sha256(family.encode()).hexdigest()
            for family in audio_cpp_speech.AUDIO_CPP_SPEECH_FAMILIES
        },
    )
    source = tmp_path / "source" / _NAME
    source.parent.mkdir()
    provisional = AudioCppSpeechWheel(
        filename=_NAME, sha256="0" * 64, binary_sha256="0" * 64
    )
    with zipfile.ZipFile(source, "w") as archive:
        for member in sorted(audio_cpp_speech.required_members(provisional)):
            if member.endswith("audiocpp_server"):
                archive.writestr(member, _BINARY)
            elif "/model_specs/" in member:
                archive.writestr(member, Path(member).stem.encode())
            else:
                archive.writestr(member, b"license\n")
        archive.writestr("skulk_audio_cpp_speech_vulkan/__init__.py", b"")
        archive.writestr("unrelated/evil.py", b"raise SystemExit\n")
    wheel = AudioCppSpeechWheel(
        filename=_NAME,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(_BINARY).hexdigest(),
    )
    monkeypatch.setattr(
        audio_cpp_speech,
        "AUDIO_CPP_SPEECH_WHEELS",
        {("vulkan", "linux", "x86_64"): wheel},
    )
    monkeypatch.setattr(audio_cpp_speech.sys, "platform", "linux")
    monkeypatch.setattr(audio_cpp_speech.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        audio_cpp_speech,
        "platform_tags",
        lambda: iter(("manylinux_2_39_x86_64", "manylinux_2_35_x86_64")),
    )
    monkeypatch.setattr(audio_cpp_speech, "SKULK_ENGINES_DIR", tmp_path / "engines")
    downloads: list[str] = []

    def download(requested: AudioCppSpeechWheel, destination: Path) -> None:
        downloads.append(requested.filename)
        destination.write_bytes(source.read_bytes())

    monkeypatch.setattr(audio_cpp_speech, "_download_wheel", download)
    monkeypatch.delenv("SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN", raising=False)
    return wheel, source, downloads


def test_installs_the_pinned_wheel_then_reuses_the_verified_cache(
    staged: tuple[AudioCppSpeechWheel, Path, list[str]],
) -> None:
    """One download; a second preparation and a restart need no network."""
    wheel, _source, downloads = staged

    binary = audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ={})

    assert binary.read_bytes() == _BINARY
    assert os.access(binary, os.X_OK)
    assert os.environ["SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN"] == str(binary)
    assert audio_cpp_speech.audio_cpp_speech_model_specs(binary, environ={}).is_dir()
    assert not (binary.parents[2] / "unrelated").exists()
    assert audio_cpp_speech.verified_cached_audio_cpp_speech_binary(binary)
    assert (
        hashlib.sha256(binary.read_bytes()).hexdigest() == wheel.binary_sha256
    )

    assert audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ={}) == binary
    os.environ.pop("SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN")
    assert audio_cpp_speech.rehydrate_cached_audio_cpp_speech(environ={}) == binary
    assert os.environ["SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN"] == str(binary)
    assert downloads == [_NAME]
    os.environ.pop("SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN")


def test_changed_cached_file_is_not_trusted(
    staged: tuple[AudioCppSpeechWheel, Path, list[str]],
) -> None:
    """A cached executable that differs from the wheel is reinstalled, not run."""
    _wheel, _source, downloads = staged
    binary = audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ={})
    binary.write_bytes(b"#!/bin/sh\n# tampered\n")

    assert not audio_cpp_speech.verified_cached_audio_cpp_speech_binary(binary)
    assert audio_cpp_speech.rehydrate_cached_audio_cpp_speech(environ={}) is None
    restored = audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ={})

    assert restored.read_bytes() == _BINARY
    assert downloads == [_NAME, _NAME]
    os.environ.pop("SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN", None)


def test_changed_bundled_file_is_caught_even_when_the_variable_names_the_cache(
    staged: tuple[AudioCppSpeechWheel, Path, list[str]],
) -> None:
    """A set variable that points into the cache does not skip verification."""
    _wheel, _source, downloads = staged
    binary = audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ={})
    env = {"SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN": str(binary)}
    assert audio_cpp_speech.is_managed_audio_cpp_speech_path(binary)
    license_file = binary.parents[1] / "licenses" / "AUDIO_CPP_LICENSE.txt"
    license_file.write_bytes(b"changed after install\n")

    assert not audio_cpp_speech.verified_cached_audio_cpp_speech_binary(binary)
    restored = audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ=env)

    assert restored == binary
    assert license_file.read_bytes() == b"license\n"
    assert downloads == [_NAME, _NAME]
    os.environ.pop("SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN", None)


def test_opt_out_prevents_a_download_but_not_cache_reuse(
    staged: tuple[AudioCppSpeechWheel, Path, list[str]],
) -> None:
    """With auto-provisioning off, only an already verified cache is used."""
    _wheel, _source, downloads = staged
    opted_out = {"SKULK_NO_ENGINE_AUTOPROVISION": "1"}

    with pytest.raises(RuntimeError, match="auto-provisioning is disabled"):
        audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ=opted_out)
    assert downloads == []

    binary = audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ={})
    assert (
        audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ=opted_out)
        == binary
    )
    os.environ.pop("SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN", None)


def test_wheel_with_other_bytes_is_refused(
    staged: tuple[AudioCppSpeechWheel, Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A download that is not the pinned wheel leaves nothing installed."""
    wheel, _source, _downloads = staged

    def wrong(_requested: AudioCppSpeechWheel, destination: Path) -> None:
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("skulk_audio_cpp_speech_vulkan/bin/audiocpp_server", b"x")

    monkeypatch.setattr(audio_cpp_speech, "_download_wheel", wrong)

    with pytest.raises(RuntimeError, match="lacks required runtime files"):
        audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ={})
    assert not audio_cpp_speech._cache_root(wheel).exists()


def test_lane_without_a_published_wheel_names_the_override(
    staged: tuple[AudioCppSpeechWheel, Path, list[str]],
) -> None:
    """A host with no wheel for a lane is told how to supply a server."""
    with pytest.raises(RuntimeError, match="SKULK_AUDIO_CPP_SPEECH_CUDA_BIN"):
        audio_cpp_speech.prepare_audio_cpp_speech(variant="cuda", environ={})


def test_explicit_server_is_checked_for_its_model_specs(
    staged: tuple[AudioCppSpeechWheel, Path, list[str]], tmp_path: Path
) -> None:
    """An operator's server is used as named, once its specs match the pin."""
    binary = tmp_path / "custom" / "bin" / "audiocpp_server"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(_BINARY)
    binary.chmod(0o755)
    env = {"SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN": str(binary)}

    with pytest.raises(RuntimeError, match="model spec .* is missing or differs"):
        audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ=env)

    specs = tmp_path / "custom" / "model_specs"
    specs.mkdir()
    for family in audio_cpp_speech.AUDIO_CPP_SPEECH_FAMILIES:
        (specs / f"{family}.json").write_bytes(family.encode())
    assert (
        audio_cpp_speech.prepare_audio_cpp_speech(variant="vulkan", environ=env)
        == binary
    )
    with pytest.raises(RuntimeError, match="names no executable"):
        audio_cpp_speech.prepare_audio_cpp_speech(
            variant="vulkan",
            environ={"SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN": str(tmp_path / "absent")},
        )


def test_server_environment_adds_nvidia_package_libraries_after_the_operators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver-only host finds the CUDA runtime Skulk's environment carries."""
    for package in ("cublas", "cuda_runtime"):
        (tmp_path / "site" / "nvidia" / package / "lib").mkdir(parents=True)
    (tmp_path / "site" / "nvidia" / "empty").mkdir()
    monkeypatch.setattr(audio_cpp_speech.sys, "platform", "linux")
    monkeypatch.setattr(audio_cpp_speech.sys, "path", [str(tmp_path / "site"), ""])

    # A read-only install keeps NVIDIA's libraries in the user's own copy of
    # the CUDA engine, outside the Python environment.
    user_tree = tmp_path / "engines" / "wheels" / "cuda-engine" / "pin"
    (user_tree / "nvidia" / "nccl" / "lib").mkdir(parents=True)
    monkeypatch.setattr(llama_server, "_user_cuda_engine_dir", lambda: user_tree)

    env = audio_cpp_speech.speech_server_environment({"LD_LIBRARY_PATH": "/opt/mine"})

    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        "/opt/mine",
        str(tmp_path / "site" / "nvidia" / "cublas" / "lib"),
        str(tmp_path / "site" / "nvidia" / "cuda_runtime" / "lib"),
        str(user_tree / "nvidia" / "nccl" / "lib"),
    ]
    monkeypatch.setattr(audio_cpp_speech.sys, "platform", "darwin")
    assert audio_cpp_speech.speech_server_environment({"A": "b"}) == {"A": "b"}


def test_windows_wheel_installs_exe_and_dlls_and_wires_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows speech packages unpack audiocpp_server.exe + bundled DLLs and wire PATH."""
    monkeypatch.setattr(
        audio_cpp_speech,
        "AUDIO_CPP_SPEECH_MODEL_SPEC_SHA256",
        {
            f"{family}.json": hashlib.sha256(family.encode()).hexdigest()
            for family in audio_cpp_speech.AUDIO_CPP_SPEECH_FAMILIES
        },
    )
    win_name = "skulk_audio_cpp_speech_cuda-0.9.7.post1-py3-none-win_amd64.whl"
    win_exe = b"MZ speech server"
    source = tmp_path / "win-source" / win_name
    source.parent.mkdir()
    provisional = AudioCppSpeechWheel(
        filename=win_name,
        sha256="0" * 64,
        binary_sha256="0" * 64,
        cuda_targets=frozenset({"nvidia:sm-8.9"}),
    )
    with zipfile.ZipFile(source, "w") as archive:
        for member in sorted(audio_cpp_speech.required_members(provisional)):
            if member.endswith("audiocpp_server.exe"):
                archive.writestr(member, win_exe)
            elif "/model_specs/" in member:
                archive.writestr(member, Path(member).stem.encode())
            else:
                archive.writestr(member, b"license\n")
        archive.writestr(
            "skulk_audio_cpp_speech_cuda/lib/cublas64_12.dll", b"MZ cublas"
        )
    wheel = AudioCppSpeechWheel(
        filename=win_name,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(win_exe).hexdigest(),
        cuda_targets=frozenset({"nvidia:sm-8.9"}),
    )
    monkeypatch.setattr(
        audio_cpp_speech,
        "AUDIO_CPP_SPEECH_WHEELS",
        {("cuda", "win32", "x86_64"): wheel},
    )
    monkeypatch.setattr(audio_cpp_speech.sys, "platform", "win32")
    monkeypatch.setattr(audio_cpp_speech.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(
        audio_cpp_speech,
        "platform_tags",
        lambda: iter(("win_amd64", "any")),
    )
    monkeypatch.setattr(audio_cpp_speech, "SKULK_ENGINES_DIR", tmp_path / "engines")
    def fake_download(_req: AudioCppSpeechWheel, dest: Path) -> None:
        _ = dest.write_bytes(source.read_bytes())

    monkeypatch.setattr(audio_cpp_speech, "_download_wheel", fake_download)
    monkeypatch.delenv("SKULK_AUDIO_CPP_SPEECH_CUDA_BIN", raising=False)

    binary = audio_cpp_speech.prepare_audio_cpp_speech(variant="cuda", environ={})
    assert binary.name == "audiocpp_server.exe"
    assert binary.read_bytes() == win_exe
    assert (binary.parents[1] / "lib" / "cublas64_12.dll").read_bytes() == b"MZ cublas"
    assert audio_cpp_speech.verified_cached_audio_cpp_speech_binary(binary)
    os.environ.pop("SKULK_AUDIO_CPP_SPEECH_CUDA_BIN", None)

    (tmp_path / "site" / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    monkeypatch.setattr(audio_cpp_speech.sys, "path", [str(tmp_path / "site")])
    monkeypatch.setattr(
        audio_cpp_speech,
        "user_cuda_runtime_library_dirs",
        lambda: [tmp_path / "user-cuda"],
    )
    env = audio_cpp_speech.speech_server_environment(
        {"PATH": r"C:\Windows\System32"}, binary=binary
    )
    assert env["PATH"].split(";") == [
        str(binary.parents[1] / "lib"),
        r"C:\Windows\System32",
        str(tmp_path / "site" / "nvidia" / "cublas" / "bin"),
        str(tmp_path / "user-cuda"),
    ]


def test_windows_cached_paths_fit_under_default_max_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default Windows 11 (LongPathsEnabled=0) enforces a 259-char path limit."""
    # Simulate a long real-world Windows profile root (~60 chars).
    win_engines = Path(
        "C:/Users/Christopher.Montgomery/AppData/Local/Skulk/engines"
    )
    monkeypatch.setattr(audio_cpp_speech, "SKULK_ENGINES_DIR", win_engines)
    for (_variant, system, _machine), wheel in audio_cpp_speech.AUDIO_CPP_SPEECH_WHEELS.items():
        if system != "win32":
            continue
        root = audio_cpp_speech._cache_root(wheel)
        staging = root.parent / "audio-cpp-speech-12345678"
        candidates = [
            root / wheel.filename,
            staging / wheel.filename,
            *(root / member for member in audio_cpp_speech.required_members(wheel)),
            *(staging / member for member in audio_cpp_speech.required_members(wheel)),
        ]
        for candidate in candidates:
            assert len(str(candidate)) < 259, f"Exceeds Windows MAX_PATH: {candidate}"
