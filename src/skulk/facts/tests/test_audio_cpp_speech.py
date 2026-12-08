"""A node advertises audio.cpp speech lanes only from a pinned, probed server."""

import hashlib
import sys
from pathlib import Path

import pytest

from skulk.facts.derive import derive_node_backends
from skulk.facts.inventory import engine_build_inventory
from skulk.facts.probe import gather_node_facts, probe_audio_cpp_speech
from skulk.provisioning import audio_cpp_speech
from skulk.provisioning.audio_cpp_speech import (
    AUDIO_CPP_SPEECH_SOURCE_REVISION,
    AudioCppSpeechWheel,
)
from skulk.shared.backends import platform_compatible_backends
from skulk.shared.types.node_facts import NodeFacts

_SHORT = AUDIO_CPP_SPEECH_SOURCE_REVISION[:7]


@pytest.fixture(autouse=True)
def pinned_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the stand-in model specs the fake servers ship."""
    monkeypatch.setattr(
        audio_cpp_speech,
        "AUDIO_CPP_SPEECH_MODEL_SPEC_SHA256",
        {
            f"{family}.json": hashlib.sha256(family.encode()).hexdigest()
            for family in audio_cpp_speech.AUDIO_CPP_SPEECH_FAMILIES
        },
    )


def _fake_server(
    path: Path,
    *,
    revision: str = _SHORT,
    backends: str = "cpu,vulkan",
    devices: str = "VK:0 AMD Radeon\nCPU:0 host",
    specs: bool = True,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if specs:
        directory = path.parent.parent / "model_specs"
        directory.mkdir(parents=True, exist_ok=True)
        for family in audio_cpp_speech.AUDIO_CPP_SPEECH_FAMILIES:
            (directory / f"{family}.json").write_bytes(family.encode())
    if sys.platform == "win32":
        cmd = path.with_suffix(".cmd")
        cmd.write_text(
            "@echo off\n"
            'if "%~1"=="--version" (\n'
            "  echo audio.cpp dev\n"
            f"  echo git: {revision} 2026-11-30\n"
            f"  echo backends: {backends}\n"
            ") else (\n"
            '  if "%~1"=="--list-devices" (\n'
            + "".join(f"    echo {line}\n" for line in devices.splitlines())
            + "  )\n"
            ")\n"
        )
        return cmd
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  echo 'audio.cpp dev'\n"
        f"  echo 'git: {revision} 2026-11-30'\n"
        f"  echo 'backends: {backends}'\n"
        'elif [ "$1" = "--list-devices" ]; then\n'
        + "".join(f"  echo '{line}'\n" for line in devices.splitlines())
        + "fi\n"
    )
    path.chmod(0o755)
    return path


def _facts(tmp_path: Path, env: dict[str, str]) -> NodeFacts:
    return gather_node_facts(env=env, platform="linux", drm_root=tmp_path / "drm")


def test_node_without_a_speech_server_reports_nothing(tmp_path: Path) -> None:
    """Facts and tags are unchanged on a node that has no speech server."""
    facts = _facts(tmp_path, {})

    assert facts.audio_cpp_speech_lanes == ()
    derivation = derive_node_backends(facts)
    assert not any(tag.startswith("audio_cpp_speech") for tag in derivation.backends)
    assert not any("speech" in conflict.message for conflict in derivation.conflicts)


def test_probe_accepts_the_abbreviated_pinned_revision(tmp_path: Path) -> None:
    """The server prints a short commit; a prefix of the pin is the pinned build."""
    binary = _fake_server(tmp_path / "pkg/bin/audiocpp_server")

    probe = probe_audio_cpp_speech(str(binary))

    assert probe.outcome == "ready"
    assert probe.computes == ("cpu", "vulkan")


@pytest.mark.parametrize("revision", ["4d88768", _SHORT[:6], "0" * 40])
def test_probe_refuses_another_release_or_a_too_short_revision(
    tmp_path: Path, revision: str
) -> None:
    """A music-pin server, or an ambiguous revision, is not the speech build."""
    binary = _fake_server(tmp_path / "pkg/bin/audiocpp_server", revision=revision)

    probe = probe_audio_cpp_speech(str(binary))

    assert probe.outcome == "failed"
    assert "speech build" in probe.detail


def test_primary_server_serves_every_lane_its_probe_lists(tmp_path: Path) -> None:
    """One executable built with Vulkan advertises the CPU and Vulkan lanes."""
    binary = _fake_server(tmp_path / "pkg/bin/audiocpp_server")
    facts = _facts(tmp_path, {"SKULK_AUDIO_CPP_SPEECH_BIN": str(binary)})

    derivation = derive_node_backends(facts)

    assert {
        tag for tag in derivation.backends if tag.startswith("audio_cpp_speech")
    } == {"audio_cpp_speech", "audio_cpp_speech-cpu", "audio_cpp_speech-vulkan"}
    assert not any(
        tag.startswith("audio_cpp_speech") for tag in derivation.on_demand_backends
    )
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    builds = engine_build_inventory(derivation.installed_backends, facts)
    assert builds["audio_cpp_speech-vulkan"] == f"audio.cpp-speech@sha256:{digest}"
    assert builds["audio_cpp_speech"] == f"audio.cpp-speech@sha256:{digest}"


def test_lane_server_serves_only_its_lane_and_reports_its_own_build(
    tmp_path: Path,
) -> None:
    """A CUDA executable beside the primary one keeps a separate build identity."""
    primary = _fake_server(
        tmp_path / "cpu/bin/audiocpp_server", backends="cpu", devices="CPU:0 host"
    )
    cuda = _fake_server(
        tmp_path / "cuda/bin/audiocpp_server",
        backends="cpu,cuda",
        devices="CUDA:0 NVIDIA\nCPU:0 host\n# cuda",
    )
    facts = _facts(
        tmp_path,
        {
            "SKULK_AUDIO_CPP_SPEECH_BIN": str(primary),
            "SKULK_AUDIO_CPP_SPEECH_CUDA_BIN": str(cuda),
        },
    )

    derivation = derive_node_backends(facts)
    builds = engine_build_inventory(derivation.installed_backends, facts)

    assert {"audio_cpp_speech-cpu", "audio_cpp_speech-cuda"} <= derivation.backends
    assert "audio_cpp_speech-vulkan" not in derivation.backends
    assert builds["audio_cpp_speech-cuda"] != builds["audio_cpp_speech-cpu"]
    assert builds["audio_cpp_speech-cuda"].endswith(
        hashlib.sha256(cuda.read_bytes()).hexdigest()
    )
    assert builds["audio_cpp_speech"] == builds["audio_cpp_speech-cpu"]


def test_lane_server_without_its_device_is_a_loud_conflict(tmp_path: Path) -> None:
    """A Vulkan build with no Vulkan device advertises nothing and says why."""
    vulkan = _fake_server(
        tmp_path / "vk/bin/audiocpp_server", backends="cpu,vulkan", devices="CPU:0 host"
    )
    facts = _facts(tmp_path, {"SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN": str(vulkan)})

    derivation = derive_node_backends(facts)

    assert not any(tag.startswith("audio_cpp_speech") for tag in derivation.backends)
    conflict = next(c for c in derivation.conflicts if "speech" in c.message)
    assert conflict.code == "invalid_engine_binary"
    assert "no usable vulkan device" in conflict.message
    assert "SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN" in conflict.remediation


def test_missing_model_specs_keep_the_server_unadvertised(tmp_path: Path) -> None:
    """A server without the pinned specs cannot validate requests; it stays out."""
    binary = _fake_server(tmp_path / "pkg/bin/audiocpp_server", specs=False)
    facts = _facts(tmp_path, {"SKULK_AUDIO_CPP_SPEECH_BIN": str(binary)})

    derivation = derive_node_backends(facts)

    assert not any(tag.startswith("audio_cpp_speech") for tag in derivation.backends)
    assert any("model spec" in conflict.message for conflict in derivation.conflicts)


def test_missing_configured_path_is_a_conflict(tmp_path: Path) -> None:
    """A variable that names no file is reported, not silently ignored."""
    facts = _facts(tmp_path, {"SKULK_AUDIO_CPP_SPEECH_BIN": str(tmp_path / "absent")})

    derivation = derive_node_backends(facts)

    assert any(
        "audio.cpp speech is unavailable: missing" in conflict.message
        for conflict in derivation.conflicts
    )


def _wheel(variant: str, machine: str) -> AudioCppSpeechWheel:
    return AudioCppSpeechWheel(
        filename=(
            f"skulk_audio_cpp_speech_{variant}-0.9.7.post1-py3-none-"
            f"manylinux_2_35_{machine}.whl"
        ),
        sha256="1" * 64,
        binary_sha256="2" * 64,
        cuda_targets=frozenset({"nvidia:sm-12.1"}) if variant == "cuda" else frozenset(),
    )


def test_installable_lane_is_offered_on_demand_with_its_bare_tag(
    tmp_path: Path,
) -> None:
    """A lane the node could install is placeable and marked as not installed."""
    facts = _facts(tmp_path, {}).model_copy(
        update={
            "audio_cpp_speech_installable_builds": {
                "audio_cpp_speech-cpu": _wheel("cpu", "x86_64").build_identity
            }
        }
    )

    derivation = derive_node_backends(facts)

    offered = {"audio_cpp_speech", "audio_cpp_speech-cpu"}
    assert offered <= derivation.backends
    assert offered <= derivation.on_demand_backends
    assert not offered & derivation.installed_backends


def test_offer_beside_an_installed_lane_leaves_the_bare_tag_installed(
    tmp_path: Path,
) -> None:
    """Only the missing lane reads as on demand when another lane is installed."""
    binary = _fake_server(
        tmp_path / "pkg/bin/audiocpp_server", backends="cpu", devices="CPU:0 host"
    )
    facts = _facts(tmp_path, {"SKULK_AUDIO_CPP_SPEECH_BIN": str(binary)}).model_copy(
        update={
            "audio_cpp_speech_installable_builds": {
                "audio_cpp_speech-cpu": "audio.cpp-speech@sha256:" + "3" * 64,
                "audio_cpp_speech-vulkan": "audio.cpp-speech@sha256:" + "4" * 64,
            }
        }
    )

    derivation = derive_node_backends(facts)

    assert derivation.on_demand_backends & {
        "audio_cpp_speech",
        "audio_cpp_speech-cpu",
        "audio_cpp_speech-vulkan",
    } == {"audio_cpp_speech-vulkan"}


def test_eligibility_follows_published_wheels_hardware_and_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offers need a published wheel, the lane's hardware, and install policy."""
    monkeypatch.setattr(
        audio_cpp_speech,
        "AUDIO_CPP_SPEECH_WHEELS",
        {
            ("cpu", "linux", "x86_64"): _wheel("cpu", "x86_64"),
            ("vulkan", "linux", "x86_64"): _wheel("vulkan", "x86_64"),
            ("cuda", "linux", "x86_64"): _wheel("cuda", "x86_64"),
        },
    )
    monkeypatch.setattr(audio_cpp_speech.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        audio_cpp_speech, "platform_tags", lambda: iter(("manylinux_2_35_x86_64",))
    )
    facts = _facts(tmp_path, {})

    def offers(classes: set[str], env: dict[str, str]) -> set[str]:
        return set(
            audio_cpp_speech.installable_audio_cpp_speech_builds(
                facts, frozenset(classes), environ=env
            )
        )

    # No GPU observed: the CPU lane only.
    assert offers(set(), {}) == {"audio_cpp_speech-cpu"}
    assert offers(set(), {"SKULK_NO_ENGINE_AUTOPROVISION": "1"}) == set()
    assert offers(set(), {"SKULK_NODE_PARTICIPATION": "management"}) == set()
    # A wheel for another architecture is not this host's.
    monkeypatch.setattr(audio_cpp_speech.platform, "machine", lambda: "aarch64")
    assert offers(set(), {}) == set()


def test_speech_gate_admits_the_speech_engine_and_no_other_card() -> None:
    """A speech card keeps the lane; a text card naming it does not."""
    declared = frozenset({"mlx_audio", "audio_cpp_speech"})
    lanes = {"audio_cpp_speech-cpu", "audio_cpp_speech-vulkan", "audio_cpp_speech-cuda"}

    # The bare engine name means every lane; placement only ever picks a lane.
    assert platform_compatible_backends(
        declared, card_serves_vision=False, card_serves_speech=True
    ) == frozenset({"mlx_audio"} | lanes)
    # A card that names lanes keeps exactly those.
    assert platform_compatible_backends(
        frozenset({"audio_cpp_speech-cuda"}),
        card_serves_vision=False,
        card_serves_speech=True,
    ) == frozenset({"audio_cpp_speech-cuda"})
    assert platform_compatible_backends(
        declared | {"llama_server"}, card_serves_vision=False
    ) == frozenset({"mlx_audio", "llama_server"})
