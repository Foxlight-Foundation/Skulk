"""The speech engine package is assembled and promoted only from pinned bytes."""

import hashlib
import json
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Callable, Protocol, cast

import pytest

_REPOSITORY = Path(__file__).resolve().parents[4]
_PACKAGE = _REPOSITORY / "packaging" / "skulk-audio-cpp-speech"
_REVISION = "a" * 40


class AssembleModule(Protocol):
    """Typed contract for the standalone package assembly script."""

    def load_pin(self, path: Path | None = None) -> dict[str, object]:
        """Return the parsed pin."""
        ...

    def assemble(
        self,
        *,
        variant: str,
        source: Path,
        binary: Path,
        out: Path,
        runtime_libraries: tuple[Path, ...] = (),
        pin: dict[str, object] | None = None,
        revision: str | None = None,
    ) -> Path:
        """Write one buildable wheel project."""
        ...

    def required_wheel_members(
        self, variant: str, pin: dict[str, object], *, windows: bool = False
    ) -> frozenset[str]:
        """Return the members a wheel must contain."""
        ...


class PromotionModule(Protocol):
    """Typed contract for the standalone promotion verifier."""

    verify_artifacts: Callable[[Path, str], tuple[Path, ...]]


class HatchBuildModule(Protocol):
    """Typed contract for the generated hatchling wheel tag hook."""

    def wheel_tag(self, system: str, machine: str) -> str:
        """Resolve the binary wheel tag for a target host."""
        ...


def _load(script: Path, name: str) -> object:
    spec = spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assemble() -> AssembleModule:
    return cast(
        AssembleModule, _load(_PACKAGE / "assemble.py", "audio_cpp_speech_assemble")
    )


def _verifier() -> PromotionModule:
    return cast(
        PromotionModule,
        _load(
            _REPOSITORY / "scripts" / "verify_audio_cpp_speech_promotion.py",
            "audio_cpp_speech_promotion",
        ),
    )


def _source(tmp_path: Path, pin: dict[str, object]) -> tuple[Path, dict[str, object]]:
    """Build a stand-in checkout and a pin whose spec digests match it."""
    source = tmp_path / "source"
    (source / "model_specs").mkdir(parents=True)
    digests: dict[str, str] = {}
    for family in cast(list[str], pin["families"]):
        data = json.dumps({"family": family}).encode()
        (source / "model_specs" / f"{family}.json").write_bytes(data)
        digests[f"{family}.json"] = hashlib.sha256(data).hexdigest()
    for relative in cast(dict[str, str], pin["licenses"]).values():
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"license text of {relative}\n", encoding="utf-8")
    return source, {**pin, "source_revision": _REVISION, "model_spec_sha256": digests}


def _binary(tmp_path: Path) -> Path:
    binary = tmp_path / "audiocpp_server"
    binary.write_bytes(b"\x7fELF stand-in")
    return binary


def test_pin_names_one_spec_digest_per_family_and_a_full_revision() -> None:
    """The checked-in pin is complete enough to assemble from."""
    pin = _assemble().load_pin()

    families = cast(list[str], pin["families"])
    digests = cast(dict[str, str], pin["model_spec_sha256"])
    assert set(digests) == {f"{family}.json" for family in families}
    assert all(len(digest) == 64 for digest in digests.values())
    assert len(cast(str, pin["source_revision"])) == 40
    assert "AUDIO_CPP_LICENSE.txt" in cast(dict[str, str], pin["licenses"])


@pytest.mark.parametrize("variant", ["cpu", "vulkan", "cuda"])
def test_assembles_a_complete_project_for_each_variant(
    tmp_path: Path, variant: str
) -> None:
    """Each variant gets its own distribution name around the same payload."""
    module = _assemble()
    source, pin = _source(tmp_path, module.load_pin())

    out = module.assemble(
        variant=variant,
        source=source,
        binary=_binary(tmp_path),
        out=tmp_path / "out",
        pin=pin,
        revision=_REVISION,
    )

    package = out / "src" / f"skulk_audio_cpp_speech_{variant}"
    project = (out / "pyproject.toml").read_text(encoding="utf-8")
    assert f'name = "skulk-audio-cpp-speech-{variant}"' in project
    assert f'version = "{pin["package_version"]}"' in project
    assert "@" not in project
    initializer = (package / "__init__.py").read_text(encoding="utf-8")
    assert f'SOURCE_REVISION = "{_REVISION}"' in initializer
    assert os.name == "nt" or (
        (package / "bin" / "audiocpp_server").stat().st_mode & 0o111
    )
    produced = {
        path.relative_to(out / "src").as_posix()
        for path in package.rglob("*")
        if path.is_file()
    }
    assert module.required_wheel_members(variant, pin) <= produced
    notices = (package / "licenses" / "THIRD_PARTY_NOTICES.txt").read_text(
        encoding="utf-8"
    )
    assert _REVISION in notices


def test_refuses_a_checkout_at_another_revision(tmp_path: Path) -> None:
    """A build from the wrong source is never packaged under the pinned name."""
    module = _assemble()
    source, pin = _source(tmp_path, module.load_pin())

    with pytest.raises(ValueError, match="but the pin is"):
        module.assemble(
            variant="cpu",
            source=source,
            binary=_binary(tmp_path),
            out=tmp_path / "out",
            pin=pin,
            revision="b" * 40,
        )
    assert not (tmp_path / "out").exists()


def test_refuses_a_changed_model_spec(tmp_path: Path) -> None:
    """A model spec that differs from the pinned digest stops the assembly."""
    module = _assemble()
    source, pin = _source(tmp_path, module.load_pin())
    first = cast(list[str], pin["families"])[0]
    (source / "model_specs" / f"{first}.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="has SHA-256"):
        module.assemble(
            variant="cpu",
            source=source,
            binary=_binary(tmp_path),
            out=tmp_path / "out",
            pin=pin,
            revision=_REVISION,
        )


def test_refuses_a_missing_license(tmp_path: Path) -> None:
    """A wheel is not assembled without every license text the pin lists."""
    module = _assemble()
    source, pin = _source(tmp_path, module.load_pin())
    (source / "LICENSE").unlink()

    with pytest.raises(FileNotFoundError, match="license is missing"):
        module.assemble(
            variant="cpu",
            source=source,
            binary=_binary(tmp_path),
            out=tmp_path / "out",
            pin=pin,
            revision=_REVISION,
        )


def _wheels(directory: Path, names: list[str]) -> dict[str, str]:
    expected: dict[str, str] = {}
    for name in names:
        data = name.encode()
        (directory / name).write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    return expected


_VULKAN = "skulk_audio_cpp_speech_vulkan-0.9.7.post1-py3-none-manylinux_2_35_x86_64.whl"
_CUDA = "skulk_audio_cpp_speech_cuda-0.9.7.post1-py3-none-manylinux_2_35_aarch64.whl"
_CPU = "skulk_audio_cpp_speech_cpu-0.9.7.post1-py3-none-manylinux_2_35_x86_64.whl"


def test_promotes_only_the_named_wheels(tmp_path: Path) -> None:
    """A wheel that was downloaded but not named is not published."""
    expected = _wheels(tmp_path, [_VULKAN, _CUDA, _CPU])
    selection = {name: expected[name] for name in (_VULKAN, _CUDA)}

    verified = _verifier().verify_artifacts(tmp_path, json.dumps(selection))

    assert [wheel.name for wheel in verified] == sorted(selection)


def test_refuses_changed_bytes(tmp_path: Path) -> None:
    """Bytes that differ from the stated digest are never published."""
    expected = _wheels(tmp_path, [_VULKAN])
    (tmp_path / _VULKAN).write_bytes(b"rebuilt")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _verifier().verify_artifacts(tmp_path, json.dumps(expected))


@pytest.mark.parametrize(
    ("selection", "message"),
    [
        ("{}", "filename-to-SHA-256"),
        (
            json.dumps(
                {"skulk_audio_cpp_vulkan-0.8.2.post5-py3-none-win_amd64.whl": "0" * 64}
            ),
            "not an audio.cpp speech engine wheel",
        ),
        (json.dumps({_VULKAN: "xyz"}), "invalid SHA-256"),
        (json.dumps({_VULKAN: "0" * 64}), "selected wheel is missing"),
        (
            json.dumps(
                {
                    _VULKAN: "0" * 64,
                    _CUDA.replace("0.9.7.post1", "0.9.7.post2"): "0" * 64,
                }
            ),
            "one package version",
        ),
        (f'{{"{_VULKAN}": "{"0" * 64}", "{_VULKAN}": "{"1" * 64}"}}', "duplicate"),
    ],
)
def test_refuses_a_malformed_selection(
    tmp_path: Path, selection: str, message: str
) -> None:
    """Every malformed selection is refused before anything is returned."""
    with pytest.raises(ValueError, match=message):
        _verifier().verify_artifacts(tmp_path, selection)


def test_assembles_windows_exe_project_and_promotes_win_amd64_wheels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows speech packages keep audiocpp_server.exe, bundled DLLs, and win_amd64 tags."""
    module = _assemble()
    source, pin = _source(tmp_path, module.load_pin())
    exe = tmp_path / "audiocpp_server.exe"
    exe.write_bytes(b"MZ stand-in")
    dll = tmp_path / "cublas64_12.dll"
    dll.write_bytes(b"MZ cublas")

    out = module.assemble(
        variant="cuda",
        source=source,
        binary=exe,
        out=tmp_path / "win-out",
        runtime_libraries=(dll,),
        pin=pin,
        revision=_REVISION,
    )

    package = out / "src" / "skulk_audio_cpp_speech_cuda"
    assert (package / "bin" / "audiocpp_server.exe").read_bytes() == b"MZ stand-in"
    assert (package / "lib" / "cublas64_12.dll").read_bytes() == b"MZ cublas"
    produced = {
        path.relative_to(out / "src").as_posix()
        for path in package.rglob("*")
        if path.is_file()
    }
    assert module.required_wheel_members("cuda", pin, windows=True) <= produced

    class _HatchStub(ModuleType):
        BuildHookInterface: type[object] = object

    for mod_name in (
        "hatchling",
        "hatchling.builders",
        "hatchling.builders.hooks",
        "hatchling.builders.hooks.plugin",
        "hatchling.builders.hooks.plugin.interface",
    ):
        monkeypatch.setitem(sys.modules, mod_name, _HatchStub(mod_name))
    hatch_hook = cast(
        HatchBuildModule, _load(out / "hatch_build.py", "audio_cpp_speech_hatch")
    )
    assert hatch_hook.wheel_tag("win32", "AMD64") == "py3-none-win_amd64"
    assert hatch_hook.wheel_tag("win32", "x86_64") == "py3-none-win_amd64"

    win_wheel = (
        "skulk_audio_cpp_speech_cuda-0.9.7.post1-py3-none-win_amd64.whl"
    )
    promo_dir = tmp_path / "promo"
    promo_dir.mkdir()
    expected = _wheels(promo_dir, [win_wheel])
    verified = _verifier().verify_artifacts(promo_dir, json.dumps(expected))
    assert [wheel.name for wheel in verified] == [win_wheel]
