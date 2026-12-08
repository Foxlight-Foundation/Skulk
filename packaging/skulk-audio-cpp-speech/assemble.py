"""Assemble one audio.cpp speech engine wheel project from a built server.

The three compute variants (cpu, vulkan, cuda) differ only in the executable
and in the distribution name, so this script fills one template instead of
keeping three near-identical package directories. It copies nothing it has not
checked: the source checkout must be at the pinned revision, and every model
spec must have the pinned SHA-256.

Usage::

    python assemble.py --variant vulkan --source /tmp/audio-cpp-src \\
        --binary /tmp/audio-cpp-build/bin/audiocpp_server --out /tmp/package

Then build the wheel with ``uv build --wheel /tmp/package``. Standard library
only, so it runs before any environment exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final, cast

VARIANTS: Final = ("cpu", "vulkan", "cuda")
_ROOT: Final = Path(__file__).resolve().parent


def load_pin(path: Path | None = None) -> dict[str, object]:
    """Return the pinned source, version, families, spec digests and licenses."""
    loaded = cast(
        object, json.loads((path or _ROOT / "pin.json").read_text(encoding="utf-8"))
    )
    if not isinstance(loaded, dict):
        raise ValueError("pin.json must hold one JSON object")
    return cast(dict[str, object], loaded)


def _string_map(pin: dict[str, object], key: str) -> dict[str, str]:
    """Return one string-to-string table of the pin, or fail on another shape."""
    value = pin.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"pin.json {key} must be an object")
    table = cast(dict[object, object], value)
    result: dict[str, str] = {}
    for name, item in table.items():
        if not isinstance(name, str) or not isinstance(item, str):
            raise ValueError(f"pin.json {key} must map strings to strings")
        result[name] = item
    return result


def _string(pin: dict[str, object], key: str) -> str:
    """Return one string field of the pin."""
    value = pin.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"pin.json {key} must be a non-empty string")
    return value


def families(pin: dict[str, object]) -> tuple[str, ...]:
    """Return the model families the pinned build compiles in."""
    value = pin.get("families")
    if not isinstance(value, list) or not value:
        raise ValueError("pin.json families must be a non-empty list")
    names: list[str] = []
    for item in cast(list[object], value):
        if not isinstance(item, str) or not item:
            raise ValueError("pin.json families must hold non-empty strings")
        names.append(item)
    return tuple(names)


def _sha256(path: Path) -> str:
    """Return the SHA-256 of one file, read in bounded pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_revision(source: Path) -> str:
    """Return the commit the source checkout is at."""
    return subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _render(text: str, values: dict[str, str]) -> str:
    """Fill every ``@NAME@`` placeholder and refuse one left unfilled."""
    for name, value in values.items():
        text = text.replace(f"@{name}@", value)
    unfilled = re.search(r"@[A-Z_]+@", text)
    if unfilled is not None:
        raise ValueError(f"template placeholder left unfilled: {unfilled.group(0)}")
    return text


def assemble(
    *,
    variant: str,
    source: Path,
    binary: Path,
    out: Path,
    runtime_libraries: tuple[Path, ...] = (),
    pin: dict[str, object] | None = None,
    revision: str | None = None,
) -> Path:
    """Write a buildable wheel project for one variant and return its root.

    Args:
        variant: ``cpu``, ``vulkan`` or ``cuda``.
        source: audio.cpp checkout the server was built from.
        binary: The built ``audiocpp_server`` executable.
        out: Directory to create. It must not exist.
        runtime_libraries: Shared libraries to ship beside the executable.
        pin: Parsed ``pin.json``; read from this directory when omitted.
        revision: Commit of ``source``; read with git when omitted.

    Raises:
        ValueError: The checkout, a model spec or an argument does not match
            the pin.
        FileNotFoundError: A pinned file is missing from the checkout.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    pinned = pin if pin is not None else load_pin()
    expected_revision = _string(pinned, "source_revision")
    actual_revision = revision if revision is not None else source_revision(source)
    if actual_revision != expected_revision:
        raise ValueError(
            f"audio.cpp checkout is at {actual_revision}, "
            f"but the pin is {expected_revision}"
        )
    if not binary.is_file():
        raise FileNotFoundError(f"audio.cpp server was not built: {binary}")
    if out.exists():
        raise ValueError(f"output directory already exists: {out}")

    family_names = families(pinned)
    spec_digests = _string_map(pinned, "model_spec_sha256")
    if set(spec_digests) != {f"{family}.json" for family in family_names}:
        raise ValueError("pin.json must pin exactly one model spec per family")
    licenses = _string_map(pinned, "licenses")

    module = f"skulk_audio_cpp_speech_{variant}"
    package = out / "src" / module
    values = {
        "VARIANT": variant,
        "VERSION": _string(pinned, "package_version"),
        "SOURCE_REVISION": expected_revision,
        "SOURCE_RELEASE": _string(pinned, "source_release"),
        "FAMILIES": repr(family_names),
        "FAMILY_LIST": ", ".join(f"`{family}`" for family in family_names),
    }
    template = _ROOT / "template"
    (package / "bin").mkdir(parents=True)
    # Templates carry an ``.in`` suffix: with placeholders they are not yet
    # valid TOML or Python, and tools that scan the repository must skip them.
    for name in ("pyproject.toml", "hatch_build.py", "README.md"):
        (out / name).write_text(
            _render((template / f"{name}.in").read_text(encoding="utf-8"), values),
            encoding="utf-8",
        )
    (package / "__init__.py").write_text(
        _render(
            (template / "package" / "__init__.py.in").read_text(encoding="utf-8"),
            values,
        ),
        encoding="utf-8",
    )

    binary_name = (
        "audiocpp_server.exe"
        if binary.suffix.lower() == ".exe"
        else "audiocpp_server"
    )
    packaged_binary = package / "bin" / binary_name
    shutil.copyfile(binary, packaged_binary)
    packaged_binary.chmod(0o755)
    if runtime_libraries:
        (package / "lib").mkdir()
        for library in runtime_libraries:
            shutil.copyfile(library, package / "lib" / library.name)

    (package / "model_specs").mkdir()
    for name, expected in sorted(spec_digests.items()):
        spec = source / "model_specs" / name
        if not spec.is_file():
            raise FileNotFoundError(f"model spec is missing from the checkout: {name}")
        actual = _sha256(spec)
        if actual != expected:
            raise ValueError(f"model spec {name} has SHA-256 {actual}, not {expected}")
        shutil.copyfile(spec, package / "model_specs" / name)

    (package / "licenses").mkdir()
    notice = [
        "This package includes a server built from audio.cpp source commit",
        f"{expected_revision}. Its upstream Apache-2.0",
        "license is AUDIO_CPP_LICENSE.txt. The following licenses are copied from",
        "that same source commit for third-party code in the server build:",
        "",
    ]
    for name, relative in sorted(licenses.items()):
        original = source / relative
        if not original.is_file():
            raise FileNotFoundError(f"license is missing from the checkout: {relative}")
        shutil.copyfile(original, package / "licenses" / name)
        if name != "AUDIO_CPP_LICENSE.txt":
            notice.append(f"{name:<27}{relative}")
    notice += [
        "",
        "external/llama_tokenizer carries no license file in that commit. Its",
        "sources are llama.cpp's tokenizer, which is MIT licensed by the ggml",
        "authors: the license and copyright holder of GGML_LICENSE.txt.",
        "",
        "Model weights are not contained in this package. They retain their",
        "original licenses, identified by the separately downloaded Skulk model",
        "cards.",
        "",
    ]
    (package / "licenses" / "THIRD_PARTY_NOTICES.txt").write_text(
        "\n".join(notice), encoding="utf-8"
    )
    return out


def required_wheel_members(
    variant: str, pin: dict[str, object], *, windows: bool = False
) -> frozenset[str]:
    """Return the archive members every wheel of this variant must contain."""
    module = f"skulk_audio_cpp_speech_{variant}"
    binary_name = "audiocpp_server.exe" if windows else "audiocpp_server"
    members = {f"{module}/bin/{binary_name}"}
    members |= {f"{module}/model_specs/{family}.json" for family in families(pin)}
    members |= {
        f"{module}/licenses/{name}"
        for name in (*_string_map(pin, "licenses"), "THIRD_PARTY_NOTICES.txt")
    }
    return frozenset(members)


def main(argv: list[str] | None = None) -> int:
    """Assemble one variant from command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runtime-library", action="append", type=Path, default=[])
    arguments = parser.parse_args(argv)
    variant = cast(str, arguments.variant)
    root = assemble(
        variant=variant,
        source=cast(Path, arguments.source),
        binary=cast(Path, arguments.binary),
        out=cast(Path, arguments.out),
        runtime_libraries=tuple(cast(list[Path], arguments.runtime_library)),
    )
    print(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
