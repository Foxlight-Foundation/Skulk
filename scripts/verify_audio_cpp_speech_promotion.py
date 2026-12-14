"""Verify the audio.cpp speech wheels selected for publication.

Publication promotes the exact bytes of an earlier successful workflow run. The
caller names each wheel to publish and its SHA-256; this script returns only
those files, after checking that every name is a speech engine wheel of one
package version and that the bytes on disk have the stated digest. A wheel that
was downloaded but not named is never published.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import cast

_DIGEST = re.compile(r"[0-9a-f]{64}")
_WHEEL = re.compile(
    r"skulk_audio_cpp_speech_(?P<variant>cpu|vulkan|cuda)-"
    r"(?P<version>[0-9]+(?:\.[0-9]+)*(?:\.post[0-9]+)?)-"
    r"py3-none-(?P<platform>manylinux_2_35_x86_64|manylinux_2_35_aarch64|win_amd64)\.whl"
)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject a JSON object that names one wheel twice."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate expected wheel: {key}")
        result[key] = value
    return result


def verify_artifacts(directory: Path, expected_sha256: str) -> tuple[Path, ...]:
    """Check the named wheels and return the paths that may be published.

    Args:
        directory: Folder holding the wheels downloaded from the source run.
        expected_sha256: JSON object mapping each wheel filename to publish to
            its lowercase SHA-256.

    Returns:
        The named wheels, sorted by filename.

    Raises:
        ValueError: The selection is empty or malformed, names a file that is
            not a speech engine wheel, mixes package versions, names a missing
            file, or a file's bytes differ from the stated digest.
    """
    decoded = cast("object", json.loads(expected_sha256, object_pairs_hook=_unique_object))
    if not isinstance(decoded, dict) or not decoded:
        raise ValueError("promotion requires a filename-to-SHA-256 JSON object")
    expected: dict[str, str] = {}
    versions: set[str] = set()
    for name, digest in cast("dict[object, object]", decoded).items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise ValueError("wheel names and digests must be strings")
        selected = _WHEEL.fullmatch(name)
        if selected is None:
            raise ValueError(f"not an audio.cpp speech engine wheel: {name}")
        if _DIGEST.fullmatch(digest) is None:
            raise ValueError(f"invalid SHA-256 for {name}")
        versions.add(selected.group("version"))
        expected[name] = digest
    if len(versions) != 1:
        raise ValueError("promotion requires wheels of one package version")
    wheels: list[Path] = []
    for name in sorted(expected):
        wheel = directory / name
        if not wheel.is_file():
            raise ValueError(f"selected wheel is missing: {name}")
        digest = hashlib.sha256()
        with wheel.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected[name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        wheels.append(wheel)
    return tuple(wheels)


def main() -> None:
    """Print the only paths authorized for attestation and publication."""
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: verify_audio_cpp_speech_promotion.py DIRECTORY EXPECTED_SHA256_JSON"
        )
    for wheel in verify_artifacts(Path(sys.argv[1]), sys.argv[2]):
        print(wheel)


if __name__ == "__main__":
    main()
