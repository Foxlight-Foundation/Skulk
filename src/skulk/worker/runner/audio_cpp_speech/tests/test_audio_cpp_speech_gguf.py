"""The speech runner learns a model's audio.cpp family from the file itself."""

import struct
from pathlib import Path

import pytest

from skulk.worker.runner.audio_cpp_speech.gguf import read_audio_cpp_family


def _string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def _gguf(entries: list[tuple[str, bytes]], *, declared: int | None = None) -> bytes:
    body = b"".join(_string(key) + value for key, value in entries)
    return (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, len(entries) if declared is None else declared)
        + body
    )


def _text(value: str) -> bytes:
    return struct.pack("<I", 8) + _string(value)


_BEFORE: list[tuple[str, bytes]] = [
    ("general.architecture", _text("audiocpp")),
    ("general.alignment", struct.pack("<I", 4) + struct.pack("<I", 32)),
    (
        "names",
        struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", 2)
        + _string("a") + _string("bc"),
    ),
    (
        "ranks",
        struct.pack("<I", 9) + struct.pack("<I", 5) + struct.pack("<Q", 3) + b"\0" * 12,
    ),
    ("audiocpp.model_spec.version", struct.pack("<I", 4) + struct.pack("<I", 1)),
]


def test_family_is_read_past_other_values(tmp_path: Path) -> None:
    """Strings, scalars and arrays before the family key are skipped."""
    path = tmp_path / "model.gguf"
    path.write_bytes(
        _gguf([*_BEFORE, ("audiocpp.model_spec.family", _text("parakeet_tdt"))])
        + b"\0" * 64
    )

    assert read_audio_cpp_family(path) == "parakeet_tdt"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"GGML" + b"\0" * 32, "is not a GGUF file"),
        (_gguf(_BEFORE), "declares no audio.cpp model family"),
        (_gguf(_BEFORE, declared=9), "ends before its metadata does"),
        (_gguf([], declared=10**6), "too many metadata keys"),
        (
            _gguf([("audiocpp.model_spec.family", struct.pack("<I", 4) + b"\0" * 4)]),
            "family is not a string",
        ),
        (
            _gguf([("x", struct.pack("<I", 8) + struct.pack("<Q", 2**40))]),
            "oversized string",
        ),
        (_gguf([("x", struct.pack("<I", 99))]), "unknown value type"),
    ],
)
def test_other_files_are_refused_with_a_reason(
    tmp_path: Path, content: bytes, message: str
) -> None:
    """A text GGUF, a truncated file or a hostile header never yields a family."""
    path = tmp_path / "model.gguf"
    path.write_bytes(content)

    with pytest.raises(ValueError, match=message):
        read_audio_cpp_family(path)
