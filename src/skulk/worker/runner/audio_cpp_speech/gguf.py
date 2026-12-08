"""Read which audio.cpp model family a speech GGUF file is.

An audio.cpp GGUF states its own family in its header
(``audiocpp.model_spec.family``). The server must be told that family to load
the file, and the file is the authority on it: a card's ``family`` is Skulk's
own word for a model line and need not match audio.cpp's.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Final

FAMILY_KEY: Final = "audiocpp.model_spec.family"
_MAX_KEYS: Final = 4096
_MAX_KEY_BYTES: Final = 1024
_MAX_STRING_BYTES: Final = 64 * 1024 * 1024
_MAX_FAMILY_BYTES: Final = 128
_SCALAR_BYTES: Final[dict[int, int]] = {
    0: 1,  # uint8
    1: 1,  # int8
    2: 2,  # uint16
    3: 2,  # int16
    4: 4,  # uint32
    5: 4,  # int32
    6: 4,  # float32
    7: 1,  # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}
_STRING: Final = 8
_ARRAY: Final = 9


def _read(stream: BinaryIO, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("the GGUF header ends before its metadata does")
    return data


def _unsigned(stream: BinaryIO, width: int) -> int:
    """Read one little-endian unsigned integer of four or eight bytes."""
    return int.from_bytes(_read(stream, width), "little")


def _length(stream: BinaryIO, limit: int, what: str) -> int:
    length = _unsigned(stream, 8)
    if length > limit:
        raise ValueError(f"the GGUF header declares an oversized {what}")
    return length


def _skip_value(stream: BinaryIO, value_type: int, file_size: int) -> None:
    """Move past one metadata value without reading it into memory."""
    if value_type == _STRING:
        stream.seek(_length(stream, _MAX_STRING_BYTES, "string"), 1)
        return
    if value_type == _ARRAY:
        element_type = _unsigned(stream, 4)
        count = _length(stream, file_size, "array")
        if element_type == _STRING:
            for _ in range(count):
                stream.seek(_length(stream, _MAX_STRING_BYTES, "string"), 1)
                if stream.tell() > file_size:
                    raise ValueError("the GGUF header runs past the end of the file")
            return
        width = _SCALAR_BYTES.get(element_type)
        if width is None:
            raise ValueError("the GGUF header holds an unknown array element type")
        stream.seek(width * count, 1)
        return
    width = _SCALAR_BYTES.get(value_type)
    if width is None:
        raise ValueError("the GGUF header holds an unknown value type")
    stream.seek(width, 1)


def read_audio_cpp_family(path: Path) -> str:
    """Return the audio.cpp model family a GGUF file declares.

    Reads only the header, skipping every other value, so a multi-gigabyte
    file costs a few kilobytes of reading.

    Raises:
        ValueError: The file is not a GGUF, its header is malformed or
            oversized, or it declares no audio.cpp family.
        OSError: The file cannot be read.
    """
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        if _read(stream, 4) != b"GGUF":
            raise ValueError(f"{path.name} is not a GGUF file")
        _version = _unsigned(stream, 4)
        _tensors = _unsigned(stream, 8)
        keys = _unsigned(stream, 8)
        if keys > _MAX_KEYS:
            raise ValueError("the GGUF header declares too many metadata keys")
        for _ in range(keys):
            key = _read(stream, _length(stream, _MAX_KEY_BYTES, "key")).decode(
                "utf-8", errors="replace"
            )
            value_type = _unsigned(stream, 4)
            if key == FAMILY_KEY:
                if value_type != _STRING:
                    raise ValueError("the GGUF's audio.cpp family is not a string")
                family = _read(
                    stream, _length(stream, _MAX_FAMILY_BYTES, "family name")
                ).decode("utf-8", errors="replace")
                if not family:
                    break
                return family
            _skip_value(stream, value_type, file_size)
            if stream.tell() > file_size:
                raise ValueError("the GGUF header runs past the end of the file")
    raise ValueError(
        f"{path.name} declares no audio.cpp model family; it is not an "
        "audio.cpp speech model file"
    )
