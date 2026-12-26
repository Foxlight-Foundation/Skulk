"""Keep request contents that cannot be recorded or sent out of the cluster.

JSON allows three things the event log and the network format do not: half of a
surrogate pair (a program cut a text in the middle of an emoji), whole numbers
beyond 64 bits, and very deep nesting.
"""

import json
from typing import Final, cast

_SMALLEST: Final = -(2**63)
_LARGEST: Final = 2**64 - 1
# Every node reads events back as JSON, which Pydantic refuses beyond 200 levels,
# and an event wraps a few levels around what the caller sent.
MAX_JSON_DEPTH: Final = 100


def repair_text(text: str) -> str:
    """Replace broken characters with U+FFFD; other text is returned as is."""
    if text.isascii():
        return text
    try:
        text.encode()
    except UnicodeEncodeError:
        # Joins escaped pairs that are complete, then replaces what is left.
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text


def clean_json(value: object, *, clamp: bool = False, _depth: int = 0) -> object:
    """Return ``value`` with broken characters repaired.

    Args:
        value: Parsed JSON.
        clamp: Refuse nothing and limit oversized whole numbers, for a record
            that must be written. An event nests a request a few levels deeper.

    Raises:
        ValueError: A number or the nesting is beyond what Skulk can carry.
    """
    if isinstance(value, str):
        return repair_text(value)
    if isinstance(value, int) and not _SMALLEST <= value <= _LARGEST:
        if clamp:
            return max(_SMALLEST, min(_LARGEST, value))
        raise ValueError("The request contains a whole number that is too large.")
    if isinstance(value, (dict, list, tuple)) and _depth >= MAX_JSON_DEPTH and not clamp:
        raise ValueError("The request is nested too deeply.")
    if isinstance(value, dict):
        return {
            clean_json(key, clamp=clamp): clean_json(
                item, clamp=clamp, _depth=_depth + 1
            )
            for key, item in cast(dict[object, object], value).items()
        }
    if isinstance(value, (list, tuple)):
        return [
            clean_json(item, clamp=clamp, _depth=_depth + 1)
            for item in cast(list[object], value)
        ]
    return value


def clean_json_bytes(body: bytes) -> bytes:
    """Return a JSON body with ``clean_json`` applied; bad JSON is unchanged."""
    try:
        parsed = cast(object, json.loads(body))
    except (ValueError, RecursionError):
        return body
    return json.dumps(clean_json(parsed)).encode()
