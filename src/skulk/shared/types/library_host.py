"""Which computer holds the cluster's Sovereign Library, carried on telemetry."""

from typing import Final

from pydantic import ConfigDict, Field

from skulk.utils.pydantic_ext import FrozenModel, TaggedModel

LIBRARY_ADVERT_SECONDS: Final = 10.0
"""How often a node repeats its reading. Telemetry has no replay."""

MAX_LIBRARY_REVISION: Final = 2**53 - 1
"""Largest revision every JSON client can represent exactly."""


class LibraryRecord(FrozenModel):
    """One explicit choice of the computer that holds the Library.

    The highest revision is the cluster's current choice. Two different
    Libraries at the same revision, which joining two clusters can produce,
    are a conflict for the operator to settle and never a guess.
    """

    library_id: str = Field(
        pattern=r"^[0-9a-f]{32}$", description="Random identity of this Library."
    )
    install_id: str = Field(
        min_length=1,
        max_length=64,
        description="Stable installation ID of the computer that holds it.",
    )
    name: str = Field(
        max_length=255, description="That computer's name when it was last seen."
    )
    revision: int = Field(
        ge=1,
        le=MAX_LIBRARY_REVISION,
        description="Order of this choice among all choices the cluster has made.",
    )


class NodeLibrary(TaggedModel):
    """What one node holds, and what it remembers the cluster chose.

    Remembering is what lets any computer say the Library is offline instead
    of claiming it was never set up. Readings carry no path or drive name.
    """

    model_config = ConfigDict(frozen=True)

    owned: LibraryRecord | None = Field(
        default=None, description="The Library this node holds, in use or not."
    )
    known: LibraryRecord | None = Field(
        default=None, description="The newest choice this node has seen."
    )
    can_hold: bool = Field(
        default=False,
        description="Whether this node's operating system can hold a Library.",
    )
