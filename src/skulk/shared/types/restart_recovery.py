"""Restart recovery types shared with replicated state and telemetry.

``PlacementIntent`` lives here, not beside the record, because replicated
``State`` carries the intents a restore is bringing back, and the record
module imports ``State``.
"""

from datetime import datetime
from ipaddress import ip_address
from typing import cast
from uuid import UUID

from pydantic import ConfigDict, Field, field_validator

from skulk.shared.types.common import ModelId
from skulk.shared.types.engine_orders import RequiredEngine, omit_unconstrained_engine
from skulk.shared.types.worker.instances import InstanceId, InstanceMeta
from skulk.shared.types.worker.shards import Sharding
from skulk.utils.pydantic_ext import FrozenModel, TaggedModel

ADVERT_ADDRESS_LIMIT = 16
"""Most addresses one advert carries; a node with more lists the first ones."""


class RestartRecoveryAdvert(TaggedModel):
    """How fresh this node's restart recovery record is, and where to fetch it.

    Every node keeps a record of what the cluster was running. After a
    whole-cluster restart the master compares these adverts and restores from
    the record most recently confirmed current, fetching it from the node that
    holds it. Only the freshness rides telemetry; the record itself, which can
    be large, is fetched once over the node's API.
    """

    model_config = ConfigDict(frozen=True)

    written_at: datetime | None = Field(
        default=None,
        description=(
            "UTC time the record's content was last confirmed current, or None "
            "when the node has no record."
        ),
    )
    placements: int = Field(
        default=0, ge=0, description="Placements the record would bring back."
    )
    api_port: int | None = Field(
        default=None,
        ge=1,
        le=65535,
        description=(
            "Port of this node's API, which serves the record; None when the "
            "node runs without an API."
        ),
    )

    addresses: tuple[str, ...] = Field(
        default=(),
        max_length=ADVERT_ADDRESS_LIMIT,
        description=(
            "This node's own reachable IP addresses, so its record can be "
            "fetched even when it publishes no interface list (a node without "
            "a worker). Loopback and link-local IPv6 are left out."
        ),
    )

    @field_validator("addresses", mode="before")
    @classmethod
    def _coerce_addresses(cls, value: object) -> object:
        """Restore tuples from JSON arrays and require IP literals."""
        if not isinstance(value, (list, tuple)):
            return value
        items = tuple(cast("list[object] | tuple[object, ...]", value))
        for item in items:
            if not isinstance(item, str):
                raise ValueError("addresses must be strings")
            ip_address(item)
        return items

    @field_validator("written_at", mode="before")
    @classmethod
    def _coerce_datetime(cls, value: object) -> object:
        """Restore strict datetimes from JSON wire values, requiring UTC offsets.

        The master orders adverts against offset-aware record stamps, and a
        naive time cannot be compared with them; it is rejected here rather
        than failing later in the planning loop.
        """
        parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
        if isinstance(parsed, datetime) and (
            parsed.tzinfo is None or parsed.utcoffset() is None
        ):
            raise ValueError("written_at must carry a UTC offset")
        return parsed


class PlacementIntent(FrozenModel):
    """One ordinary placement as the operator asked for it, free of live IDs."""

    model_id: ModelId = Field(description="Model to place again.")
    sharding: Sharding = Field(description="Sharding strategy it was placed with.")
    instance_meta: InstanceMeta = Field(description="Serving topology it used.")
    min_nodes: int = Field(ge=1, description="Width: how many machines it spanned.")
    required_engine: RequiredEngine | None = Field(
        default=None,
        exclude_if=omit_unconstrained_engine,
        description="Only place on this engine or backend tag, including on repair.",
    )
    requested_context_tokens: int | None = Field(
        default=None, description="Context window the operator asked for, if any."
    )
    host_install_ids: tuple[UUID, ...] = Field(
        description="Stable install IDs of the machines it ran on, in rank order."
    )
    excluded_install_ids: tuple[UUID, ...] = Field(
        default=(), description="Machines the operator excluded, by install ID."
    )

    @field_validator("host_install_ids", "excluded_install_ids", mode="before")
    @classmethod
    def _coerce_uuids(cls, value: object) -> object:
        """Restore tuples of UUIDs from JSON arrays of strings."""
        if isinstance(value, list):
            items = cast("list[object]", value)
            return tuple(UUID(item) if isinstance(item, str) else item for item in items)
        return value


class DepartedPlacement(FrozenModel):
    """An ordinary placement torn down because a machine it ran on went away.

    The master keeps one of these in replicated ``State`` for each such
    placement, so that when the machine comes back (a restart gives it a new
    node ID) the model is placed on it again. Failover carries the list, so a
    master promoted while the machine is away still brings the model back.
    """

    instance_id: InstanceId = Field(
        description="The torn-down instance, which identifies this entry."
    )
    intent: PlacementIntent = Field(
        description="What was placed, and the machines it ran on by install ID."
    )
    engine_order: tuple[str, ...] = Field(
        default=(),
        description="The engines the launch named, kept for the new placement.",
    )
    departed_at: datetime = Field(
        description="UTC time the master tore the placement down."
    )
    other_copies: int = Field(
        ge=0,
        description=(
            "Ordinary instances of the same model and width that kept running "
            "when this one was torn down. More than this many running later "
            "means someone placed the model again, and this entry is dropped."
        ),
    )

    @field_validator("engine_order", mode="before")
    @classmethod
    def _coerce_engine_order(cls, value: object) -> object:
        """Restore the immutable engine order from a JSON array."""
        return tuple(cast("list[object]", value)) if isinstance(value, list) else value

    @field_validator("departed_at", mode="before")
    @classmethod
    def _coerce_departed_at(cls, value: object) -> object:
        """Restore a strict datetime from JSON, requiring a UTC offset."""
        parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
        if isinstance(parsed, datetime) and (
            parsed.tzinfo is None or parsed.utcoffset() is None
        ):
            raise ValueError("departed_at must carry a UTC offset")
        return parsed
