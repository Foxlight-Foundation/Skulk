"""Disk-backed, bounded-RAM mapping for signed and custom model cards.

Holding every catalog ``ModelCard`` as a live Pydantic object scales linearly
in memory (~65 KB/card including pymalloc/validator overhead -> ~650 MB at
10,000 cards). :class:`CompactModelCardMap` implements ``MutableMapping`` over
an OS-managed unnamed temporary SQLite database (``sqlite3.connect("")`` with a
1 MiB page cache) storing zlib-compressed JSON (~1.4 KB/card on disk) alongside
a bounded in-memory LRU of hydrated cards for hot lookups and secondary SQL
indexes for ``registry_card_id``, ``artifact_repository``, and ``is_custom``.

Bulk catalog refreshes build a new :class:`_Generation` and swap it atomically
so concurrent batched readers (``iter_batches`` / ``values_snapshot``) always
traverse a single coherent catalog generation without holding locks across
hydration or async awaits.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import weakref
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, MutableMapping
from typing import Final, Generic, Protocol, TypeVar, cast

from skulk.shared.types.common import ModelId

DEFAULT_MODEL_CARD_LRU_SIZE: Final[int] = 128
SKULK_MODEL_CARD_LRU_SIZE_ENV: Final[str] = "SKULK_MODEL_CARD_LRU_SIZE"
_ZLIB_LEVEL: Final[int] = 3


class _ModelCardLike(Protocol):
    """Minimal contract required by :class:`CompactModelCardMap`."""

    @property
    def model_id(self) -> ModelId: ...

    @property
    def registry_card_id(self) -> str | None: ...

    @property
    def is_custom(self) -> bool: ...

    @property
    def artifact_repository(self) -> ModelId: ...

    def model_dump_json(self) -> str: ...


TCard = TypeVar("TCard", bound=_ModelCardLike)


def _configured_lru_size() -> int:
    raw = os.environ.get(SKULK_MODEL_CARD_LRU_SIZE_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_MODEL_CARD_LRU_SIZE
    try:
        parsed = int(raw.strip())
    except ValueError:
        return DEFAULT_MODEL_CARD_LRU_SIZE
    return max(0, parsed)


def _close_connection(conn: sqlite3.Connection) -> None:
    with contextlib.suppress(sqlite3.Error):
        conn.close()


class _Generation:
    """One isolated unnamed temporary SQLite database generation.

    Unnamed temporary databases (``sqlite3.connect("")``) spill to OS temp
    storage with a bounded 1 MiB page cache and are automatically deleted by
    the OS when the connection closes or the process exits (including SIGKILL).
    Active batched readers retain a reference to the generation they started
    on, so atomic swaps never tear in-flight traversals and obsolete
    generations close automatically once their last reader finishes.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        conn = sqlite3.connect("", check_same_thread=False)
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA temp_store = FILE")
        conn.execute("PRAGMA cache_size = -1024")
        conn.executescript(
            """
            CREATE TABLE cards (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT UNIQUE NOT NULL,
                registry_card_id TEXT,
                is_custom INTEGER NOT NULL,
                artifact_repository TEXT NOT NULL,
                blob BLOB NOT NULL
            );
            CREATE INDEX idx_cards_registry_id
                ON cards(registry_card_id)
                WHERE registry_card_id IS NOT NULL;
            CREATE INDEX idx_cards_repo
                ON cards(artifact_repository);
            CREATE INDEX idx_cards_custom
                ON cards(is_custom);
            """
        )
        self.conn = conn
        self._finalizer = weakref.finalize(self, _close_connection, conn)

    def close(self) -> None:
        with self.lock:
            self._finalizer()


class CompactModelCardMap(MutableMapping[ModelId, TCard], Generic[TCard]):
    """MutableMapping storing compressed cards in temp SQLite + bounded LRU."""

    def __init__(
        self,
        hydrate: Callable[[bytes], TCard],
        *,
        lru_maxsize: int | None = None,
    ) -> None:
        self._hydrate = hydrate
        self._lru_maxsize = (
            _configured_lru_size() if lru_maxsize is None else max(0, lru_maxsize)
        )
        self._lock = threading.RLock()
        self._lru: OrderedDict[ModelId, TCard] = OrderedDict()
        self._gen = _Generation()

    @property
    def lru_size(self) -> int:
        """Number of currently hydrated cards retained in RAM."""
        with self._lock:
            return len(self._lru)

    def _encode(self, card: TCard) -> bytes:
        return zlib.compress(card.model_dump_json().encode("utf-8"), _ZLIB_LEVEL)

    def _decode(self, blob: bytes) -> TCard:
        return self._hydrate(zlib.decompress(blob))

    def _lru_put(self, key: ModelId, card: TCard) -> None:
        if self._lru_maxsize <= 0:
            return
        self._lru[key] = card
        self._lru.move_to_end(key)
        while len(self._lru) > self._lru_maxsize:
            _ = self._lru.popitem(last=False)

    def __getitem__(self, key: ModelId) -> TCard:
        with self._lock:
            cached = self._lru.get(key)
            if cached is not None:
                self._lru.move_to_end(key)
                return cached
            gen = self._gen
        with gen.lock:
            row = cast(
                tuple[bytes] | None,
                gen.conn.execute(
                    "SELECT blob FROM cards WHERE model_id = ?",
                    (str(key),),
                ).fetchone(),
            )
        if row is None:
            raise KeyError(key)
        card = self._decode(row[0])
        with self._lock:
            if self._gen is gen:
                self._lru_put(key, card)
        return card

    def __setitem__(self, key: ModelId, value: TCard) -> None:
        blob = self._encode(value)
        with self._lock:
            gen = self._gen
            with gen.lock:
                gen.conn.execute(
                    """
                    INSERT INTO cards
                        (model_id, registry_card_id, is_custom, artifact_repository, blob)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(model_id) DO UPDATE SET
                        registry_card_id = excluded.registry_card_id,
                        is_custom = excluded.is_custom,
                        artifact_repository = excluded.artifact_repository,
                        blob = excluded.blob
                    """,
                    (
                        str(key),
                        value.registry_card_id,
                        1 if value.is_custom else 0,
                        str(value.artifact_repository),
                        sqlite3.Binary(blob),
                    ),
                )
            self._lru_put(key, value)

    def __delitem__(self, key: ModelId) -> None:
        with self._lock:
            gen = self._gen
            with gen.lock:
                cur = gen.conn.execute(
                    "DELETE FROM cards WHERE model_id = ?",
                    (str(key),),
                )
            _ = self._lru.pop(key, None)
            if cur.rowcount == 0:
                raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        with self._lock:
            if ModelId(key) in self._lru:
                return True
            gen = self._gen
        with gen.lock:
            row = cast(
                tuple[int] | None,
                gen.conn.execute(
                    "SELECT 1 FROM cards WHERE model_id = ?",
                    (key,),
                ).fetchone(),
            )
            return row is not None

    def __len__(self) -> int:
        with self._lock:
            gen = self._gen
        with gen.lock:
            row = cast(
                tuple[int],
                gen.conn.execute("SELECT COUNT(*) FROM cards").fetchone(),
            )
            return row[0]

    def __iter__(self) -> Iterator[ModelId]:
        with self._lock:
            gen = self._gen
        with gen.lock:
            rows = cast(
                list[tuple[str]],
                gen.conn.execute("SELECT model_id FROM cards ORDER BY seq").fetchall(),
            )
        return (ModelId(row[0]) for row in rows)

    def clear(self) -> None:
        new_gen = _Generation()
        with self._lock:
            self._gen = new_gen
            self._lru.clear()

    def iter_batches(self, batch_size: int = 128) -> Iterator[list[TCard]]:
        """Yield hydrated cards in insertion-order batches from a pinned generation.

        Pins the active :class:`_Generation` for the entire traversal so
        overlapping catalog refreshes cannot omit, duplicate, or mix cards
        across generations while releasing all locks during hydration.
        """
        limit = max(1, batch_size)
        with self._lock:
            gen = self._gen
        last_seq = 0
        while True:
            with gen.lock:
                rows = cast(
                    list[tuple[int, str, bytes]],
                    gen.conn.execute(
                        "SELECT seq, model_id, blob FROM cards WHERE seq > ? ORDER BY seq LIMIT ?",
                        (last_seq, limit),
                    ).fetchall(),
                )
            if not rows:
                return
            last_seq = rows[-1][0]
            cached_by_id: dict[str, TCard] = {}
            with self._lock:
                if self._gen is gen:
                    for _, model_id_str, _ in rows:
                        cached = self._lru.get(ModelId(model_id_str))
                        if cached is not None:
                            cached_by_id[model_id_str] = cached
            batch: list[TCard] = []
            for _, model_id_str, blob in rows:
                cached = cached_by_id.get(model_id_str)
                batch.append(cached if cached is not None else self._decode(blob))
            yield batch

    def values_snapshot(self) -> list[TCard]:
        """Hydrate all stored cards from a pinned generation without polluting the LRU."""
        result: list[TCard] = []
        for batch in self.iter_batches(batch_size=256):
            result.extend(batch)
        return result

    def delete_non_custom(self, *, registry_only: bool = False) -> None:
        """Delete non-custom rows via SQL index without hydrating cards."""
        with self._lock:
            gen = self._gen
            with gen.lock:
                if registry_only:
                    gen.conn.execute(
                        "DELETE FROM cards WHERE is_custom = 0 AND registry_card_id IS NOT NULL"
                    )
                else:
                    gen.conn.execute("DELETE FROM cards WHERE is_custom = 0")
            for mid in tuple(self._lru):
                card = self._lru[mid]
                if not card.is_custom and (
                    not registry_only or card.registry_card_id is not None
                ):
                    del self._lru[mid]

    def bulk_put_cold(
        self,
        cards: Iterable[TCard],
        *,
        preserve_custom: bool = False,
        clear_first: bool = False,
    ) -> int:
        """Stream cards into SQLite in one transaction without filling the LRU."""
        count = 0
        if clear_first:
            new_gen = _Generation()
            with new_gen.lock, new_gen.conn:
                for card in cards:
                    blob = self._encode(card)
                    new_gen.conn.execute(
                        """
                        INSERT INTO cards
                            (model_id, registry_card_id, is_custom, artifact_repository, blob)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(model_id) DO UPDATE SET
                            registry_card_id = excluded.registry_card_id,
                            is_custom = excluded.is_custom,
                            artifact_repository = excluded.artifact_repository,
                            blob = excluded.blob
                        """,
                        (
                            str(card.model_id),
                            card.registry_card_id,
                            1 if card.is_custom else 0,
                            str(card.artifact_repository),
                            sqlite3.Binary(blob),
                        ),
                    )
                    count += 1
            with self._lock:
                self._gen = new_gen
                self._lru.clear()
            return count

        with self._lock:
            gen = self._gen
            with gen.lock:
                existing_custom: set[str] = set()
                if preserve_custom:
                    rows = cast(
                        list[tuple[str]],
                        gen.conn.execute(
                            "SELECT model_id FROM cards WHERE is_custom = 1"
                        ).fetchall(),
                    )
                    existing_custom = {r[0] for r in rows}
                with gen.conn:
                    for card in cards:
                        mid_str = str(card.model_id)
                        if preserve_custom and mid_str in existing_custom:
                            continue
                        blob = self._encode(card)
                        gen.conn.execute(
                            """
                            INSERT INTO cards
                                (model_id, registry_card_id, is_custom, artifact_repository, blob)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(model_id) DO UPDATE SET
                                registry_card_id = excluded.registry_card_id,
                                is_custom = excluded.is_custom,
                                artifact_repository = excluded.artifact_repository,
                                blob = excluded.blob
                            """,
                            (
                                mid_str,
                                card.registry_card_id,
                                1 if card.is_custom else 0,
                                str(card.artifact_repository),
                                sqlite3.Binary(blob),
                            ),
                        )
                        if card.model_id in self._lru:
                            self._lru[card.model_id] = card
                        count += 1
        return count

    def copy_blobs_from(
        self,
        source: "CompactModelCardMap[TCard]",
        *,
        preserve_custom: bool = False,
        clear_first: bool = False,
        replace_non_custom: bool = False,
        batch_size: int = 256,
    ) -> int:
        """Copy already-compressed rows in bounded batches into a fresh generation.

        When ``clear_first`` or ``replace_non_custom`` is set, builds a fresh
        :class:`_Generation` off the live generation and swaps it atomically so
        in-flight readers never observe partial or mixed catalog generations.
        """
        limit = max(1, batch_size)
        with source._lock:
            src_gen = source._gen

        if clear_first or replace_non_custom:
            new_gen = _Generation()
            preserved_ids: set[str] = set()
            if replace_non_custom and preserve_custom and not clear_first:
                with self._lock:
                    cur_gen = self._gen
                with cur_gen.lock:
                    custom_rows = cast(
                        list[tuple[str, str | None, int, str, bytes]],
                        cur_gen.conn.execute(
                            """
                            SELECT model_id, registry_card_id, is_custom, artifact_repository, blob
                            FROM cards
                            WHERE is_custom = 1
                            ORDER BY seq
                            """
                        ).fetchall(),
                    )
                with new_gen.lock, new_gen.conn:
                    for mid_str, reg_id, is_custom, repo, blob in custom_rows:
                        preserved_ids.add(mid_str)
                        new_gen.conn.execute(
                            """
                            INSERT INTO cards
                                (model_id, registry_card_id, is_custom, artifact_repository, blob)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (mid_str, reg_id, is_custom, repo, sqlite3.Binary(blob)),
                        )
            count = 0
            last_seq = 0
            with new_gen.lock, new_gen.conn:
                while True:
                    with src_gen.lock:
                        rows = cast(
                            list[tuple[int, str, str | None, int, str, bytes]],
                            src_gen.conn.execute(
                                """
                                SELECT seq, model_id, registry_card_id, is_custom, artifact_repository, blob
                                FROM cards
                                WHERE seq > ?
                                ORDER BY seq
                                LIMIT ?
                                """,
                                (last_seq, limit),
                            ).fetchall(),
                        )
                    if not rows:
                        break
                    last_seq = rows[-1][0]
                    for _, mid_str, reg_id, is_custom, repo, blob in rows:
                        if mid_str in preserved_ids:
                            continue
                        new_gen.conn.execute(
                            """
                            INSERT INTO cards
                                (model_id, registry_card_id, is_custom, artifact_repository, blob)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(model_id) DO UPDATE SET
                                registry_card_id = excluded.registry_card_id,
                                is_custom = excluded.is_custom,
                                artifact_repository = excluded.artifact_repository,
                                blob = excluded.blob
                            """,
                            (mid_str, reg_id, is_custom, repo, sqlite3.Binary(blob)),
                        )
                        count += 1
            with self._lock:
                self._gen = new_gen
                self._lru.clear()
            return count

        count = 0
        with self._lock:
            gen = self._gen
            with gen.lock:
                existing_custom: set[str] = set()
                if preserve_custom:
                    custom_id_rows = cast(
                        list[tuple[str]],
                        gen.conn.execute(
                            "SELECT model_id FROM cards WHERE is_custom = 1"
                        ).fetchall(),
                    )
                    existing_custom = {r[0] for r in custom_id_rows}
                last_seq = 0
                with gen.conn:
                    while True:
                        with src_gen.lock:
                            rows = cast(
                                list[tuple[int, str, str | None, int, str, bytes]],
                                src_gen.conn.execute(
                                    """
                                    SELECT seq, model_id, registry_card_id, is_custom, artifact_repository, blob
                                    FROM cards
                                    WHERE seq > ?
                                    ORDER BY seq
                                    LIMIT ?
                                    """,
                                    (last_seq, limit),
                                ).fetchall(),
                            )
                        if not rows:
                            break
                        last_seq = rows[-1][0]
                        for _, mid_str, reg_id, is_custom, repo, blob in rows:
                            if preserve_custom and mid_str in existing_custom:
                                continue
                            gen.conn.execute(
                                """
                                INSERT INTO cards
                                    (model_id, registry_card_id, is_custom, artifact_repository, blob)
                                VALUES (?, ?, ?, ?, ?)
                                ON CONFLICT(model_id) DO UPDATE SET
                                    registry_card_id = excluded.registry_card_id,
                                    is_custom = excluded.is_custom,
                                    artifact_repository = excluded.artifact_repository,
                                    blob = excluded.blob
                                """,
                                (
                                    mid_str,
                                    reg_id,
                                    is_custom,
                                    repo,
                                    sqlite3.Binary(blob),
                                ),
                            )
                            _ = self._lru.pop(ModelId(mid_str), None)
                            count += 1
        return count

    def get_by_registry_card_id(self, card_id: str) -> TCard | None:
        """O(1) indexed lookup by immutable ``registry_card_id``."""
        with self._lock:
            gen = self._gen
        with gen.lock:
            row = cast(
                tuple[str, bytes] | None,
                gen.conn.execute(
                    "SELECT model_id, blob FROM cards WHERE registry_card_id = ? LIMIT 1",
                    (card_id,),
                ).fetchone(),
            )
        if row is None:
            return None
        mid = ModelId(row[0])
        with self._lock:
            if self._gen is gen:
                cached = self._lru.get(mid)
                if cached is not None:
                    self._lru.move_to_end(mid)
                    return cached
        card = self._decode(row[1])
        with self._lock:
            if self._gen is gen:
                self._lru_put(mid, card)
        return card

    def find_by_artifact_repository(self, repository: ModelId) -> list[TCard]:
        """O(1) indexed lookup for all cards referencing ``repository``."""
        with self._lock:
            gen = self._gen
        with gen.lock:
            rows = cast(
                list[tuple[str, bytes]],
                gen.conn.execute(
                    "SELECT model_id, blob FROM cards WHERE artifact_repository = ? ORDER BY seq",
                    (str(repository),),
                ).fetchall(),
            )
        result: list[TCard] = []
        for model_id_str, blob in rows:
            mid = ModelId(model_id_str)
            cached: TCard | None = None
            with self._lock:
                if self._gen is gen:
                    cached = self._lru.get(mid)
            if cached is not None:
                result.append(cached)
            else:
                card = self._decode(blob)
                with self._lock:
                    if self._gen is gen:
                        self._lru_put(mid, card)
                result.append(card)
        return result

    def close(self) -> None:
        """Explicitly close the current temporary SQLite generation."""
        with self._lock:
            self._lru.clear()
            gen = self._gen
        gen.close()
