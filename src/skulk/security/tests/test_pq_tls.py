"""Hybrid key exchange preference for Skulk's Python TLS listeners."""

import ssl

import pytest

from skulk.security import pq_tls
from skulk.security.pq_tls import (
    PREFERRED_GROUPS,
    offers_hybrid_by_default,
    prefer_hybrid_key_exchange,
)


class _GroupsContext(ssl.SSLContext):
    """A context with the group-selection API later Pythons add."""

    chosen: list[str]
    refuse: bool = False

    def set_groups(self, groups: str) -> None:
        if self.refuse:
            raise ssl.SSLError("groups refused")
        self.chosen.append(groups)


def _groups_context(*, refuse: bool = False) -> _GroupsContext:
    context = _GroupsContext(ssl.PROTOCOL_TLS_SERVER)
    context.chosen = []
    context.refuse = refuse
    return context


@pytest.mark.parametrize(
    ("library", "version", "expected"),
    [
        ("OpenSSL 3.5.4 30 Sep 2025", (3, 5, 4), True),
        ("OpenSSL 3.6.0 1 Oct 2025", (3, 6, 0), True),
        ("OpenSSL 3.0.13 30 Jan 2024", (3, 0, 13), False),
        ("LibreSSL 3.3.6", (3, 3, 6), False),
    ],
)
def test_only_openssl_35_and_later_prefers_hybrid_by_default(
    library: str, version: tuple[int, ...], expected: bool
) -> None:
    assert offers_hybrid_by_default(library, version) is expected


def test_the_preferred_list_puts_hybrid_first_and_keeps_classical() -> None:
    groups = PREFERRED_GROUPS.split(":")
    assert groups[0] == "?X25519MLKEM768"
    assert "X25519" in groups and "secp256r1" in groups


def test_an_interpreter_with_set_groups_gets_the_explicit_list() -> None:
    context = _groups_context()
    assert prefer_hybrid_key_exchange(context) == "explicit"
    assert context.chosen == [PREFERRED_GROUPS]


def test_a_refused_list_keeps_the_library_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pq_tls, "offers_hybrid_by_default", lambda: True)
    assert prefer_hybrid_key_exchange(_groups_context(refuse=True)) == (
        "library_default"
    )


def test_a_classical_library_is_reported_and_left_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pq_tls, "offers_hybrid_by_default", lambda: False)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    if hasattr(context, "set_groups"):
        pytest.skip("this interpreter sets groups explicitly")
    assert prefer_hybrid_key_exchange(context) == "classical_only"
