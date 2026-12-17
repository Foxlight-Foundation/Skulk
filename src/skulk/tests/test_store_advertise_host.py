"""Tests for the model-store advertise-host selection (routable IP, not hostname).

The store host broadcasts ``store_http_host`` for workers to build the download
URL. A bare hostname can mDNS-resolve to a Thunderbolt link-local address that
peers without a direct TB link cannot route to, so we advertise a routable IP.
"""

import socket
from typing import NamedTuple

import pytest

import skulk.main as main
from skulk.shared.types.common import NodeId
from skulk.store.config import ModelStoreConfig, SkulkConfig


class _FakeAddr(NamedTuple):
    """Mirror the snicaddr fields the code reads (family, address, netmask)."""

    family: int
    address: str
    netmask: str | None = None


@pytest.fixture(autouse=True)
def _no_default_route(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """Keep ranking independent of the machine running the tests."""
    monkeypatch.setattr(main, "_default_route_ipv4", lambda: None)


def _ifaddrs(*addresses: str) -> dict[str, list[_FakeAddr]]:
    """Build a fake ``psutil.net_if_addrs()`` return for the given IPv4 addrs."""
    return {
        f"if{i}": [_FakeAddr(family=socket.AF_INET, address=addr)]
        for i, addr in enumerate(addresses)
    }


def test_explicit_routable_ip_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main.psutil, "net_if_addrs", lambda: _ifaddrs("192.168.0.122"))
    # An operator-supplied routable IP literal is used verbatim.
    assert main._routable_store_advertise_host("10.0.0.5", "kite3") == "10.0.0.5"  # pyright: ignore[reportPrivateUsage]


def test_hostname_is_replaced_with_routable_lan_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The deployed bug: store_http_host=kite3.local resolves to a TB link-local.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs("127.0.0.1", "169.254.201.94", "192.168.0.122"),
    )
    assert (
        main._routable_store_advertise_host("kite3.local", "kite3")  # pyright: ignore[reportPrivateUsage]
        == "192.168.0.122"
    )


def test_link_local_literal_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main.psutil, "net_if_addrs", lambda: _ifaddrs("192.168.0.122"))
    assert (
        main._routable_store_advertise_host("169.254.1.1", "kite3")  # pyright: ignore[reportPrivateUsage]
        == "192.168.0.122"
    )


def test_lan_preferred_over_tailscale(monkeypatch: pytest.MonkeyPatch) -> None:
    # CGNAT (100.64/10, Tailscale) is also "private"; LAN must still win.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs("100.88.129.94", "192.168.0.122"),
    )
    assert (
        main._routable_store_advertise_host(None, "kite3") == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    )


def test_tailscale_used_when_no_lan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs("169.254.201.94", "100.88.129.94"),
    )
    assert (
        main._routable_store_advertise_host(None, "kite3") == "100.88.129.94"  # pyright: ignore[reportPrivateUsage]
    )


def test_falls_back_to_hostname_when_no_routable_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only loopback + link-local present: nothing routable, keep the hostname.
    monkeypatch.setattr(
        main.psutil, "net_if_addrs", lambda: _ifaddrs("127.0.0.1", "169.254.201.94")
    )
    assert main._routable_store_advertise_host(None, "kite3") == "kite3"  # pyright: ignore[reportPrivateUsage]


def _ifaddrs_named(pairs: list[tuple[str, str]]) -> dict[str, list[_FakeAddr]]:
    """Fake ``net_if_addrs()`` with explicit interface names (for iface filtering)."""
    out: dict[str, list[_FakeAddr]] = {}
    for name, addr in pairs:
        out.setdefault(name, []).append(
            _FakeAddr(family=socket.AF_INET, address=addr)
        )
    return out


def test_ipv6_literal_is_not_honored_and_recomputes_ipv4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The store URL is http://{host}:{port} with no IPv6 brackets, so an IPv6
    # literal must be treated like a hostname and replaced with a routable IPv4.
    monkeypatch.setattr(main.psutil, "net_if_addrs", lambda: _ifaddrs("192.168.0.122"))
    assert (
        main._routable_store_advertise_host("2001:db8::1", "kite3")  # pyright: ignore[reportPrivateUsage]
        == "192.168.0.122"
    )


def test_docker_bridge_interface_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    # docker0 carries an RFC1918 IP (172.17.x) peers can't route to; the real LAN
    # address must win even though both rank as private.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_named(
            [("docker0", "172.17.0.1"), ("eno1", "192.168.0.122")]
        ),
    )
    assert (
        main._routable_store_advertise_host(None, "kite4") == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    )


def test_state_sync_advertises_routable_address_for_local_store_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main.socket, "gethostname", lambda: "fresh-node.local")
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs("127.0.0.1", "192.168.0.122"),
    )
    config = SkulkConfig(
        model_store=ModelStoreConfig(
            store_host="fresh-node",
            store_http_host="127.0.0.1",
            store_path="/models",
        )
    )

    assert (
        main._state_sync_store_http_host(NodeId("node-id"), config)  # pyright: ignore[reportPrivateUsage]
        == "192.168.0.122"
    )


def test_state_sync_does_not_override_another_node_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main.socket, "gethostname", lambda: "worker.local")
    config = SkulkConfig(
        model_store=ModelStoreConfig(
            store_host="dedicated-store",
            store_http_host="10.0.0.8",
            store_path="/models",
        )
    )

    assert (
        main._state_sync_store_http_host(NodeId("worker-id"), config) is None  # pyright: ignore[reportPrivateUsage]
    )


def _ifaddrs_full(
    entries: list[tuple[str, str, str | None]],
) -> dict[str, list[_FakeAddr]]:
    """Fake ``net_if_addrs()`` from (interface, address, netmask) triples."""
    out: dict[str, list[_FakeAddr]] = {}
    for name, addr, netmask in entries:
        out.setdefault(name, []).append(
            _FakeAddr(family=socket.AF_INET, address=addr, netmask=netmask)
        )
    return out


_LAN_MASK = "255.255.255.0"
_P2P_MASK = "255.255.255.252"


@pytest.mark.parametrize(
    ("limited_iface", "limited_addr", "limited_mask"),
    [
        # Linux Thunderbolt network with the guide's static /30.
        ("thunderbolt0", "10.99.0.1", _P2P_MASK),
        # A point-to-point /30 on an ordinary-looking interface name.
        ("enp5s0", "10.99.0.1", _P2P_MASK),
        # Windows vEthernet adapters (WSL, Default Switch) are excluded
        # before ranking, so they never compete.
        ("vEthernet (WSL)", "10.20.144.1", "255.255.240.0"),
        # A corporate VPN tunnel with an RFC1918 address.
        ("utun4", "10.8.0.2", _LAN_MASK),
        ("wg0", "10.13.13.2", _LAN_MASK),
    ],
)
def test_lan_beats_peer_limited_private_address(
    monkeypatch: pytest.MonkeyPatch,
    limited_iface: str,
    limited_addr: str,
    limited_mask: str,
) -> None:
    # 2.5.0 picked the address that sorted first among private ones, so a
    # 10.x Thunderbolt or VPN address beat a 192.168.x LAN (2026-12-13).
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                (limited_iface, limited_addr, limited_mask),
                ("en0", "192.168.0.122", _LAN_MASK),
            ]
        ),
    )
    assert main._routable_local_ipv4() == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    assert (
        main._routable_store_advertise_host(None, "kite4") == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    )


def test_tailscale_on_utun_beats_thunderbolt(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tailscale runs on utun on macOS; its CGNAT address stays a cluster path
    # and reaches more peers than a single Thunderbolt link.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                ("thunderbolt0", "10.99.0.1", _P2P_MASK),
                ("utun3", "100.88.129.94", "255.255.255.255"),
            ]
        ),
    )
    assert main._routable_local_ipv4() == "100.88.129.94"  # pyright: ignore[reportPrivateUsage]


def test_peer_limited_address_is_used_when_nothing_else_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full([("thunderbolt0", "10.99.0.1", _P2P_MASK)]),
    )
    assert main._routable_local_ipv4() == "10.99.0.1"  # pyright: ignore[reportPrivateUsage]


def test_default_route_breaks_ties_between_ordinary_lans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                ("eth1", "10.0.0.5", _LAN_MASK),
                ("eth0", "192.168.1.20", _LAN_MASK),
            ]
        ),
    )
    assert main._routable_local_ipv4() == "10.0.0.5"  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(main, "_default_route_ipv4", lambda: "192.168.1.20")
    assert main._routable_local_ipv4() == "192.168.1.20"  # pyright: ignore[reportPrivateUsage]


def test_default_route_on_a_tunnel_does_not_beat_the_lan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A full-tunnel VPN owns the default route, but LAN peers cannot reach it.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                ("utun4", "10.8.0.2", _LAN_MASK),
                ("en0", "192.168.0.122", _LAN_MASK),
            ]
        ),
    )
    monkeypatch.setattr(main, "_default_route_ipv4", lambda: "10.8.0.2")
    assert main._routable_local_ipv4() == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]


def _thunderbolt_and_lan() -> dict[str, list[_FakeAddr]]:
    return _ifaddrs_full(
        [
            ("thunderbolt0", "10.99.0.1", _P2P_MASK),
            ("eno1", "192.168.0.122", _LAN_MASK),
        ]
    )


def test_persisted_thunderbolt_literal_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2.5.0 broadcast its own pick and every node saved it, so the bad address
    # returns as a configured literal after the upgrade.
    monkeypatch.setattr(main.psutil, "net_if_addrs", _thunderbolt_and_lan)
    assert (
        main._routable_store_advertise_host("10.99.0.1", "kite4") == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    )


def test_configured_lan_literal_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main.psutil, "net_if_addrs", _thunderbolt_and_lan)
    assert (
        main._routable_store_advertise_host("192.168.0.122", "kite4")  # pyright: ignore[reportPrivateUsage]
        == "192.168.0.122"
    )


def test_configured_foreign_literal_is_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Not one of this host's addresses (a forwarded or NAT address): the
    # operator knows something the interface list cannot show.
    monkeypatch.setattr(main.psutil, "net_if_addrs", _thunderbolt_and_lan)
    assert main._routable_store_advertise_host("10.0.0.5", "kite4") == "10.0.0.5"  # pyright: ignore[reportPrivateUsage]


def test_configured_peer_limited_literal_kept_without_alternative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full([("thunderbolt0", "10.99.0.1", _P2P_MASK)]),
    )
    assert (
        main._routable_store_advertise_host("10.99.0.1", "kite4") == "10.99.0.1"  # pyright: ignore[reportPrivateUsage]
    )


def test_default_route_lookup_failure_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()

    class _Unroutable:
        def __init__(self, *_args: object) -> None:
            pass

        def __enter__(self) -> "_Unroutable":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def connect(self, _address: tuple[str, int]) -> None:
            raise OSError("Network is unreachable")

    monkeypatch.setattr(main.socket, "socket", _Unroutable)
    assert main._default_route_ipv4() is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("private_iface", "private_addr", "private_mask"),
    [
        ("wg0", "10.13.13.2", _LAN_MASK),
        ("thunderbolt0", "10.99.0.1", _P2P_MASK),
    ],
)
def test_limited_private_address_beats_public_for_store_and_zenoh(
    monkeypatch: pytest.MonkeyPatch,
    private_iface: str,
    private_addr: str,
    private_mask: str,
) -> None:
    # A cloud host with public Ethernet reaches the cluster over WireGuard or
    # a direct link. The zero-config Zenoh listener refuses public addresses,
    # so ranking the public one first would leave it bound to loopback.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                ("eth0", "203.0.113.8", _LAN_MASK),
                (private_iface, private_addr, private_mask),
            ]
        ),
    )
    monkeypatch.setattr(main, "_default_route_ipv4", lambda: "203.0.113.8")
    assert main._routable_local_ipv4() == private_addr  # pyright: ignore[reportPrivateUsage]
    assert main._routable_store_advertise_host(None, "cloud") == private_addr  # pyright: ignore[reportPrivateUsage]
    endpoints, _ = main._resolve_zenoh_listen("")  # pyright: ignore[reportPrivateUsage]
    assert endpoints == [f"tls/{private_addr}:7447"]


def test_macos_thunderbolt_bridge_loses_to_lan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main.sys, "platform", "darwin")
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [("bridge0", "10.99.0.1", _LAN_MASK), ("en0", "192.168.0.122", _LAN_MASK)]
        ),
    )
    assert main._routable_local_ipv4() == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    assert (
        main._routable_store_advertise_host("10.99.0.1", "kite7") == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    )


def test_linux_lan_bridge_beats_tailscale(monkeypatch: pytest.MonkeyPatch) -> None:
    # On Linux, bridge0 can carry the real LAN and the default route.
    monkeypatch.setattr(main.sys, "platform", "linux")
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                ("bridge0", "192.168.0.122", _LAN_MASK),
                ("tailscale0", "100.88.129.94", "255.255.255.255"),
            ]
        ),
    )
    monkeypatch.setattr(main, "_default_route_ipv4", lambda: "192.168.0.122")
    assert main._routable_local_ipv4() == "192.168.0.122"  # pyright: ignore[reportPrivateUsage]
    assert (
        main._routable_store_advertise_host("192.168.0.122", "kite4")  # pyright: ignore[reportPrivateUsage]
        == "192.168.0.122"
    )


def test_default_routed_point_to_point_is_not_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A host whose main network uses a narrow mask still owns its default
    # route; it must not lose to Tailscale.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                ("eth0", "10.0.5.2", _P2P_MASK),
                ("tailscale0", "100.88.129.94", "255.255.255.255"),
            ]
        ),
    )
    monkeypatch.setattr(main, "_default_route_ipv4", lambda: "10.0.5.2")
    assert main._routable_local_ipv4() == "10.0.5.2"  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("vpn_mask", [_LAN_MASK, _P2P_MASK, "255.255.255.255"])
def test_configured_vpn_literal_is_honored(
    monkeypatch: pytest.MonkeyPatch, vpn_mask: str
) -> None:
    # A cross-site cluster may reach the store over WireGuard on purpose; only
    # single-peer links are repaired, never a VPN address, whatever its mask.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [("wg0", "10.13.13.2", vpn_mask), ("eno1", "192.168.0.122", _LAN_MASK)]
        ),
    )
    assert (
        main._routable_store_advertise_host("10.13.13.2", "kite4") == "10.13.13.2"  # pyright: ignore[reportPrivateUsage]
    )


def test_configured_slash_32_literal_on_unrecognized_vpn_name_is_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A /32 has no peer subnet, so it is never read as a direct link, whatever
    # the interface is called.
    monkeypatch.setattr(
        main.psutil,
        "net_if_addrs",
        lambda: _ifaddrs_full(
            [
                ("corpnet0", "10.13.13.2", "255.255.255.255"),
                ("eno1", "192.168.0.122", _LAN_MASK),
            ]
        ),
    )
    assert (
        main._routable_store_advertise_host("10.13.13.2", "kite4") == "10.13.13.2"  # pyright: ignore[reportPrivateUsage]
    )
