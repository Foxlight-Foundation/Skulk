"""A node on the store host's machine that cannot use the store folder.

Two Skulk installs under different accounts on one machine share its hostname,
so both match ``store_host``. Before 2.5.1 the second install opened a store
folder it could not read and crash-looped at startup; it now runs as a store
client of the install that owns the store.
"""

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import skulk.main as main
from skulk.shared.types.common import NodeId
from skulk.store.config import ModelStoreConfig, SkulkConfig

_NODE = NodeId("second-install")

# POSIX permission bits only: root bypasses them, and on Windows chmod sets
# just the read-only attribute, which does not lock a folder.
skip_as_root = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permission bits enforced for this account",
)


@pytest.fixture
def locked_folder(tmp_path: Path) -> Iterator[Path]:
    """A store folder this account cannot read, write or enter."""
    folder = tmp_path / "other-account-store"
    folder.mkdir()
    folder.chmod(0)
    yield folder
    folder.chmod(0o700)


@pytest.fixture(autouse=True)
def _no_recorded_refusals() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    main._STORE_OPEN_REFUSED.clear()  # pyright: ignore[reportPrivateUsage]
    yield
    main._STORE_OPEN_REFUSED.clear()  # pyright: ignore[reportPrivateUsage]


@pytest.fixture(autouse=True)
def _this_machine_is_the_store_host(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    monkeypatch.setattr(main.socket, "gethostname", lambda: "kite6.local")

    def _ignore_search_path(_path: Path) -> None:
        return None

    monkeypatch.setattr(main, "_add_model_search_path", _ignore_search_path)


def _config(store_path: Path) -> SkulkConfig:
    return SkulkConfig(
        model_store=ModelStoreConfig(
            store_host="kite6",
            store_http_host="192.168.0.126",
            store_path=str(store_path),
        )
    )


class _FakeStore:
    def __init__(self, path: Path) -> None:
        self.path = path


class _FakeServer:
    def __init__(self, store: _FakeStore, port: int) -> None:
        self.store = store
        self.port = port


def test_missing_folder_is_not_a_problem(tmp_path: Path) -> None:
    assert main._store_path_access_problem(tmp_path / "new-store") is None  # pyright: ignore[reportPrivateUsage]


def test_usable_folder_is_not_a_problem(tmp_path: Path) -> None:
    assert main._store_path_access_problem(tmp_path) is None  # pyright: ignore[reportPrivateUsage]


def test_file_in_place_of_folder_is_a_problem(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.write_text("")
    assert main._store_path_access_problem(store) is not None  # pyright: ignore[reportPrivateUsage]


@skip_as_root
def test_locked_folder_is_a_problem(locked_folder: Path) -> None:
    problem = main._store_path_access_problem(locked_folder)  # pyright: ignore[reportPrivateUsage]
    assert problem is not None
    assert str(locked_folder) in problem


@skip_as_root
def test_second_install_runs_as_store_client(
    monkeypatch: pytest.MonkeyPatch, locked_folder: Path
) -> None:
    def _must_not_open(_path: Path) -> _FakeStore:
        raise AssertionError("the store must not be opened by this install")

    monkeypatch.setattr(main, "ModelStore", _must_not_open)
    config = _config(locked_folder)

    client, server = main._configure_model_store_runtime(_NODE, config)  # pyright: ignore[reportPrivateUsage]

    assert server is None
    assert client is not None
    assert client._local_store_path is None  # pyright: ignore[reportPrivateUsage]
    assert main._hosts_model_store(config, _NODE) is False  # pyright: ignore[reportPrivateUsage]
    # Only the install that owns the store advertises it.
    assert main._state_sync_store_http_host(_NODE, config) is None  # pyright: ignore[reportPrivateUsage]


def test_owner_still_hosts_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(main, "ModelStore", _FakeStore)
    monkeypatch.setattr(main, "ModelStoreServer", _FakeServer)
    config = _config(tmp_path)

    client, server = main._configure_model_store_runtime(_NODE, config)  # pyright: ignore[reportPrivateUsage]

    assert isinstance(server, _FakeServer)
    assert client is not None
    assert client._local_store_path == tmp_path  # pyright: ignore[reportPrivateUsage]
    assert main._hosts_model_store(config, _NODE) is True  # pyright: ignore[reportPrivateUsage]


def test_unreadable_file_inside_the_store_falls_back_to_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _denied(_path: Path) -> _FakeStore:
        raise PermissionError(13, "Permission denied", str(tmp_path / "registry.json"))

    monkeypatch.setattr(main, "ModelStore", _denied)

    client, server = main._configure_model_store_runtime(_NODE, _config(tmp_path))  # pyright: ignore[reportPrivateUsage]

    assert server is None
    assert client is not None
    assert client._local_store_path is None  # pyright: ignore[reportPrivateUsage]


@skip_as_root
def test_unreadable_registry_is_a_problem(tmp_path: Path) -> None:
    # ModelStore reads an unreadable registry as an empty one instead of
    # failing, so the check must look at it before hosting.
    registry = tmp_path / "registry.json"
    registry.write_text("{}")
    registry.chmod(0)
    try:
        config = _config(tmp_path)
        problem = main._store_path_access_problem(tmp_path)  # pyright: ignore[reportPrivateUsage]
        assert problem is not None
        assert "registry.json" in problem
        assert main._hosts_model_store(config, _NODE) is False  # pyright: ignore[reportPrivateUsage]
        assert main._state_sync_store_http_host(_NODE, config) is None  # pyright: ignore[reportPrivateUsage]
    finally:
        registry.chmod(0o600)


def test_open_failure_stops_every_store_host_decision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _denied(_path: Path) -> _FakeStore:
        raise PermissionError(13, "Permission denied", str(tmp_path / "blobs"))

    monkeypatch.setattr(main, "ModelStore", _denied)
    config = _config(tmp_path)
    assert main._hosts_model_store(config, _NODE) is True  # pyright: ignore[reportPrivateUsage]

    main._configure_model_store_runtime(_NODE, config)  # pyright: ignore[reportPrivateUsage]

    assert main._hosts_model_store(config, _NODE) is False  # pyright: ignore[reportPrivateUsage]
    assert main._state_sync_store_http_host(_NODE, config) is None  # pyright: ignore[reportPrivateUsage]


@skip_as_root
def test_read_only_registry_in_a_writable_store_is_usable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The store replaces registry.json through a sibling in its folder, so on
    # macOS and Linux a read-only file in a writable folder still works.
    monkeypatch.setattr(main.sys, "platform", "linux")
    registry = tmp_path / "registry.json"
    registry.write_text("{}")
    registry.chmod(0o444)
    try:
        assert main._store_path_access_problem(tmp_path) is None  # pyright: ignore[reportPrivateUsage]
        assert main._hosts_model_store(_config(tmp_path), _NODE) is True  # pyright: ignore[reportPrivateUsage]
    finally:
        registry.chmod(0o600)
