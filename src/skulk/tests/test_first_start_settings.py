# pyright: reportPrivateUsage=false
"""Settings nobody configured never overwrite settings somebody did.

A node on its first-start ``skulk.yaml`` that became master used to replace
every joining node's settings with its near-empty file (dev1, 2026-12-14: the
Steward switched off and every node pointed at the fresh node's empty store).
First-start settings now travel marked by the first-start header, a YAML
comment older builds ignore. A configured node refuses them; two first-start
nodes still converge, so a brand-new fleet keeps one store.
"""

from pathlib import Path

import pytest
import yaml

from skulk.download import coordinator as coordinator_mod
from skulk.download.tests.test_progress_throttle import _make_coordinator
from skulk.main import merge_cluster_config_bootstrap
from skulk.store import config as config_mod
from skulk.store.config import (
    _BOOTSTRAP_CONFIG_HEADER,
    FIRST_START_CONFIG_MARKER,
    config_text_is_first_start,
    local_config_is_first_start,
    mark_first_start_config,
    persist_model_trust_config,
    refuses_first_start_config,
    update_skulk_config_atomic,
    write_bootstrap_config_if_absent,
)

CONFIGURED = (
    "intelligent_fabric:\n  enabled: true\n"
    "model_store:\n  store_host: kite4\n  store_path: /data/store\n"
)
FIRST_START_PAYLOAD = mark_first_start_config(
    "model_store:\n  store_host: fresh-app\n  store_path: /fresh/store\n"
)


@pytest.fixture
def first_start_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real first-start file, as Skulk writes it at first start."""
    monkeypatch.setattr(config_mod, "SKULK_DATA_HOME", tmp_path / "data")
    path = tmp_path / "skulk.yaml"
    assert write_bootstrap_config_if_absent(path) is not None
    return path


def test_first_start_file_is_recognized(first_start_file: Path) -> None:
    text = first_start_file.read_text()
    assert text.startswith(FIRST_START_CONFIG_MARKER)
    assert config_text_is_first_start(text)
    assert local_config_is_first_start(first_start_file)


def test_missing_file_counts_as_first_start(tmp_path: Path) -> None:
    assert local_config_is_first_start(tmp_path / "skulk.yaml")


def test_configured_file_is_not_first_start(tmp_path: Path) -> None:
    path = tmp_path / "skulk.yaml"
    path.write_text(CONFIGURED)
    assert not local_config_is_first_start(path)


def test_marker_is_a_comment_older_builds_ignore() -> None:
    assert yaml.safe_load(FIRST_START_PAYLOAD) == {
        "model_store": {"store_host": "fresh-app", "store_path": "/fresh/store"}
    }


def test_refusal_matrix(tmp_path: Path, first_start_file: Path) -> None:
    configured = tmp_path / "configured.yaml"
    configured.write_text(CONFIGURED)
    assert refuses_first_start_config(FIRST_START_PAYLOAD, configured)
    assert not refuses_first_start_config(FIRST_START_PAYLOAD, first_start_file)
    assert not refuses_first_start_config(CONFIGURED, configured)
    assert not refuses_first_start_config(CONFIGURED, first_start_file)


def test_join_keeps_configured_settings_over_a_first_start_master(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    path = tmp_path / "skulk.yaml"
    path.write_text(CONFIGURED)

    merge_cluster_config_bootstrap(FIRST_START_PAYLOAD, path)

    assert yaml.safe_load(path.read_text()) == yaml.safe_load(CONFIGURED)


def test_fresh_fleet_still_converges_and_stays_first_start(
    first_start_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    merge_cluster_config_bootstrap(FIRST_START_PAYLOAD, first_start_file)

    text = first_start_file.read_text()
    assert yaml.safe_load(text)["model_store"]["store_host"] == "fresh-app"
    # Still nobody's settings: a configured node joining later keeps its own.
    assert config_text_is_first_start(text)


def test_fresh_node_adopts_configured_settings(
    first_start_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    merge_cluster_config_bootstrap(CONFIGURED, first_start_file)

    text = first_start_file.read_text()
    assert yaml.safe_load(text) == yaml.safe_load(CONFIGURED)
    assert not config_text_is_first_start(text)


@pytest.mark.asyncio
async def test_sync_keeps_configured_settings_over_a_first_start_broadcast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "skulk.yaml"
    path.write_text(CONFIGURED)
    monkeypatch.setattr(coordinator_mod, "resolve_config_path", lambda: path)

    await _make_coordinator()._sync_config(FIRST_START_PAYLOAD)

    assert path.read_text() == CONFIGURED


@pytest.mark.asyncio
async def test_sync_between_first_start_nodes_converges_and_stays_marked(
    first_start_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        coordinator_mod, "resolve_config_path", lambda: first_start_file
    )

    await _make_coordinator()._sync_config(FIRST_START_PAYLOAD)

    text = first_start_file.read_text()
    assert config_text_is_first_start(text)
    assert yaml.safe_load(text)["model_store"]["store_host"] == "fresh-app"


def test_automatic_writes_keep_first_start_origin(first_start_file: Path) -> None:
    # Legacy trust records are written automatically, not by a person.
    persist_model_trust_config(first_start_file, [])
    assert config_text_is_first_start(first_start_file.read_text())


def test_a_saved_settings_write_marks_the_file_configured(
    first_start_file: Path,
) -> None:
    update_skulk_config_atomic(
        first_start_file,
        lambda existing: {**existing, "intelligent_fabric": {"enabled": True}},
        first_start=False,
    )
    assert not config_text_is_first_start(first_start_file.read_text())


def test_a_hand_edited_first_start_file_is_configured(first_start_file: Path) -> None:
    # The header says the file is safe to edit; an edit that keeps the
    # comments still makes the settings the operator's.
    first_start_file.write_text(
        first_start_file.read_text() + "intelligent_fabric:\n  enabled: true\n"
    )
    assert not local_config_is_first_start(first_start_file)


def test_an_edited_store_value_is_configured(first_start_file: Path) -> None:
    text = first_start_file.read_text()
    path_line = next(line for line in text.splitlines() if "store_path:" in line)
    first_start_file.write_text(
        text.replace(path_line, "  store_path: /Volumes/Models")
    )
    assert not local_config_is_first_start(first_start_file)


def test_an_earlier_releases_first_start_file_is_recognized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2.5.0 wrote the header without a digest line.
    monkeypatch.setattr(config_mod.socket, "gethostname", lambda: "fresh-app.local")
    monkeypatch.setattr(config_mod, "SKULK_DATA_HOME", tmp_path / "data")
    store_path = tmp_path / "data" / "model-store"
    body = (
        "model_store:\n  store_host: fresh-app\n  store_port: 12415\n"
        f"  store_http_host: 127.0.0.1\n  store_path: {store_path}\n"
    )
    path = tmp_path / "skulk.yaml"
    path.write_text(_BOOTSTRAP_CONFIG_HEADER + body)
    assert local_config_is_first_start(path)
    path.write_text(_BOOTSTRAP_CONFIG_HEADER + body + "logging:\n  enabled: true\n")
    assert not local_config_is_first_start(path)
    # Only a store value changed: still somebody's choice.
    path.write_text(
        _BOOTSTRAP_CONFIG_HEADER + body.replace(str(store_path), "/Volumes/Models")
    )
    assert not local_config_is_first_start(path)
    path.write_text(_BOOTSTRAP_CONFIG_HEADER + body.replace("fresh-app", "kite4"))
    assert not local_config_is_first_start(path)


def test_the_installers_first_start_file_is_recognized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_mod.socket, "gethostname", lambda: "kite9")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # The body install.sh writes, comments included (install.sh: model store).
    installer = (
        "# Generated by install.sh: bootstrap model-store defaults so the store-first\n"
        "# download flow works immediately. Safe to edit or delete.\n"
        "model_store:\n"
        '  store_host: "kite9"\n'
        "  # Kept outside operating-system dynamic client-port ranges.\n"
        "  store_port: 12415\n"
        '  store_http_host: "127.0.0.1"\n'
        f'  store_path: "{tmp_path}/.skulk/model-store"\n'
    )
    path = tmp_path / "skulk.yaml"
    path.write_text(installer)
    assert local_config_is_first_start(path)
    path.write_text(installer + "intelligent_fabric:\n  enabled: true\n")
    assert not local_config_is_first_start(path)
    path.write_text(installer.replace("12415", "52416"))
    assert not local_config_is_first_start(path)


def test_a_setting_above_the_digest_line_is_configured(first_start_file: Path) -> None:
    text = first_start_file.read_text()
    digest_line = next(
        line for line in text.splitlines(keepends=True) if "settings digest" in line
    )
    first_start_file.write_text(
        text.replace(digest_line, "logging:\n  enabled: true\n" + digest_line)
    )
    assert not local_config_is_first_start(first_start_file)


def test_installer_still_writes_the_recognized_header() -> None:
    # Keeps install.sh and the recognizer from drifting apart.
    installer = Path(__file__).resolve().parents[3] / "install.sh"
    assert config_mod._INSTALLER_FIRST_START_MARKER in installer.read_text()


def test_an_earlier_releases_self_broadcast_rewrite_is_recognized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2.5.0: a lone node applied its own store broadcast and rewrote its
    # first-start file without comments, every store default spelled out.
    monkeypatch.setattr(config_mod.socket, "gethostname", lambda: "fresh-app.local")
    monkeypatch.setattr(config_mod, "SKULK_DATA_HOME", tmp_path / "data")
    rewritten = (
        "model_store:\n"
        "  enabled: true\n"
        "  store_host: fresh-app\n"
        "  store_http_host: 192.168.0.50\n"
        "  store_port: 12415\n"
        f"  store_path: {tmp_path / 'data' / 'model-store'}\n"
        "  download:\n    allow_hf_fallback: true\n"
        "  staging:\n    enabled: true\n    cleanup_on_deactivate: true\n"
        "    staging_keep_recent_gb: 40.0\n"
        "  reconciliation:\n    enabled: true\n    inventory_only: false\n"
        "    interval_seconds: 300\n"
        "  node_overrides: {}\n"
    )
    path = tmp_path / "skulk.yaml"
    path.write_text(rewritten)
    assert local_config_is_first_start(path)
    # The same text received from another node is not marked, so it is
    # never refused on content alone.
    assert not config_text_is_first_start(rewritten)
    for edited in (
        rewritten + "intelligent_fabric:\n  enabled: true\n",
        rewritten.replace(
            "staging_keep_recent_gb: 40.0", "staging_keep_recent_gb: 80.0"
        ),
        rewritten.replace("store_host: fresh-app", "store_host: kite4"),
    ):
        path.write_text(edited)
        assert not local_config_is_first_start(path)


def test_saved_default_looking_settings_stay_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Somebody saved settings that equal the first-start store: their choice.
    monkeypatch.setattr(config_mod.socket, "gethostname", lambda: "fresh-app")
    monkeypatch.setattr(config_mod, "SKULK_DATA_HOME", tmp_path / "data")
    path = tmp_path / "skulk.yaml"
    store = {
        "store_host": "fresh-app",
        "store_port": 12415,
        "store_http_host": "127.0.0.1",
        "store_path": str(tmp_path / "data" / "model-store"),
    }
    update_skulk_config_atomic(
        path, lambda _existing: {"model_store": store}, first_start=False
    )
    assert not local_config_is_first_start(path)
    # Automatic writes keep that origin.
    persist_model_trust_config(path, [])
    assert not local_config_is_first_start(path)


def test_a_broken_digest_is_configured_even_if_the_content_looks_default(
    first_start_file: Path,
) -> None:
    text = first_start_file.read_text()
    first_start_file.write_text(
        text.replace("store_http_host: 127.0.0.1", "store_http_host: 192.168.0.9")
    )
    assert not local_config_is_first_start(first_start_file)


def test_automatic_writes_keep_a_legacy_first_start_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A comment-free 2.5.0 first-start file, then a legacy trust write.
    monkeypatch.setattr(config_mod.socket, "gethostname", lambda: "fresh-app")
    monkeypatch.setattr(config_mod, "SKULK_DATA_HOME", tmp_path / "data")
    path = tmp_path / "skulk.yaml"
    path.write_text(
        "model_store:\n  store_host: fresh-app\n  store_http_host: 192.168.0.50\n"
        f"  store_port: 12415\n  store_path: {tmp_path / 'data' / 'model-store'}\n"
    )
    assert local_config_is_first_start(path)
    persist_model_trust_config(path, [])
    assert local_config_is_first_start(path)


def test_an_earlier_releases_file_with_empty_trust_state_is_first_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2.5.0 snapshot hydration wrote an empty legacy trust section on its own.
    monkeypatch.setattr(config_mod.socket, "gethostname", lambda: "fresh-app")
    monkeypatch.setattr(config_mod, "SKULK_DATA_HOME", tmp_path / "data")
    body = (
        "model_store:\n  store_host: fresh-app\n  store_http_host: 192.168.0.50\n"
        f"  store_port: 12415\n  store_path: {tmp_path / 'data' / 'model-store'}\n"
    )
    path = tmp_path / "skulk.yaml"
    path.write_text(body + "model_trust:\n  approved_remote_code_identities: []\n")
    assert local_config_is_first_start(path)
    path.write_text(
        body
        + "model_trust:\n  approved_remote_code_identities:\n"
        + f"  - card_{'a' * 52}\n"
    )
    assert not local_config_is_first_start(path)
