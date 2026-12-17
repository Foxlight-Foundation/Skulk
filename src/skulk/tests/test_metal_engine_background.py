# pyright: reportPrivateUsage=false, reportUnknownLambdaType=false, reportUnknownArgumentType=false
"""A Mac's first start no longer waits for the Metal embedding engine.

The managed llama.cpp build on Apple Silicon serves only GGUF embedding
models (MLX serves chat), yet startup downloaded it before the API came up,
so the Mac app sat at "Starting" for minutes on a slow connection.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import skulk.main as main
from skulk.provisioning import llama_server
from skulk.shared.types.node_facts import NodeFacts


def _facts(platform: str, state: str = "not_configured") -> NodeFacts:
    return cast(
        NodeFacts,
        cast(
            object,
            SimpleNamespace(
                platform=platform,
                llama_server_binary=SimpleNamespace(state=state),
                gpus_of=lambda _vendor: (),
            ),
        ),
    )


@pytest.fixture(autouse=True)
def _apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    monkeypatch.setattr(llama_server.platform_module, "machine", lambda: "arm64")
    monkeypatch.delenv(llama_server.AUTOPROVISION_OPT_OUT_ENV, raising=False)


def test_a_fresh_mac_fetches_after_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llama_server, "managed_llama_server_path", lambda **_: None)
    assert main._fetches_metal_engine_in_background(_facts("darwin"))


def test_an_installed_engine_is_wired_before_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        llama_server,
        "managed_llama_server_path",
        lambda **_: Path("/engines/llama-server"),
    )
    assert not main._fetches_metal_engine_in_background(_facts("darwin"))


@pytest.mark.parametrize(
    ("platform", "state", "opted_out"),
    [
        # Linux: llama.cpp is the main chat engine, so startup still installs it.
        ("linux", "not_configured", False),
        # An explicit override or opt-out keeps today's behavior.
        ("darwin", "valid", False),
        ("darwin", "not_configured", True),
    ],
)
def test_other_nodes_keep_installing_before_startup(
    monkeypatch: pytest.MonkeyPatch, platform: str, state: str, opted_out: bool
) -> None:
    monkeypatch.setattr(llama_server, "managed_llama_server_path", lambda **_: None)
    if opted_out:
        monkeypatch.setenv(llama_server.AUTOPROVISION_OPT_OUT_ENV, "1")
    assert not main._fetches_metal_engine_in_background(_facts(platform, state))


def test_background_fetch_advertises_the_engine_once_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import skulk.facts as facts_module
    import skulk.provisioning as provisioning

    refreshed: list[bool] = []
    monkeypatch.setattr(facts_module, "current_node_facts", lambda: _facts("darwin"))
    monkeypatch.setattr(
        facts_module, "refresh_node_facts", lambda: refreshed.append(True)
    )
    monkeypatch.setattr(
        provisioning, "ensure_llama_server", lambda _f: Path("/engines/llama-server")
    )

    main._provision_metal_engine_in_background()

    assert refreshed == [True]


def test_a_failed_background_fetch_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import skulk.facts as facts_module
    import skulk.provisioning as provisioning

    def _offline(_facts: object) -> Path:
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(facts_module, "current_node_facts", lambda: _facts("darwin"))
    monkeypatch.setattr(provisioning, "ensure_llama_server", _offline)

    main._provision_metal_engine_in_background()
