"""``skulk engines``: the terminal form of the engines report and its three changes."""

from __future__ import annotations

import json

import httpx
import pytest

from skulk.engines.cli import Json, main

BUILD = "c" * 64
OLDER = "b" * 64
HELD: Json = {
    "engineId": "foxlight.tensorfold",
    "lane": "rocm",
    "backendTag": "tensorfold-rocm",
    "status": "active",
    "build": BUILD,
    "engineVersion": "1.3.2",
    "installedBuilds": [OLDER, BUILD],
    "rollbackBuild": OLDER,
    "loadResults": [
        {
            "build": BUILD,
            "outcome": "refused",
            "code": "load_refused",
            "modelId": "org/model",
            "atUnixMs": 1,
        }
    ],
}
OFFERED: Json = {**HELD, "lane": "cuda", "status": "offered", "installedBuilds": []}


def _report(*entries: tuple[str, Json]) -> Json:
    return {
        "packagesEnabled": True,
        "engines": [
            {
                "engineId": "foxlight.tensorfold",
                "name": "tensorfold",
                "nodes": [{"nodeId": node, "package": package} for node, package in entries],
            }
        ]
        if entries
        else [],
    }


class _Node:
    """A stand-in for the local node's API that records what it was asked."""

    def __init__(self, report: Json, change: tuple[int, Json] | None = None) -> None:
        self.report = report
        self.change = change if change is not None else (200, {"package": HELD})
        self.asked: list[tuple[str, str, Json | None]] = []

    def __call__(
        self, method: str, path: str, body: Json | None, timeout: float
    ) -> httpx.Response:
        self.asked.append((method, path, body))
        if path == "/node_id":
            return httpx.Response(200, json="node-a")
        if path == "/v1/engines":
            return httpx.Response(200, json=self.report)
        return httpx.Response(self.change[0], json=self.change[1])


def test_list_shows_each_node_its_builds_and_its_last_load(
    capsys: pytest.CaptureFixture[str],
) -> None:
    node = _Node(_report(("node-a", HELD), ("node-b", OFFERED)))

    assert main(["list"], call=node) == 0

    shown = capsys.readouterr().out
    assert shown.splitlines()[0] == "foxlight.tensorfold"
    assert f"node-a: rocm, active, build {BUILD[:12]}, version 1.3.2" in shown
    assert f"earlier build {OLDER[:12]}, 2 builds on disk" in shown
    assert "last load refused (load_refused): org/model" in shown
    # The full digest is what activate and remove take.
    assert f"on disk: {OLDER}" in shown
    assert "node-b: cuda, offered" in shown


def test_list_says_so_when_there_is_nothing_and_can_print_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["list"], call=_Node(_report())) == 0
    assert "No node holds or is offered an engine package." in capsys.readouterr().out

    assert main(["list", "--json"], call=_Node(_report(("node-a", HELD)))) == 0
    assert json.loads(capsys.readouterr().out)[0]["nodes"][0]["package"] == HELD


def test_a_change_names_the_node_and_lane_it_was_given(
    capsys: pytest.CaptureFixture[str],
) -> None:
    node = _Node(_report(("node-a", HELD)))

    code = main(
        ["activate", "foxlight.tensorfold", OLDER, "--node", "node-b", "--lane", "cuda"],
        call=node,
    )

    assert code == 0
    assert node.asked == [
        (
            "POST",
            "/v1/engines/foxlight.tensorfold/activate",
            {"nodeId": "node-b", "lane": "cuda", "build": OLDER},
        )
    ]
    assert "foxlight.tensorfold on node-b: rocm, active" in capsys.readouterr().out


def test_without_a_node_or_lane_this_machines_only_package_is_meant() -> None:
    node = _Node(_report(("node-a", HELD), ("node-a", OFFERED), ("node-b", HELD)))

    assert main(["rollback", "foxlight.tensorfold"], call=node) == 0
    assert main(["remove", "foxlight.tensorfold"], call=node) == 0
    assert main(["remove", "foxlight.tensorfold", OLDER], call=node) == 0

    changes = [(path, body) for method, path, body in node.asked if method == "POST"]
    assert changes == [
        ("/v1/engines/foxlight.tensorfold/rollback", {"nodeId": "node-a", "lane": "rocm"}),
        ("/v1/engines/foxlight.tensorfold/remove", {"nodeId": "node-a", "lane": "rocm"}),
        (
            "/v1/engines/foxlight.tensorfold/remove",
            {"nodeId": "node-a", "lane": "rocm", "build": OLDER},
        ),
    ]


def test_a_node_with_two_lanes_or_none_must_be_told_which(
    capsys: pytest.CaptureFixture[str],
) -> None:
    two = _Node(_report(("node-a", HELD), ("node-a", {**HELD, "lane": "cpu"})))
    assert main(["rollback", "foxlight.tensorfold"], call=two) == 1
    assert "holds foxlight.tensorfold for cpu, rocm. Say which with --lane." in (
        capsys.readouterr().err
    )

    none = _Node(_report(("node-b", HELD)))
    assert main(["rollback", "foxlight.tensorfold"], call=none) == 1
    assert "Node node-a holds no foxlight.tensorfold package" in capsys.readouterr().err
    assert all(method == "GET" for method, _, _ in (*two.asked, *none.asked))


def test_a_removed_package_and_a_refusal_are_both_said_plainly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gone = _Node(_report(("node-a", HELD)), change=(200, {"package": None}))
    assert main(["remove", "foxlight.tensorfold"], call=gone) == 0
    assert "the node no longer holds this package" in capsys.readouterr().out

    refused = _Node(
        _report(("node-a", HELD)),
        change=(
            409,
            {
                "error": {
                    "message": "A model on the node is running on a build this would delete. Stop it first.",
                    "type": "Conflict",
                    "code": 409,
                }
            },
        ),
    )
    assert main(["remove", "foxlight.tensorfold"], call=refused) == 1
    assert capsys.readouterr().err.strip() == (
        "A model on the node is running on a build this would delete. Stop it first."
    )

    malformed = _Node(_report(("node-a", HELD)), change=(422, {"detail": [{"loc": ["body"]}]}))
    assert main(["remove", "foxlight.tensorfold"], call=malformed) == 1
    assert capsys.readouterr().err.strip() == "The node answered 422."


def test_a_node_that_is_not_running_is_said_so(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unreachable(method: str, path: str, body: Json | None, timeout: float) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert main(["list"], call=unreachable) == 1
    assert "did not answer (ConnectError). Is it running?" in capsys.readouterr().err


def test_an_unknown_lane_is_a_command_line_error() -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["rollback", "foxlight.tensorfold", "--lane", "gpu"], call=_Node(_report()))
    assert exit_info.value.code == 2


NEWER = "e" * 64


def test_list_shows_pinned_build_and_available_update(
    capsys: pytest.CaptureFixture[str],
) -> None:
    pkg: Json = {
        **HELD,
        "pinnedBuild": BUILD,
        "pinRevision": 2,
        "availableBuild": NEWER,
        "availableEngineVersion": "1.4.0",
        "availableGeneration": 5,
        "availableChannel": "stable",
        "updateAvailable": True,
    }
    assert main(["list"], call=_Node(_report(("node-a", pkg)))) == 0
    shown = capsys.readouterr().out
    assert f"pinned {BUILD[:12]} rev 2" in shown
    assert f"update available {NEWER[:12]} (1.4.0)" in shown
    assert f"pinned: {BUILD} (revision 2)" in shown
    assert f"available: {NEWER} (version 1.4.0, gen 5, stable)" in shown


def test_check_refreshes_polls_until_done_and_lists_updates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, str, Json | None]] = []
    polls = 0

    def fake_call(
        method: str, path: str, body: Json | None, timeout: float
    ) -> httpx.Response:
        nonlocal polls
        calls.append((method, path, body))
        if method == "POST" and path == "/v1/engines/refresh":
            return httpx.Response(
                202,
                json={
                    "operations": [
                        {
                            "operationId": "refresh-1",
                            "nodeId": "node-a",
                            "kind": "refresh",
                            "phase": "queued",
                        }
                    ],
                    "engines": _report(("node-a", HELD)),
                },
            )
        if method == "GET" and path == "/v1/engines/operations/refresh-1":
            polls += 1
            return httpx.Response(
                200,
                json={
                    "operationId": "refresh-1",
                    "nodeId": "node-a",
                    "kind": "refresh",
                    "phase": "completed",
                },
            )
        if method == "GET" and path == "/v1/engines":
            updated = {
                **HELD,
                "availableBuild": NEWER,
                "availableEngineVersion": "1.4.0",
                "updateAvailable": True,
            }
            return httpx.Response(200, json=_report(("node-a", updated)))
        return httpx.Response(500, json={})

    code = main(
        ["check", "--node", "node-a"],
        call=fake_call,
        sleep_fn=lambda _: None,
    )
    assert code == 0
    assert polls == 1
    assert calls[0] == ("POST", "/v1/engines/refresh", {"nodeId": "node-a"})
    out = capsys.readouterr().out
    assert f"available: {NEWER}" in out


def test_install_and_update_poll_to_completion_and_support_no_wait(
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, str, Json | None]] = []
    poll_states = [
        {
            "operationId": "op-upd-1",
            "nodeId": "node-a",
            "kind": "update",
            "targetBuild": NEWER,
            "phase": "downloading",
            "bytesDownloaded": 100,
            "bytesTotal": 200,
        },
        {
            "operationId": "op-upd-1",
            "nodeId": "node-a",
            "kind": "update",
            "targetBuild": NEWER,
            "committedActiveBuild": NEWER,
            "phase": "completed",
            "message": "Engine package build activated.",
        },
    ]

    def fake_call(
        method: str, path: str, body: Json | None, timeout: float
    ) -> httpx.Response:
        calls.append((method, path, body))
        if path == "/v1/engines/foxlight.tensorfold/install":
            return httpx.Response(
                202,
                json={
                    "operationId": "op-stg-1",
                    "nodeId": "node-a",
                    "kind": "stage",
                    "targetBuild": NEWER,
                    "phase": "queued",
                },
            )
        if path == "/v1/engines/foxlight.tensorfold/update":
            return httpx.Response(
                202,
                json={
                    "operationId": "op-upd-1",
                    "nodeId": "node-a",
                    "kind": "update",
                    "targetBuild": NEWER,
                    "phase": "queued",
                },
            )
        if path == "/v1/engines/operations/op-upd-1":
            return httpx.Response(200, json=poll_states.pop(0))
        return httpx.Response(500, json={})

    code_install = main(
        [
            "install",
            "foxlight.tensorfold",
            "--node",
            "node-a",
            "--lane",
            "rocm",
            "--build",
            NEWER,
            "--no-wait",
        ],
        call=fake_call,
        sleep_fn=lambda _: None,
    )
    assert code_install == 0
    assert "op-stg-1" in capsys.readouterr().out

    code_update = main(
        [
            "update",
            "foxlight.tensorfold",
            "--node",
            "node-a",
            "--lane",
            "rocm",
            "--build",
            NEWER,
            "--expected-active",
            BUILD,
            "--pin-action",
            "pin_target",
            "--expected-pin-revision",
            "1",
        ],
        call=fake_call,
        sleep_fn=lambda _: None,
    )
    assert code_update == 0
    out = capsys.readouterr().out
    assert f"active {NEWER}" in out
    assert calls[1] == (
        "POST",
        "/v1/engines/foxlight.tensorfold/update",
        {
            "nodeId": "node-a",
            "lane": "rocm",
            "build": NEWER,
            "expectedActiveBuild": BUILD,
            "pinAction": "pin_target",
            "expectedPinRevision": 1,
        },
    )


def test_pin_unpin_and_cancel_commands(capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[tuple[str, str, Json | None]] = []

    def fake_call(
        method: str, path: str, body: Json | None, timeout: float
    ) -> httpx.Response:
        calls.append((method, path, body))
        if method == "GET" and path == "/v1/engines":
            return httpx.Response(
                200, json=_report(("node-a", {**HELD, "pinRevision": 2}))
            )
        if method == "PUT" and path == "/v1/engines/foxlight.tensorfold/pin":
            return httpx.Response(
                200,
                json={
                    "nodeId": "node-a",
                    "engineId": "foxlight.tensorfold",
                    "lane": "rocm",
                    "revision": 3,
                    "pinnedBuild": BUILD,
                },
            )
        if method == "DELETE" and path.startswith("/v1/engines/foxlight.tensorfold/pin?"):
            return httpx.Response(
                200,
                json={
                    "nodeId": "node-a",
                    "engineId": "foxlight.tensorfold",
                    "lane": "rocm",
                    "revision": 4,
                    "pinnedBuild": None,
                },
            )
        if method == "DELETE" and path == "/v1/engines/operations/op-1":
            return httpx.Response(
                200,
                json={
                    "operationId": "op-1",
                    "nodeId": "node-a",
                    "kind": "update",
                    "phase": "completed",
                    "committedActiveBuild": NEWER,
                },
            )
        return httpx.Response(500, json={})

    assert (
        main(
            [
                "pin",
                "foxlight.tensorfold",
                "--node",
                "node-a",
                "--lane",
                "rocm",
                "--build",
                BUILD,
            ],
            call=fake_call,
        )
        == 0
    )
    assert f"Pinned foxlight.tensorfold (rocm) on node-a to {BUILD} (revision 3)." in (
        capsys.readouterr().out
    )
    assert (
        main(
            [
                "unpin",
                "foxlight.tensorfold",
                "--node",
                "node-a",
                "--lane",
                "rocm",
                "--expected-revision",
                "3",
            ],
            call=fake_call,
        )
        == 0
    )
    assert "Unpinned foxlight.tensorfold (rocm) on node-a (revision 4)." in (
        capsys.readouterr().out
    )
    assert main(["cancel", "op-1"], call=fake_call) == 0
    assert f"active {NEWER}" in capsys.readouterr().out
    assert calls[1] == (
        "PUT",
        "/v1/engines/foxlight.tensorfold/pin",
        {
            "nodeId": "node-a",
            "lane": "rocm",
            "build": BUILD,
            "expectedRevision": 2,
        },
    )
    assert calls[2] == (
        "DELETE",
        "/v1/engines/foxlight.tensorfold/pin?nodeId=node-a&lane=rocm&expectedRevision=3",
        None,
    )
