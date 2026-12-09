"""``skulk engines``: list engine packages and manage installs, updates and pins.

Every command talks to the Skulk node running on this machine, over its
ordinary API, and so does exactly what the same routes do for any other
caller: ``list`` reads ``GET /v1/engines``; ``check`` calls
``POST /v1/engines/refresh``; ``install``, ``update``, ``activate``,
``rollback``, ``remove``, ``pin`` and ``unpin`` call the routes under
``/v1/engines/{engine_id}``; and ``cancel`` calls
``DELETE /v1/engines/operations/{operation_id}``. Nothing is read from or
written to this machine's packages folder directly, so a change is made by
the node that holds the package, which may be another machine.

Exit codes: 0 when the command did what was asked, 1 when the node refused
or could not be reached, 2 for a command line that cannot be understood.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from typing import Final, cast
from urllib.parse import urlencode

import httpx

DEFAULT_API_PORT: Final = 52415

_READ_TIMEOUT_SECONDS: Final = 15.0
# A change waits for the node to hash a build and answer; the route itself
# gives up after 100 seconds and says so.
_CHANGE_TIMEOUT_SECONDS: Final = 130.0
_POLL_INTERVAL_SECONDS: Final = 0.5
_MAX_WAIT_SECONDS: Final = 1800.0
_TERMINAL_PHASES: Final = frozenset({"completed", "cancelled", "failed"})

Json = dict[str, object]
Call = Callable[[str, str, Json | None, float], httpx.Response]
"""``(method, path, body, timeout) -> response``. Injected by tests."""


class EnginesCommandError(Exception):
    """A command that could not do what was asked, with a sentence for a person."""


def _local_call(api_port: int) -> Call:
    """Build the caller that reaches the node on this machine."""
    origin = f"http://127.0.0.1:{api_port}"

    def call(
        method: str, path: str, body: Json | None, timeout: float
    ) -> httpx.Response:
        return httpx.request(method, f"{origin}{path}", json=body, timeout=timeout)

    return call


def _ask(
    call: Call, method: str, path: str, body: Json | None, timeout: float
) -> object:
    """Call the node and return its JSON answer, or raise with what it said."""
    try:
        response = call(method, path, body, timeout)
    except httpx.HTTPError as error:
        raise EnginesCommandError(
            "The Skulk node on this machine did not answer "
            f"({type(error).__name__}). Is it running?"
        ) from None
    try:
        payload = cast(object, response.json())
    except ValueError:
        payload = None
    if 200 <= response.status_code < 300:
        return payload
    error = cast(Json, payload).get("error") if isinstance(payload, dict) else None
    message = cast(Json, error).get("message") if isinstance(error, dict) else None
    raise EnginesCommandError(
        message
        if isinstance(message, str) and message
        else f"The node answered {response.status_code}."
    )


def _engines(call: Call) -> list[Json]:
    """Read the cluster's engine packages report."""
    report = _ask(call, "GET", "/v1/engines", None, _READ_TIMEOUT_SECONDS)
    engines = cast(Json, report).get("engines") if isinstance(report, dict) else None
    if not isinstance(engines, list):
        raise EnginesCommandError("The node's engines report could not be read.")
    return [
        cast(Json, engine)
        for engine in cast(list[object], engines)
        if isinstance(engine, dict)
    ]


def _lanes(
    engines: list[Json],
    engine_id: str,
    node_id: str,
    *,
    include_offered: bool = False,
) -> list[Json]:
    """The package lanes one node reports for one engine."""
    matched: list[Json] = []
    for engine in engines:
        if engine.get("engineId") != engine_id:
            continue
        for entry in cast(list[Json], engine.get("nodes") or []):
            package = cast(Json, entry.get("package") or {})
            if entry.get("nodeId") != node_id:
                continue
            if include_offered or package.get("status") != "offered":
                matched.append(package)
    return matched


def _package_for(
    engines: list[Json], engine_id: str, node_id: str, lane: str
) -> Json | None:
    """Find one reported lane entry for ``(engine_id, node_id, lane)``."""
    for pkg in _lanes(engines, engine_id, node_id, include_offered=True):
        if pkg.get("lane") == lane:
            return pkg
    return None


def _short(build: object) -> str:
    return f"{build[:12]}" if isinstance(build, str) and build else "unknown"


def _describe(package: Json) -> str:
    """One line for one package lane."""
    parts = [str(package.get("lane")), str(package.get("status"))]
    if package.get("build"):
        parts.append(f"build {_short(package.get('build'))}")
    if package.get("engineVersion"):
        parts.append(f"version {package.get('engineVersion')}")
    if package.get("problem"):
        parts.append(f"problem {package.get('problem')}")
    if package.get("rollbackBuild"):
        parts.append(f"earlier build {_short(package.get('rollbackBuild'))}")
    if package.get("pinnedBuild"):
        rev = package.get("pinRevision")
        rev_text = f" rev {rev}" if isinstance(rev, int) else ""
        parts.append(f"pinned {_short(package.get('pinnedBuild'))}{rev_text}")
    if package.get("updateAvailable") and package.get("availableBuild"):
        avail = f"update available {_short(package.get('availableBuild'))}"
        if package.get("availableEngineVersion"):
            avail = f"{avail} ({package.get('availableEngineVersion')})"
        parts.append(avail)
    on_disk = cast(list[object], package.get("installedBuilds") or [])
    if len(on_disk) > 1:
        parts.append(f"{len(on_disk)} builds on disk")
    for result in cast(list[Json], package.get("loadResults") or [])[:1]:
        outcome = str(result.get("outcome"))
        if result.get("code"):
            outcome = f"{outcome} ({result.get('code')})"
        parts.append(f"last load {outcome}: {result.get('modelId')}")
    return ", ".join(parts)


def _render(engines: list[Json]) -> str:
    """The engines report as text."""
    if not engines:
        return "No node holds or is offered an engine package."
    lines: list[str] = []
    for engine in engines:
        lines.append(str(engine.get("engineId")))
        for entry in cast(list[Json], engine.get("nodes") or []):
            package = cast(Json, entry.get("package") or {})
            lines.append(f"  {entry.get('nodeId')}: {_describe(package)}")
            for build in cast(list[object], package.get("installedBuilds") or []):
                lines.append(f"      on disk: {build}")
            if package.get("pinnedBuild"):
                lines.append(
                    f"      pinned: {package.get('pinnedBuild')} "
                    f"(revision {package.get('pinRevision', 0)})"
                )
            if package.get("updateAvailable") and package.get("availableBuild"):
                extra: list[str] = []
                if package.get("availableEngineVersion"):
                    extra.append(f"version {package.get('availableEngineVersion')}")
                if package.get("availableGeneration") is not None:
                    extra.append(f"gen {package.get('availableGeneration')}")
                if package.get("availableChannel"):
                    extra.append(str(package.get("availableChannel")))
                suffix = f" ({', '.join(extra)})" if extra else ""
                lines.append(
                    f"      available: {package.get('availableBuild')}{suffix}"
                )
    return "\n".join(lines)


def _local_node_id(call: Call) -> str:
    answer = _ask(call, "GET", "/node_id", None, _READ_TIMEOUT_SECONDS)
    if not isinstance(answer, str) or not answer:
        raise EnginesCommandError("This machine's node did not say which node it is.")
    return answer


def _target(
    call: Call,
    engine_id: str,
    node: str | None,
    lane: str | None,
    *,
    include_offered: bool = False,
) -> tuple[str, str]:
    """Settle which node and accelerator class a change is for.

    Without ``--node`` the node on this machine is meant. Without ``--lane``
    the node's only package for the engine is meant; a node holding the
    engine for more than one accelerator class must be told which.
    """
    if node is None:
        node = _local_node_id(call)
    if lane is not None:
        return node, lane
    matches = _lanes(
        _engines(call), engine_id, node, include_offered=include_offered
    )
    if len(matches) == 1:
        return node, str(matches[0].get("lane"))
    if not matches:
        verb = "reports" if include_offered else "holds"
        raise EnginesCommandError(
            f"Node {node} {verb} no {engine_id} package. Run `skulk engines list` "
            "to see what each node holds."
        )
    choices = ", ".join(sorted(str(package.get("lane")) for package in matches))
    raise EnginesCommandError(
        f"Node {node} holds {engine_id} for {choices}. Say which with --lane."
    )


def _wait_operation(
    call: Call,
    operation: Json,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Json:
    """Poll ``GET /v1/engines/operations/{operation_id}`` until terminal."""
    current = operation
    op_id = current.get("operationId")
    if not isinstance(op_id, str) or not op_id:
        return current
    deadline = time.monotonic() + _MAX_WAIT_SECONDS
    while str(current.get("phase", "")) not in _TERMINAL_PHASES:
        if time.monotonic() >= deadline:
            raise EnginesCommandError(
                f"Operation {op_id} is still {current.get('phase')} after waiting. "
                f"Check `GET /v1/engines/operations/{op_id}`."
            )
        sleep_fn(_POLL_INTERVAL_SECONDS)
        polled = _ask(
            call,
            "GET",
            f"/v1/engines/operations/{op_id}",
            None,
            _READ_TIMEOUT_SECONDS,
        )
        if not isinstance(polled, dict):
            raise EnginesCommandError(f"Operation {op_id} returned an unreadable response.")
        current = cast(Json, polled)
    return current


def _format_operation(operation: Json) -> str:
    """Format one operation snapshot as a concise single-line summary."""
    op_id = str(operation.get("operationId", "unknown"))
    kind = str(operation.get("kind", "operation"))
    phase = str(operation.get("phase", "unknown"))
    node_id = str(operation.get("nodeId", "unknown"))
    parts = [f"{kind} {op_id} on {node_id}: {phase}"]
    if operation.get("targetBuild"):
        parts.append(f"target {operation.get('targetBuild')}")
    if operation.get("committedActiveBuild"):
        parts.append(f"active {operation.get('committedActiveBuild')}")
    if operation.get("errorCode"):
        parts.append(f"error {operation.get('errorCode')}")
    if operation.get("message"):
        parts.append(str(operation.get("message")))
    return "; ".join(parts)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skulk engines",
        description="List engine packages and manage installs, updates and pins.",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=DEFAULT_API_PORT,
        help="Port of the Skulk node on this machine (default: 52415).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="Show every node's engine packages.")
    listing.add_argument("--json", action="store_true", help="Print the report as JSON.")

    check = commands.add_parser(
        "check",
        help="Refresh signed engine package discovery and list available updates.",
        description="Refresh signed engine package discovery without activating anything.",
    )
    check.add_argument(
        "--node", help="Refresh only this node (default: all live nodes)."
    )
    check.add_argument(
        "--offline",
        action="store_true",
        help="Re-verify retained caches only without network access.",
    )
    check.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately after starting discovery refresh.",
    )
    check.add_argument("--json", action="store_true", help="Print the report as JSON.")

    def target_cmd(name: str, summary: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("engine_id", help="The engine, such as foxlight.tensorfold.")
        command.add_argument(
            "--node", help="The node to target (default: the node on this machine)."
        )
        command.add_argument(
            "--lane",
            choices=("metal", "cuda", "rocm", "vulkan", "cpu"),
            help="The accelerator class (default: the node's only one for the engine).",
        )
        return command

    def add_wait_flags(cmd: argparse.ArgumentParser) -> None:
        wait_group = cmd.add_mutually_exclusive_group()
        wait_group.add_argument(
            "--wait",
            dest="wait",
            action="store_true",
            default=True,
            help="Wait until the operation finishes (default).",
        )
        wait_group.add_argument(
            "--no-wait",
            dest="wait",
            action="store_false",
            help="Print the operation handle and exit without waiting.",
        )

    def add_guard_flags(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument(
            "--expected-active",
            help="Manifest digest asserted as the active build before commit.",
        )
        cmd.add_argument(
            "--pin-action",
            choices=("keep", "pin_target", "clear_pin", "clear"),
            default=None,
            help="How to handle the lane's pin: keep, pin_target or clear_pin.",
        )
        cmd.add_argument(
            "--expected-pin-revision",
            type=int,
            default=None,
            help="Expected current pin revision (required with pin_target or clear_pin).",
        )

    install_cmd = target_cmd(
        "install",
        "Stage a verified engine package build on a node without changing active selection.",
    )
    install_cmd.add_argument(
        "--build",
        help="Exact manifest digest to stage (default: node's channel recommendation).",
    )
    install_cmd.add_argument(
        "--bundle-path",
        help="Local directory on the target node holding a signed package bundle.",
    )
    install_cmd.add_argument(
        "--offline",
        action="store_true",
        help="Forbid network I/O; verify only already-staged builds or --bundle-path.",
    )
    install_cmd.add_argument(
        "--operation-id", help="Optional caller-supplied idempotent operation ID."
    )
    add_wait_flags(install_cmd)

    update_cmd = target_cmd(
        "update",
        "Stage and atomically activate a verified engine package build on a node.",
    )
    update_cmd.add_argument(
        "--build",
        help="Exact manifest digest to update to (default: node's channel recommendation).",
    )
    update_cmd.add_argument(
        "--bundle-path",
        help="Local directory on the target node holding a signed package bundle.",
    )
    update_cmd.add_argument(
        "--offline",
        action="store_true",
        help="Forbid network I/O; verify only already-staged builds or --bundle-path.",
    )
    update_cmd.add_argument(
        "--operation-id", help="Optional caller-supplied idempotent operation ID."
    )
    add_guard_flags(update_cmd)
    add_wait_flags(update_cmd)

    activate_cmd = target_cmd(
        "activate", "Make a build on a node's disk the one new launches use."
    )
    activate_cmd.add_argument(
        "build", help="Manifest digest of the build, as `list` shows it."
    )
    add_guard_flags(activate_cmd)

    rollback_cmd = target_cmd(
        "rollback", "Return to the build that was active before."
    )
    add_guard_flags(rollback_cmd)

    target_cmd(
        "remove", "Delete one build, or the whole package when no build is named."
    ).add_argument("build", nargs="?", help="Manifest digest of the build to delete.")

    pin_cmd = target_cmd(
        "pin", "Pin an engine package lane on a node to an exact manifest digest."
    )
    pin_cmd.add_argument(
        "--build", required=True, help="Manifest digest to pin for this node and lane."
    )
    pin_cmd.add_argument(
        "--expected-revision",
        type=int,
        default=None,
        help="Expected current pin revision (default: read from GET /v1/engines).",
    )

    unpin_cmd = target_cmd(
        "unpin", "Clear the pin on an engine package lane (writes an unpin tombstone)."
    )
    unpin_cmd.add_argument(
        "--expected-revision",
        type=int,
        default=None,
        help="Expected current pin revision (default: read from GET /v1/engines).",
    )

    cancel_cmd = commands.add_parser(
        "cancel",
        help="Cancel an in-flight engine package operation.",
        description="Request cancellation of an in-flight engine package operation.",
    )
    cancel_cmd.add_argument("operation_id", help="Identifier of the operation to cancel.")
    return parser


def _resolve_expected_pin_revision(
    call: Call,
    engine_id: str,
    node: str,
    lane: str,
    explicit: int | None,
) -> int:
    if explicit is not None:
        return explicit
    pkg = _package_for(_engines(call), engine_id, node, lane)
    if pkg is not None and isinstance(pkg.get("pinRevision"), int):
        return cast(int, pkg["pinRevision"])
    return 0


def main(
    argv: list[str] | None = None,
    *,
    call: Call | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Entry point for ``skulk engines``.

    Args:
        argv: Arguments after the ``engines`` subcommand, or ``None`` for
            ``sys.argv[1:]``.
        call: How to reach the node. Tests inject one; otherwise the node on
            this machine is called over HTTP.
        sleep_fn: Sleep function between operation polls (injected by tests).

    Returns:
        The process exit code.
    """
    arguments = _parser().parse_args(argv)
    reach = call if call is not None else _local_call(cast(int, arguments.api_port))
    command = cast(str, arguments.command)
    try:
        if command == "list":
            engines = _engines(reach)
            print(
                json.dumps(engines, indent=2)
                if cast(bool, arguments.json)
                else _render(engines)
            )
            return 0

        if command == "check":
            body: Json = {}
            node_opt = cast("str | None", arguments.node)
            if node_opt is not None:
                body["nodeId"] = node_opt
            if cast(bool, arguments.offline):
                body["offline"] = True
            refreshed = _ask(
                reach, "POST", "/v1/engines/refresh", body, _CHANGE_TIMEOUT_SECONDS
            )
            if isinstance(refreshed, dict) and not cast(bool, arguments.no_wait):
                ops = cast(list[object], cast(Json, refreshed).get("operations") or [])
                for raw_op in ops:
                    if isinstance(raw_op, dict):
                        final_op = _wait_operation(
                            reach, cast(Json, raw_op), sleep_fn=sleep_fn
                        )
                        if final_op.get("phase") in ("failed", "cancelled"):
                            raise EnginesCommandError(_format_operation(final_op))
            engines = _engines(reach)
            print(
                json.dumps(engines, indent=2)
                if cast(bool, arguments.json)
                else _render(engines)
            )
            return 0

        if command == "cancel":
            op_id = cast(str, arguments.operation_id)
            cancelled = _ask(
                reach,
                "DELETE",
                f"/v1/engines/operations/{op_id}",
                None,
                _READ_TIMEOUT_SECONDS,
            )
            if isinstance(cancelled, dict):
                print(_format_operation(cast(Json, cancelled)))
            else:
                print(f"Cancellation requested for {op_id}.")
            return 0

        engine_id = cast(str, arguments.engine_id)
        include_offered = command in ("install", "update", "pin", "unpin")
        node, lane = _target(
            reach,
            engine_id,
            cast("str | None", arguments.node),
            cast("str | None", arguments.lane),
            include_offered=include_offered,
        )

        if command in ("install", "update"):
            req_body: Json = {"nodeId": node, "lane": lane}
            build_opt = cast("str | None", arguments.build)
            if build_opt is not None:
                req_body["build"] = build_opt
            bundle_opt = cast("str | None", arguments.bundle_path)
            if bundle_opt is not None:
                req_body["bundlePath"] = bundle_opt
            if cast(bool, arguments.offline):
                req_body["offline"] = True
            op_id_opt = cast("str | None", arguments.operation_id)
            if op_id_opt is not None:
                req_body["operationId"] = op_id_opt
            if command == "update":
                expected_active = cast("str | None", arguments.expected_active)
                if expected_active is not None:
                    req_body["expectedActiveBuild"] = expected_active
                pin_action = cast("str | None", arguments.pin_action)
                if pin_action is not None:
                    req_body["pinAction"] = pin_action
                expected_pin_rev = cast("int | None", arguments.expected_pin_revision)
                if expected_pin_rev is not None:
                    req_body["expectedPinRevision"] = expected_pin_rev
            started = _ask(
                reach,
                "POST",
                f"/v1/engines/{engine_id}/{command}",
                req_body,
                _CHANGE_TIMEOUT_SECONDS,
            )
            if not isinstance(started, dict):
                raise EnginesCommandError("The node returned an unreadable operation response.")
            op = cast(Json, started)
            if cast(bool, arguments.wait):
                op = _wait_operation(reach, op, sleep_fn=sleep_fn)
            print(_format_operation(op))
            return 1 if op.get("phase") in ("failed", "cancelled") else 0

        if command == "pin":
            expected_rev = _resolve_expected_pin_revision(
                reach,
                engine_id,
                node,
                lane,
                cast("int | None", arguments.expected_revision),
            )
            pin_build = cast(str, arguments.build)
            pin_resp = _ask(
                reach,
                "PUT",
                f"/v1/engines/{engine_id}/pin",
                {
                    "nodeId": node,
                    "lane": lane,
                    "build": pin_build,
                    "expectedRevision": expected_rev,
                },
                _CHANGE_TIMEOUT_SECONDS,
            )
            pin_obj = cast(Json, pin_resp) if isinstance(pin_resp, dict) else {}
            print(
                f"Pinned {engine_id} ({lane}) on {node} to "
                f"{pin_obj.get('pinnedBuild', pin_build)} "
                f"(revision {pin_obj.get('revision', expected_rev + 1)})."
            )
            return 0

        if command == "unpin":
            expected_rev = _resolve_expected_pin_revision(
                reach,
                engine_id,
                node,
                lane,
                cast("int | None", arguments.expected_revision),
            )
            query = urlencode(
                {
                    "nodeId": node,
                    "lane": lane,
                    "expectedRevision": str(expected_rev),
                }
            )
            unpin_resp = _ask(
                reach,
                "DELETE",
                f"/v1/engines/{engine_id}/pin?{query}",
                None,
                _CHANGE_TIMEOUT_SECONDS,
            )
            unpin_obj = cast(Json, unpin_resp) if isinstance(unpin_resp, dict) else {}
            print(
                f"Unpinned {engine_id} ({lane}) on {node} "
                f"(revision {unpin_obj.get('revision', expected_rev + 1)})."
            )
            return 0

        body = {"nodeId": node, "lane": lane}
        build = cast("str | None", getattr(arguments, "build", None))
        if build is not None:
            body["build"] = build
        if command in ("activate", "rollback"):
            expected_active = cast("str | None", arguments.expected_active)
            if expected_active is not None:
                body["expectedActiveBuild"] = expected_active
            pin_action = cast("str | None", arguments.pin_action)
            if pin_action is not None:
                body["pinAction"] = pin_action
            expected_pin_rev = cast("int | None", arguments.expected_pin_revision)
            if expected_pin_rev is not None:
                body["expectedPinRevision"] = expected_pin_rev
        answer = _ask(
            reach,
            "POST",
            f"/v1/engines/{engine_id}/{command}",
            body,
            _CHANGE_TIMEOUT_SECONDS,
        )
    except EnginesCommandError as error:
        print(str(error), file=sys.stderr)
        return 1
    package = cast(Json, answer).get("package") if isinstance(answer, dict) else None
    if isinstance(package, dict):
        print(f"{engine_id} on {node}: {_describe(cast(Json, package))}")
    else:
        print(f"{engine_id} on {node}: the node no longer holds this package.")
    return 0
