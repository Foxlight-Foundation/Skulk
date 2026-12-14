"""Fixed system-service contracts and resumable owner-local setup without root."""

import json
import os
import plistlib
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import pytest
from pydantic import JsonValue, TypeAdapter

from skulk.extensions import service_bootstrap, service_registration, service_setup
from skulk.extensions.runtime_artifacts import QualifiedHost
from skulk.extensions.runtime_attachment import HostSettings
from skulk.extensions.runtime_files import (
    private_directory,
    read_private,
    write_private,
)
from skulk.extensions.service_registration import ServiceLayout
from skulk.extensions.service_setup import (
    ServiceConnection,
    ServiceReadinessPendingError,
    SetupOperation,
    setup_service,
)
from skulk.extensions.service_snapshot import ServiceSnapshot, activate_staged_runtime
from skulk.extensions.tests.test_service_snapshot import staged


def _started_on_the_selection(root: Path) -> dict[str, JsonValue]:
    """What a manager answers that the OS service started on the selected copy."""
    selected = TypeAdapter(dict[str, JsonValue]).validate_json(
        read_private(root / "core-runtime.json")
    )
    return {"installations": [], "runtime": selected}


posix_only = pytest.mark.skipif(
    sys.platform == "win32",
    reason="a launchd or systemd registration, which is POSIX by nature",
)

# A layout names its owner by number. Windows has no such numbers, and this
# file stands in for the registration there, so any nonroot pair serves.
_OWNER = (1001, 1001) if sys.platform == "win32" else (os.getuid(), os.getgid())


@posix_only
@pytest.mark.parametrize(
    ("state", "process_id", "stop_code", "accepted"),
    [
        ("inactive", 0, 5, True),
        ("failed", 0, 0, True),
        ("active", 12, 0, False),
        ("deactivating", 0, 5, False),
        ("inactive", 12, 0, False),
        ("inactive", 0, 1, False),
    ],
)
def test_systemd_stop_requires_confirmed_quiescence(
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    process_id: int,
    stop_code: int,
    accepted: bool,
) -> None:
    """An unloaded unit can be repaired only after confirming no active process."""
    layout = service_registration.ServiceLayout(
        "ubuntu-24.04-x86_64", 1001, 1001, "owner", "owners"
    )
    monkeypatch.setattr("skulk.extensions.service_registration.os.geteuid", lambda: 0)

    def existing(_layout: service_registration.ServiceLayout) -> bytes:
        return b"verified fixed unit"

    monkeypatch.setattr(
        "skulk.extensions.service_registration._existing",
        existing,
    )

    def run(
        arguments: tuple[str, ...], **_options: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert arguments[0] == "/usr/bin/systemctl"
        if arguments[1] == "stop":
            return subprocess.CompletedProcess(arguments, stop_code)
        assert arguments[1] == "show"
        return subprocess.CompletedProcess(
            arguments, 0, f"ActiveState={state}\nMainPID={process_id}\n".encode()
        )

    monkeypatch.setattr(service_registration.subprocess, "run", run)
    if accepted:
        service_registration.register(layout, "stop")
    else:
        with pytest.raises(ValueError):
            service_registration.register(layout, "stop")


@posix_only
@pytest.mark.parametrize("target", ["macos-arm64", "ubuntu-24.04-x86_64"])
def test_fixed_system_definitions_and_foreign_unit_refusal(
    tmp_path: Path,
    target: Literal["macos-arm64", "ubuntu-24.04-x86_64"],
) -> None:
    """Only a nonroot system job with the exact bootstrap contract can be replaced."""
    layout = ServiceLayout(target, 1001, 1001, "owner", "owners")
    python = Path("/opt/python with space/$cash%percent/bin/python")
    definition = layout.definition(python)
    layout.verify_existing(definition)
    assert "LaunchAgents" not in str(layout.unit) and "/user/" not in str(layout.unit)
    if target == "macos-arm64":
        payload = cast(dict[str, object], plistlib.loads(definition))
        assert payload["UserName"] == "owner"
        assert payload["ProgramArguments"] == [
            str(python),
            "-I",
            "-S",
            "-B",
            str(layout.root / "service-bootstrap.py"),
            "--root",
            str(layout.root),
        ]
        assert payload["RunAtLoad"] is True and payload["KeepAlive"] is True
        assert payload["ProcessType"] == "Interactive"
        payload["UserName"] = "root"
        altered = plistlib.dumps(payload, sort_keys=True)
        if sys.platform == "darwin":
            path = tmp_path / "service.plist"
            path.write_bytes(definition)
            check = subprocess.run(
                ["/usr/bin/plutil", "-lint", str(path)], capture_output=True, timeout=10
            )
            assert check.returncode == 0
    else:
        assert (
            b"User=1001\n" in definition
            and b"WantedBy=multi-user.target\n" in definition
        )
        assert b"$$cash%%percent" in definition
        assert b"KillMode=mixed\n" in definition
        assert b"WorkingDirectory=/var/lib/skulk-plugin-services/1001\n" in definition
        previous = definition.replace(
            b"WorkingDirectory=/var/lib/skulk-plugin-services/1001\n",
            b'WorkingDirectory="/var/lib/skulk-plugin-services/1001"\n',
        )
        layout.verify_existing(previous)
        with pytest.raises(ValueError):
            layout.verify_existing(previous.replace(b"User=1001", b"User=0"))
        assert (
            b"PrivateTmp=true" not in definition
        )  # API and manager share their local sockets.
        altered = definition.replace(b"User=1001", b"User=0")
    with pytest.raises(ValueError):
        layout.verify_existing(altered)
    with pytest.raises(ValueError):
        layout.verify_existing(b"")
    with pytest.raises(ValueError):
        ServiceLayout(target, 0, 0, "root", "root")


@posix_only
def test_registration_helper_is_standalone_and_refuses_unprivileged_mutation(
    tmp_path: Path,
) -> None:
    """The elevated entrypoint uses no package/site initialization and requires root."""
    marker = tmp_path / "site-executed"
    (tmp_path / "sitecustomize.py").write_text(
        f"from pathlib import Path; Path({str(marker)!r}).touch()"
    )
    helper = str(Path(service_registration.__file__))
    command = [str(Path(sys.executable).resolve()), "-I", "-S", "-B", helper]
    environment = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [*command, "--help"], capture_output=True, env=environment, timeout=10
    )
    assert result.returncode == 0 and b"--uid" in result.stdout
    refused = subprocess.run(
        [*command, "prepare", "--uid", str(os.getuid())],
        capture_output=True,
        env=environment,
        timeout=10,
    )
    assert refused.returncode == 1 and b"registration failed" in refused.stderr
    assert not marker.exists()


@pytest.mark.parametrize("failure", ["registration", "readiness"])
async def test_setup_resumes_same_snapshot_and_preserves_latest_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Literal["registration", "readiness"],
) -> None:
    """Registration or readiness failure preserves staging and avoids healthy restarts."""
    root, config, unit = (
        tmp_path / "service",
        tmp_path / "config",
        tmp_path / "system.service",
    )
    config.mkdir(mode=0o755)
    layout = ServiceLayout("macos-arm64", *_OWNER, "owner", "owners")
    base = service_bootstrap.current_base()

    def service_root(self: ServiceLayout) -> Path:
        return root

    def service_unit(self: ServiceLayout) -> Path:
        return unit

    def fixture_layout(scope: str) -> ServiceLayout:
        # This test drives the system-service path whatever scope is asked.
        return layout

    monkeypatch.setattr(ServiceLayout, "root", property(service_root))
    monkeypatch.setattr(ServiceLayout, "unit", property(service_unit))
    monkeypatch.setattr("skulk.extensions.service_setup.owner_layout", fixture_layout)
    monkeypatch.setattr(
        "skulk.extensions.service_setup.service_source_identity", lambda: "c" * 64
    )
    monkeypatch.setattr("skulk.extensions.service_setup.SKULK_CONFIG_HOME", config)
    monkeypatch.setattr(
        "skulk.extensions.service_setup.measure_host",
        lambda: QualifiedHost("macos-arm64", "3.13.13", "1.5.2", "b" * 64),
    )
    stages = 0
    actions: list[str] = []
    fail = True

    async def stage(path: Path) -> ServiceSnapshot:
        nonlocal stages
        stages += 1
        snapshot = staged(path)
        # A live API may renew its transport while the new core copy is prepared.
        write_private(
            root / "host.json",
            HostSettings(transport_node_id="latest-live-transport")
            .model_dump_json()
            .encode(),
        )
        return snapshot

    async def elevate(actual: ServiceLayout, action: str) -> None:
        assert actual is layout
        actions.append(action)
        if action == "prepare":
            private_directory(root)
        if action == "install":
            if fail and failure == "registration":
                raise ValueError("synthetic OS registration failure")
            unit.write_bytes(layout.definition(base))

    async def inventory(path: Path) -> dict[str, JsonValue] | None:
        if not unit.exists() or fail:
            return None
        return _started_on_the_selection(path)

    def registered_copy(
        actual: ServiceLayout, snapshot: ServiceSnapshot, base: Path
    ) -> bool:
        # Only the root-owned unit check is substituted; stage/select still verify
        # the real runtime copy. A registered service must match the fixed unit.
        return unit.exists() and unit.read_bytes() == layout.definition(base)

    monkeypatch.setattr("skulk.extensions.service_setup.stage_service_runtime", stage)
    monkeypatch.setattr("skulk.extensions.service_setup._elevate", elevate)
    monkeypatch.setattr("skulk.extensions.service_setup._inventory", inventory)
    monkeypatch.setattr(service_setup, "_READINESS_WAIT_SECONDS", 0.0)
    monkeypatch.setattr(service_setup, "_ready_installation", registered_copy)
    if sys.platform == "win32":
        # Nothing reads as registered on Windows until its registration is
        # built, so the unit this test writes stands in there too.
        def registered(
            actual: ServiceLayout, interpreter: Path, *, protected: bool = False
        ) -> bool:
            del protected
            return unit.exists() and unit.read_bytes() == actual.definition(interpreter)

        monkeypatch.setattr(service_setup, "registered_for", registered)
    expected_error = ValueError if failure == "registration" else ServiceReadinessPendingError
    with pytest.raises(expected_error):
        await setup_service()
    interrupted = SetupOperation.model_validate_json(read_private(root / "setup.json"))
    assert interrupted.phase == ("selected" if failure == "registration" else "registered")
    settings = HostSettings.model_validate_json(read_private(root / "host.json"))
    assert settings.transport_node_id == "latest-live-transport"
    connection = ServiceConnection.model_validate_json(
        read_private(config / "managed-service/connection.json")
    )
    assert settings.profile_id == connection.profile_id == interrupted.profile_id
    if sys.platform != "win32":
        assert config.stat().st_mode & 0o777 == 0o755
        assert (config / "managed-service").stat().st_mode & 0o777 == 0o700
    fail = False
    completed = await setup_service()
    assert completed.phase == "ready"
    assert completed.operation_id == interrupted.operation_id
    assert completed.snapshot == interrupted.snapshot and stages == 1
    expected_actions = ["prepare", "stop", "install"]
    if failure == "registration":
        expected_actions += ["prepare", "stop", "install"]
    assert actions == expected_actions
    assert read_private(root / "host.json") == settings.model_dump_json().encode()

    assert await setup_service() == completed
    assert actions == expected_actions
    # Management availability alone cannot bless a tampered registration.
    unit.write_bytes(b"foreign service")
    fail = True
    with pytest.raises(expected_error):
        await setup_service()
    assert actions == [*expected_actions, "prepare", "stop", "install"]
    unit.write_bytes(layout.definition(base))
    fail = False
    assert await setup_service() == completed
    monkeypatch.setattr(
        "skulk.extensions.service_setup.SKULK_CONFIG_HOME", tmp_path / "other-profile"
    )
    with pytest.raises(ValueError, match="another Skulk configuration"):
        await setup_service()

    # A different Python/dependency environment requests a new setup generation,
    # retaining the prior completed operation and the same logical profile.
    monkeypatch.setattr("skulk.extensions.service_setup.SKULK_CONFIG_HOME", config)
    monkeypatch.setattr(
        "skulk.extensions.service_setup.service_source_identity", lambda: "d" * 64
    )

    async def new_source(path: Path) -> ServiceSnapshot:
        raise ValueError("new source requires fresh staging")

    monkeypatch.setattr(
        "skulk.extensions.service_setup.stage_service_runtime", new_source
    )
    with pytest.raises(ValueError, match="fresh staging"):
        await setup_service()
    next_operation = SetupOperation.model_validate_json(
        read_private(root / "setup.json")
    )
    assert next_operation.operation_id != completed.operation_id
    assert next_operation.profile_id == completed.profile_id
    assert next_operation.phase == "preparing"
    retained = SetupOperation.model_validate_json(
        read_private(root / "setup-operations" / (completed.operation_id + ".json"))
    )
    assert retained == completed

    # A broken preparation must not require the owner to reinstall the broken
    # build merely to finish it before applying a correction.
    monkeypatch.setattr(
        "skulk.extensions.service_setup.service_source_identity", lambda: "e" * 64
    )
    actions_before = list(actions)
    with pytest.raises(ValueError, match="fresh staging"):
        await setup_service()
    repaired = SetupOperation.model_validate_json(read_private(root / "setup.json"))
    assert repaired.operation_id != next_operation.operation_id
    assert repaired.profile_id == completed.profile_id
    assert repaired.phase == "preparing"
    assert actions == [*actions_before, "prepare"]
    assert (
        SetupOperation.model_validate_json(
            read_private(
                root / "setup-operations" / (next_operation.operation_id + ".json")
            )
        )
        == next_operation
    )


class _Service:
    """A stand-in registration and manager around a real root, selection and seal.

    What stands in: the OS registration (a file), staging (a minimal real
    environment, sealed), the host measurement, and the manager's two answers
    setup asks for. ``answer`` is what the manager says to an inventory
    request; None is a manager that does not answer.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.root = tmp_path / "service"
        self.unit = tmp_path / "system.service"
        self.build = "b" * 64
        self.actions: list[str] = []
        self.stages = 0
        self.asked = 0
        self.answer: Callable[[], dict[str, JsonValue] | None] = lambda: None
        self.after_reload: Callable[[], dict[str, JsonValue] | None] | None = None
        config = tmp_path / "config"
        config.mkdir(mode=0o755)
        layout = ServiceLayout("macos-arm64", *_OWNER, "owner", "owners")
        base = service_bootstrap.current_base()
        root, unit = self.root, self.unit

        def service_root(_layout: ServiceLayout) -> Path:
            return root

        def service_unit(_layout: ServiceLayout) -> Path:
            return unit

        def fixture_layout(scope: str) -> ServiceLayout:
            return layout

        async def stage(path: Path) -> ServiceSnapshot:
            self.stages += 1
            return staged(path, name=self.build[0] * 32, build=self.build)

        async def elevate(actual: ServiceLayout, action: str) -> None:
            self.actions.append(action)
            if action == "prepare":
                private_directory(root)
            if action == "install":
                unit.write_bytes(layout.definition(base))

        def registered_copy(
            actual: ServiceLayout, snapshot: ServiceSnapshot, interpreter: Path
        ) -> bool:
            return unit.exists() and unit.read_bytes() == layout.definition(interpreter)

        def registered(
            actual: ServiceLayout, interpreter: Path, *, protected: bool = False
        ) -> bool:
            del protected
            return unit.exists() and unit.read_bytes() == actual.definition(interpreter)

        async def inventory(path: Path) -> dict[str, JsonValue] | None:
            self.asked += 1
            return self.answer()

        async def reload(
            path: Path, request: service_setup.ManagerRequest
        ) -> dict[str, JsonValue]:
            # What the real manager does: select the staged copy and answer.
            assert isinstance(request, service_setup.ReloadRuntimeRequest)
            activate_staged_runtime(
                path,
                ServiceSnapshot.model_validate_json(
                    read_private(
                        path / "core-runtimes" / request.generation / "staged.json"
                    )
                ),
            )
            if self.after_reload is not None:
                self.answer = self.after_reload
            return {"result": {"generation": request.generation, "restarting": True}}

        monkeypatch.setattr(ServiceLayout, "root", property(service_root))
        monkeypatch.setattr(ServiceLayout, "unit", property(service_unit))
        monkeypatch.setattr(service_setup, "owner_layout", fixture_layout)
        monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", config)
        monkeypatch.setattr(
            service_setup,
            "measure_host",
            lambda: QualifiedHost("macos-arm64", "3.13.13", "1.5.2", self.build),
        )
        monkeypatch.setattr(
            service_setup, "service_source_identity", lambda: self.build
        )
        monkeypatch.setattr(service_setup, "stage_service_runtime", stage)
        monkeypatch.setattr(service_setup, "_elevate", elevate)
        monkeypatch.setattr(service_setup, "_ready_installation", registered_copy)
        monkeypatch.setattr(service_setup, "registered_for", registered)
        monkeypatch.setattr(service_setup, "_inventory", inventory)
        monkeypatch.setattr(service_setup, "manager_request", reload)

    def started_on_the_selection(self) -> dict[str, JsonValue]:
        """The manager the OS service started on whatever is selected now."""
        return _started_on_the_selection(self.root)

    def operation(self) -> SetupOperation:
        return SetupOperation.model_validate_json(
            read_private(self.root / "setup.json")
        )


def _nameless() -> dict[str, JsonValue]:
    """A manager from before managers said which copy they run."""
    return {"installations": [], "reload_runtime": True}


async def test_a_first_setup_is_ready_only_when_its_own_manager_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A manager that answers without naming this copy is not this service."""
    service = _Service(monkeypatch, tmp_path)
    monkeypatch.setattr(service_setup, "_READINESS_WAIT_SECONDS", 0.6)
    service.answer = _nameless
    with pytest.raises(ServiceReadinessPendingError):
        await setup_service()
    assert service.operation().phase == "registered"
    assert service.actions == ["prepare", "stop", "install"]
    # Asked again while that manager still answers, setup waits again. The
    # registration is sound, so it is not made again to hurry things.
    with pytest.raises(ServiceReadinessPendingError):
        await setup_service()
    assert service.operation().phase == "registered"
    assert service.actions == ["prepare", "stop", "install"] and service.stages == 1

    service.answer = service.started_on_the_selection
    completed = await setup_service()
    assert completed.phase == "ready"
    assert completed.operation_id == service.operation().operation_id
    # Nothing was registered again to get there, and nothing staged again.
    assert service.actions == ["prepare", "stop", "install"] and service.stages == 1
    # The same copy, still served by its own manager: nothing to do.
    assert await setup_service() == completed
    assert service.actions == ["prepare", "stop", "install"] and service.stages == 1


@pytest.mark.parametrize("answering", ["predecessor", "manifest", "nameless", "nobody"])
async def test_a_refresh_is_ready_only_when_the_successor_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answering: str
) -> None:
    """Selecting the successor is not the successor serving.

    After a reload the manager that answers may be the old one, which goes
    on answering for a moment with its successor already selected; or one
    that names another copy; or one that names none; or nobody yet. In none
    of these is the refresh done, and in all of them it stays pending with
    the registration untouched, and completes when the successor answers.
    """
    service = _Service(monkeypatch, tmp_path)
    service.answer = service.started_on_the_selection
    first = await setup_service()
    assert first.phase == "ready" and first.snapshot is not None
    predecessor = service.started_on_the_selection()
    registered_once = ["prepare", "stop", "install"]
    assert service.actions == registered_once

    # The old manager keeps answering as itself until the reload is asked for.
    def as_predecessor() -> dict[str, JsonValue]:
        return predecessor

    def as_another_copy() -> dict[str, JsonValue]:
        return {
            "installations": [],
            "runtime": {"generation": "c" * 32, "manifest_sha256": "0" * 64},
        }

    def nobody() -> dict[str, JsonValue] | None:
        return None

    answers: dict[str, Callable[[], dict[str, JsonValue] | None]] = {
        "predecessor": as_predecessor,
        "manifest": as_another_copy,
        "nameless": _nameless,
        "nobody": nobody,
    }
    service.answer = as_predecessor
    service.after_reload = answers[answering]
    service.build = "c" * 64
    monkeypatch.setattr(service_setup, "_READINESS_WAIT_SECONDS", 1.2)
    asked = service.asked
    with pytest.raises(ServiceReadinessPendingError):
        await setup_service()
    # It went on asking for as long as it waited, and took no answer.
    assert service.asked - asked >= 3
    pending = service.operation()
    assert pending.phase == "registered" and pending.snapshot is not None
    assert pending.snapshot.generation == "c" * 32
    assert pending.operation_id != first.operation_id
    assert service.started_on_the_selection()["runtime"] == {
        "generation": pending.snapshot.generation,
        "manifest_sha256": pending.snapshot.manifest_sha256,
    }
    assert service.actions == registered_once and service.stages == 2

    if answering != "nobody":
        # Asked again while the wrong manager still answers, setup waits
        # again: it stops nothing, installs nothing and stages nothing. (With
        # nobody answering at all, a sound registration is repaired, as it
        # was before managers said which copy they run.)
        asked = service.asked
        with pytest.raises(ServiceReadinessPendingError):
            await setup_service()
        assert service.asked - asked >= 3
        assert service.operation() == pending
        assert service.actions == registered_once and service.stages == 2

    # The successor comes up on the selection and says so.
    service.answer = service.started_on_the_selection
    completed = await setup_service()
    assert completed.phase == "ready"
    assert completed.operation_id == pending.operation_id
    assert completed.snapshot == pending.snapshot
    assert service.actions == registered_once and service.stages == 2


def test_pending_readiness_cli_identifies_retained_operation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Late readiness reports registration and a safe recovery action, not reinstall."""
    identifier = "a" * 32

    async def pending() -> SetupOperation:
        raise ServiceReadinessPendingError(identifier)

    monkeypatch.setattr(service_setup, "setup_service", pending)
    monkeypatch.setattr(sys, "argv", ["skulk-plugin-service", "setup"])
    with pytest.raises(SystemExit, match="1"):
        service_setup.main()
    output = capsys.readouterr()
    assert json.loads(output.out) == {
        "operation_id": identifier,
        "phase": "registered",
        "error_code": "service_readiness_pending",
    }
    assert "skulk-plugin-service status" in output.err
    assert "without restarting" in output.err
    assert "command incomplete" not in output.err


def test_the_catalog_command_reads_either_reply_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The terminal's catalog read prints the review from either reply shape."""
    from pydantic import JsonValue

    from skulk.extensions.runtime_attachment import ServiceConnection
    from skulk.extensions.runtime_manager import CatalogRequest

    config = tmp_path / "config"
    write_private(
        config / "managed-service" / "connection.json",
        ServiceConnection(manager_root=str(tmp_path / "manager"), profile_id="a" * 32)
        .model_dump_json()
        .encode(),
    )
    sent: list[object] = []
    review: dict[str, JsonValue] = {
        "publisher": "fixture",
        "revision": 1,
        "created_at": 1,
        "expires_at": 2,
        "catalog_sha256": "c" * 64,
        "entries": [],
    }
    replies: list[dict[str, JsonValue]] = [
        {"review": review, "store_trust_deferred": []},
        # A manager still running the previous build answers with the bare
        # review while a Skulk update reloads it.
        review,
    ]

    async def request(root: Path, sent_request: object) -> dict[str, JsonValue]:
        del root
        sent.append(sent_request)
        return {"result": replies.pop(0)}

    monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", config)
    monkeypatch.setattr(service_setup, "manager_request", request)
    monkeypatch.setattr(sys, "argv", ["skulk-plugin-service", "catalog"])
    for _ in range(2):
        service_setup.main()
        assert json.loads(capsys.readouterr().out) == review
    assert sent == [CatalogRequest(action="read_catalog")] * 2


@posix_only
@pytest.mark.parametrize("target", ["macos-arm64", "ubuntu-24.04-x86_64"])
def test_system_uninstall_stops_disables_and_unlinks_verified_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: Literal["macos-arm64", "ubuntu-24.04-x86_64"],
) -> None:
    unit = tmp_path / (
        "foundation.foxlight.skulk.plugins.u1001.plist"
        if target == "macos-arm64"
        else "foundation.foxlight.skulk.plugins.u1001.service"
    )
    layout = ServiceLayout(target, 1001, 1001, "owner", "owners")
    unit.write_bytes(layout.definition(Path("/opt/python/bin/python")))
    unit.chmod(0o644)

    def service_unit(_self: ServiceLayout) -> Path:
        return unit

    def open_parent(path: Path) -> int:
        return os.open(path, os.O_RDONLY | os.O_DIRECTORY)

    commands: list[tuple[str, ...]] = []

    def run(
        arguments: tuple[str, ...], **_options: object
    ) -> subprocess.CompletedProcess[bytes]:
        commands.append(tuple(arguments))
        output = b"ActiveState=inactive\nMainPID=0\n" if "show" in arguments else b""
        return subprocess.CompletedProcess(arguments, 0, output, b"")

    def existing(_layout: ServiceLayout) -> bytes | None:
        if not unit.exists():
            return None
        content = unit.read_bytes()
        layout.verify_existing(content)
        return content

    monkeypatch.setattr(ServiceLayout, "unit", property(service_unit))
    monkeypatch.setattr(service_registration.os, "geteuid", lambda: 0)
    monkeypatch.setattr(service_registration, "_directory", open_parent)
    monkeypatch.setattr(service_registration, "_existing", existing)
    monkeypatch.setattr(service_registration.subprocess, "run", run)

    service_registration.register(layout, "uninstall")
    assert not unit.exists()
    if target == "macos-arm64":
        assert commands == [
            ("/bin/launchctl", "bootout", f"system/{layout.label}"),
            ("/bin/launchctl", "disable", f"system/{layout.label}"),
        ]
    else:
        assert commands[0] == ("/usr/bin/systemctl", "stop", unit.name)
        assert commands[1][:2] == ("/usr/bin/systemctl", "show")
        assert commands[2:] == [
            ("/usr/bin/systemctl", "disable", unit.name),
            ("/usr/bin/systemctl", "daemon-reload"),
        ]

    commands.clear()
    service_registration.register(layout, "uninstall")
    assert commands == []


def test_main_remove_prints_json_and_actionable_refusal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scopes: list[str | None] = []

    async def succeed(
        scope: Literal["system", "user"] | None = None,
    ) -> dict[str, str | bool]:
        scopes.append(scope)
        return {"removed": True, "scope": scope or "user"}

    monkeypatch.setattr(service_setup, "remove_service", succeed)
    monkeypatch.setattr(sys, "argv", ["skulk-plugin-service", "remove"])
    service_setup.main()
    assert json.loads(capsys.readouterr().out) == {"removed": True, "scope": "user"}

    monkeypatch.setattr(sys, "argv", ["skulk-plugin-service", "remove", "--system"])
    service_setup.main()
    assert json.loads(capsys.readouterr().out) == {"removed": True, "scope": "system"}
    assert scopes == [None, "system"]

    async def refuse(
        _scope: Literal["system", "user"] | None = None,
    ) -> dict[str, str | bool]:
        raise service_setup.ServiceRemovalRefusedError(
            "stop Skulk before removing the plugin service"
        )

    monkeypatch.setattr(service_setup, "remove_service", refuse)
    monkeypatch.setattr(sys, "argv", ["skulk-plugin-service", "remove"])
    with pytest.raises(SystemExit) as exited:
        service_setup.main()
    assert exited.value.code == 1
    assert "stop Skulk before removing the plugin service" in capsys.readouterr().err
