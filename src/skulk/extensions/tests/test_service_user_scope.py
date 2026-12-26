"""Per-user plugin manager services the node sets up without elevation."""

import asyncio
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal, cast

import httpx
import pytest
from fastapi import FastAPI
from pydantic import JsonValue

from skulk.api.plugins import create_plugins_router
from skulk.extensions import (
    LoadedExtensions,
    service_autosetup,
    service_registration,
    service_setup,
)
from skulk.extensions.managed_services import (
    ManagedServices,
    RuntimeUpdate,
    RuntimeUpdateFailure,
)
from skulk.extensions.runtime_files import private_directory, write_private
from skulk.extensions.service_autosetup import ServiceSetupRunner
from skulk.extensions.service_registration import ServiceLayout, register_user
from skulk.extensions.service_setup import ServiceConnection, SetupOperation

posix_only = pytest.mark.skipif(
    sys.platform == "win32",
    reason="a launchd or systemd registration, which is POSIX by nature",
)

# A layout names its owner by number. Windows has no such numbers, and these
# tests stand in for the registration there, so any nonroot pair serves.
_OWNER = (1001, 1001) if sys.platform == "win32" else (os.getuid(), os.getgid())


def _user_layout(tmp_path: Path, platform: str) -> ServiceLayout:
    return ServiceLayout(
        platform,
        *_OWNER,
        "owner",
        "owners",
        "user",
        tmp_path / "state",
        tmp_path / "units",
    )


@pytest.mark.parametrize("platform", ["macos-arm64", "linux-glibc-x86_64"])
def test_user_scope_lives_in_the_owners_directories(
    tmp_path: Path, platform: str
) -> None:
    layout = _user_layout(tmp_path, platform)

    assert layout.root == tmp_path / "state" / "plugin-service"
    assert layout.label == "foundation.foxlight.skulk.plugins"
    suffix = ".plist" if platform.startswith("macos") else ".service"
    assert layout.unit == tmp_path / "units" / (
        "foundation.foxlight.skulk.plugins" + suffix
    )


def test_user_scope_requires_absolute_owner_directories() -> None:
    with pytest.raises(ValueError, match="absolute owner directories"):
        ServiceLayout("macos-arm64", 501, 20, "owner", "owners", "user")
    with pytest.raises(ValueError, match="absolute owner directories"):
        ServiceLayout(
            "macos-arm64", 501, 20, "owner", "owners", "user", Path("state"), Path("/u")
        )


@posix_only
def test_user_agent_runs_as_its_owner_without_naming_one(tmp_path: Path) -> None:
    layout = _user_layout(tmp_path, "macos-arm64")
    python = Path("/opt/python/bin/python3.13")

    agent = cast(dict[str, object], plistlib.loads(layout.definition(python)))

    assert "UserName" not in agent and "GroupName" not in agent
    assert cast(list[str], agent["ProgramArguments"])[0] == str(python)
    assert agent["WorkingDirectory"] == str(layout.root)
    assert agent["KeepAlive"] is True and agent["RunAtLoad"] is True
    assert agent["ProcessType"] == "Interactive"
    layout.verify_existing(layout.definition(python))


@posix_only
def test_user_unit_starts_with_the_user_manager(tmp_path: Path) -> None:
    layout = _user_layout(tmp_path, "linux-glibc-x86_64")
    unit = layout.definition(Path("/opt/python/bin/python3.13")).decode()

    assert "User=" not in unit and "Group=" not in unit
    assert "WantedBy=default.target" in unit
    assert "multi-user.target" not in unit
    assert unit.startswith('# skulk-plugin-service-v1 "/opt/python/bin/python3.13"\n')
    layout.verify_existing(unit.encode())


@posix_only
@pytest.mark.parametrize("scope", ["user", "system"])
@pytest.mark.parametrize(
    "alteration", ["none", "account", "directory", "scheduling", "environment"]
)
def test_macos_scheduling_upgrade_accepts_only_the_exact_previous_unit(
    tmp_path: Path,
    scope: Literal["user", "system"],
    alteration: Literal["none", "account", "directory", "scheduling", "environment"],
) -> None:
    """Migrate our old scheduling policy without adopting unrelated OS definitions."""
    layout = (
        _user_layout(tmp_path, "macos-arm64")
        if scope == "user"
        else ServiceLayout("macos-arm64", *_OWNER, "owner", "owners")
    )
    payload = cast(
        dict[str, object],
        plistlib.loads(layout.definition(Path("/opt/python/bin/python3.13"))),
    )
    payload["ProcessType"] = "Background"
    if alteration == "none":
        layout.verify_existing(plistlib.dumps(payload, sort_keys=True))
        return
    if alteration == "account":
        payload["UserName"] = "root"
    elif alteration == "directory":
        payload["WorkingDirectory"] = str(tmp_path / "unrelated")
    elif alteration == "scheduling":
        payload["ProcessType"] = "Standard"
    elif alteration == "environment":
        payload["EnvironmentVariables"] = {"INJECTED": "1"}
    with pytest.raises(ValueError, match="differs from fixed contract"):
        layout.verify_existing(plistlib.dumps(payload, sort_keys=True))


@posix_only
def test_local_user_layout_honors_xdg_on_linux(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        service_registration, "service_platform", lambda: "linux-glibc-x86_64"
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))

    layout = service_registration.local_layout(os.getuid(), "user")

    assert layout.root == tmp_path / "xdg-state" / "skulk" / "plugin-service"
    assert layout.unit.parent == tmp_path / "xdg-config" / "systemd" / "user"

    # A relative XDG value is not a base directory; the default applies.
    monkeypatch.setenv("XDG_STATE_HOME", "relative")
    fallback = service_registration.local_layout(os.getuid(), "user")
    assert fallback.root.parts[-4:] == (".local", "state", "skulk", "plugin-service")


@posix_only
def test_prepare_creates_a_private_root_and_refuses_a_shared_one(
    tmp_path: Path,
) -> None:
    layout = _user_layout(tmp_path, "macos-arm64")

    register_user(layout, "prepare")

    info = layout.root.stat()
    assert info.st_mode & 0o777 == 0o700 and info.st_uid == os.getuid()
    layout.root.chmod(0o750)
    with pytest.raises(ValueError, match="ownership differs"):
        register_user(layout, "prepare")


@posix_only
def test_user_registration_refuses_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(service_registration.os, "geteuid", lambda: 0)
    with pytest.raises(ValueError, match="as its owner"):
        register_user(_user_layout(tmp_path, "macos-arm64"), "prepare")


def _record_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, ...]]:
    commands: list[tuple[str, ...]] = []

    def run(
        arguments: tuple[str, ...], **_: object
    ) -> subprocess.CompletedProcess[bytes]:
        commands.append(tuple(arguments))
        output = b"ActiveState=inactive\nMainPID=0\n" if "show" in arguments else b""
        return subprocess.CompletedProcess(arguments, 0, output, b"")

    monkeypatch.setattr(service_registration.subprocess, "run", run)
    return commands


@posix_only
@pytest.mark.parametrize("platform", ["macos-arm64", "linux-glibc-x86_64"])
def test_install_and_stop_use_the_owners_service_manager(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str
) -> None:
    layout = _user_layout(tmp_path, platform)
    commands = _record_commands(monkeypatch)

    register_user(layout, "install")

    content = layout.unit.read_bytes()
    layout.verify_existing(content)
    assert layout.unit.stat().st_mode & 0o777 == 0o644
    uid = os.getuid()
    if platform.startswith("macos"):
        assert commands == [
            ("/bin/launchctl", "enable", f"gui/{uid}/{layout.label}"),
            ("/bin/launchctl", "bootstrap", f"gui/{uid}", str(layout.unit)),
        ]
    else:
        assert commands == [
            ("/usr/bin/systemctl", "--user", "daemon-reload"),
            ("/usr/bin/systemctl", "--user", "enable", "--now", layout.unit.name),
        ]

    commands.clear()
    register_user(layout, "stop")
    if platform.startswith("macos"):
        assert commands == [("/bin/launchctl", "bootout", f"gui/{uid}/{layout.label}")]
    else:
        assert commands[0] == ("/usr/bin/systemctl", "--user", "stop", layout.unit.name)
        assert commands[1][:3] == ("/usr/bin/systemctl", "--user", "show")

    commands.clear()
    register_user(layout, "uninstall")
    assert not layout.unit.exists()
    if platform.startswith("macos"):
        assert commands == [
            ("/bin/launchctl", "bootout", f"gui/{uid}/{layout.label}"),
            ("/bin/launchctl", "disable", f"gui/{uid}/{layout.label}"),
        ]
    else:
        assert commands[0] == ("/usr/bin/systemctl", "--user", "stop", layout.unit.name)
        assert commands[1][:3] == ("/usr/bin/systemctl", "--user", "show")
        assert commands[2:] == [
            ("/usr/bin/systemctl", "--user", "disable", layout.unit.name),
            ("/usr/bin/systemctl", "--user", "daemon-reload"),
        ]

    # Uninstalling again when no unit exists is a no-op.
    commands.clear()
    register_user(layout, "uninstall")
    assert commands == []


@posix_only
def test_stop_without_a_definition_does_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands = _record_commands(monkeypatch)
    register_user(_user_layout(tmp_path, "macos-arm64"), "stop")
    assert commands == []


@posix_only
def test_a_foreign_definition_under_the_reserved_name_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    layout = _user_layout(tmp_path, "linux-glibc-x86_64")
    layout.unit.parent.mkdir(parents=True)
    layout.unit.write_text("[Service]\nExecStart=/bin/true\n")
    commands = _record_commands(monkeypatch)

    with pytest.raises(ValueError):
        register_user(layout, "install")
    assert commands == []


@posix_only
def test_the_registered_definition_is_read_as_itself(tmp_path: Path) -> None:
    """Exactly the definition that starts this interpreter, and never a link to one."""
    layout = _user_layout(tmp_path, "macos-arm64")
    python = Path("/opt/python/bin/python3.13")
    registered_for = service_registration.registered_for

    assert not registered_for(layout, python)
    layout.unit.parent.mkdir(parents=True)
    layout.unit.write_bytes(layout.definition(python))
    layout.unit.chmod(0o644)
    assert registered_for(layout, python)
    assert registered_for(layout, python, protected=True)
    assert not registered_for(layout, Path("/opt/other/bin/python3.13"))

    # Readable and exact, but another account may rewrite it.
    layout.unit.chmod(0o664)
    assert registered_for(layout, python)
    assert not registered_for(layout, python, protected=True)

    exact = tmp_path / "exact"
    exact.write_bytes(layout.definition(python))
    layout.unit.unlink()
    layout.unit.symlink_to(exact)
    assert not registered_for(layout, python)


@posix_only
def test_the_owners_layout_is_this_accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_registration, "service_platform", lambda: "macos-arm64")

    assert service_registration.owner_layout("user") == (
        service_registration.local_layout(os.getuid(), "user")
    )


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows registration")
async def test_a_windows_node_that_was_never_set_up_reads_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Windows host has a name, so its plugin service can be set up.

    ``absent`` is what lets the Plugins page start local setup. Nothing is
    started here, and nothing is asked of Task Scheduler: the status of a
    node that was never connected needs neither.
    """
    assert sys.platform == "win32"
    from skulk.extensions import _service_registration_windows as windows

    monkeypatch.setattr(windows, "local_data_directory", lambda: str(tmp_path))
    assert (
        service_registration.owner_layout("user").root == tmp_path / "Skulk" / "plugins"
    )
    with pytest.raises(ValueError, match="whole machine"):
        service_registration.owner_layout("system")
    # A launchd or systemd definition is no service of this system's.
    layout = _user_layout(tmp_path, "macos-arm64")
    assert not service_registration.registered_for(layout, Path(sys.executable))

    _connect(monkeypatch, tmp_path, None)
    status = await ServiceSetupRunner().status()
    assert status.state == "absent"
    assert status.error is None
    assert not (tmp_path / "Skulk").exists()


@pytest.mark.parametrize("authority", ["root", "borrowed"])
async def test_setup_refuses_an_account_that_is_not_the_plain_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, authority: str
) -> None:
    """Root, an administrator or SYSTEM, or a lent identity: before anything is read."""
    _connect(monkeypatch, tmp_path, None)

    def unreachable(_scope: str) -> ServiceLayout:
        raise AssertionError("setup went on with an account it refuses")

    monkeypatch.setattr(service_setup, "owner_layout", unreachable)
    monkeypatch.setattr(
        service_setup, "has_root_authority", lambda: authority == "root"
    )
    monkeypatch.setattr(
        service_setup, "has_borrowed_identity", lambda: authority == "borrowed"
    )

    with pytest.raises(ValueError, match="existing Skulk owner"):
        await service_setup.setup_service("user")


@pytest.mark.parametrize("connected", [False, True])
async def test_a_host_that_cannot_register_reads_as_unsupported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, connected: bool
) -> None:
    """In words, and from the start: not as a service that is merely absent.

    A host that was never set up has no connection. Were it to read as
    absent, the Plugins page would start a setup that can only fail and then
    offer to retry it.
    """
    _connect(monkeypatch, tmp_path, tmp_path / "manager" if connected else None)

    def refuse(_scope: str) -> ServiceLayout:
        raise ValueError("plugin services are qualified on macOS and Linux only")

    async def setup(_scope: str | None, _report: object) -> SetupOperation:
        raise AssertionError("an unsupported host sets up nothing")

    monkeypatch.setattr(service_setup, "owner_layout", refuse)
    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    runner = ServiceSetupRunner()

    before = await runner.status()
    runner.start()
    await asyncio.sleep(0)
    after = await runner.status()

    for status in (before, after):
        assert status.state == "unsupported"
        assert status.error == "plugin services are qualified on macOS and Linux only"


def _connect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root: Path | None
) -> None:
    configuration = tmp_path / "config"
    monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", configuration)
    monkeypatch.setattr(service_autosetup, "SKULK_CONFIG_HOME", configuration)
    if root is not None:
        write_private(
            configuration / "managed-service" / "connection.json",
            ServiceConnection(manager_root=str(root), profile_id="a" * 32)
            .model_dump_json()
            .encode(),
        )


def _layouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, ServiceLayout]:
    layouts = {
        "user": _user_layout(tmp_path, "macos-arm64"),
        "system": ServiceLayout("macos-arm64", *_OWNER, "o", "g"),
    }

    def owner_layout(scope: Literal["system", "user"]) -> ServiceLayout:
        return layouts[scope]

    monkeypatch.setattr(service_setup, "owner_layout", owner_layout)
    return layouts


@pytest.mark.parametrize(
    "connected", [None, "user", pytest.param("system", marks=posix_only)]
)
def test_connected_scope_names_the_service_this_configuration_uses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    connected: Literal["user", "system"] | None,
) -> None:
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(
        monkeypatch, tmp_path, None if connected is None else layouts[connected].root
    )
    assert service_setup.connected_scope() == connected


async def test_user_registration_never_elevates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    async def elevate(_layout: ServiceLayout, action: str) -> None:
        calls.append("sudo " + action)

    def owner(_layout: ServiceLayout, action: str) -> None:
        calls.append("owner " + action)

    monkeypatch.setattr(service_setup, "_elevate", elevate)
    monkeypatch.setattr(service_registration, "register_user", owner)
    layouts = _layouts(monkeypatch, tmp_path)

    await service_setup._register(layouts["user"], "install")  # pyright: ignore[reportPrivateUsage]
    await service_setup._register(layouts["system"], "install")  # pyright: ignore[reportPrivateUsage]

    assert calls == ["owner install", "sudo install"]


def _operation() -> SetupOperation:
    return SetupOperation(
        operation_id="b" * 32,
        profile_id="a" * 32,
        skulk_build_sha256="c" * 64,
        source_sha256="d" * 64,
        configuration_directory="/tmp/config",
        phase="preparing",
    )


async def _settle(runner: ServiceSetupRunner) -> None:
    for _ in range(100):
        if (await runner.status()).state != "setting_up":
            return
        await asyncio.sleep(0.01)


async def test_runner_sets_up_a_user_service_and_reports_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, None)
    scopes: list[str | None] = []
    release = asyncio.Event()

    async def setup(scope: str | None, report: object) -> SetupOperation:
        scopes.append(scope)
        assert callable(report)
        report("Preparing verified independent manager runtime...")
        await release.wait()
        _connect(monkeypatch, tmp_path, layouts["user"].root)
        return _operation()

    async def answers(_root: Path) -> bool:
        return True

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", answers)
    runner = ServiceSetupRunner()
    assert (await runner.status()).state == "absent"

    runner.start()
    runner.start()  # a running setup is not started twice
    await asyncio.sleep(0)
    running = await runner.status()
    assert running.state == "setting_up"
    assert running.progress == "Preparing verified independent manager runtime..."
    release.set()
    await _settle(runner)

    done = await runner.status()
    assert (done.state, done.scope, done.error) == ("ready", "user", None)
    assert scopes == ["user"]


async def test_runner_reports_why_setup_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, None)

    async def setup(_scope: str | None, _report: object) -> SetupOperation:
        raise ValueError(
            "service interpreter and Skulk configuration must be outside Git checkouts"
        )

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    runner = ServiceSetupRunner()
    runner.start()
    await _settle(runner)

    failed = await runner.status()
    assert failed.state == "failed"
    assert failed.error is not None and "outside Git checkouts" in failed.error


@posix_only
async def test_runner_leaves_a_system_service_to_the_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts["system"].root)

    async def setup(_scope: str | None, _report: object) -> SetupOperation:
        raise AssertionError("a system service needs elevation the node never asks for")

    async def silent(_root: Path) -> bool:
        return False

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", silent)
    runner = ServiceSetupRunner()
    runner.start()

    status = await runner.status()
    assert (status.state, status.scope) == ("failed", "system")
    assert status.error is not None and "setup --system" in status.error


async def test_setup_routes_answer_before_setup_and_start_it_for_the_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, None)
    started: list[str | None] = []

    async def setup(scope: str | None, _report: object) -> SetupOperation:
        started.append(scope)
        raise ValueError("stopped by the test")

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    app = FastAPI()
    app.include_router(create_plugins_router(LoadedExtensions([]), None))
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 52000))
    owner = {"X-Skulk-Dashboard": "pairing-v1", "Origin": "https://localhost"}
    prefix = "/v1/plugins/managed/service"
    async with httpx.AsyncClient(
        transport=transport, base_url="https://localhost"
    ) as client:
        status = await client.get(prefix, headers=owner)
        assert status.status_code == 200, status.text
        assert status.json()["state"] == "absent"
        assert status.headers["Cache-Control"] == "no-store"

        foreign = await client.post(
            prefix + "/setup", headers={**owner, "Origin": "https://foreign.example"}
        )
        assert foreign.status_code == 403
        assert started == []

        accepted = await client.post(prefix + "/setup", headers=owner)
        assert accepted.status_code == 200, accepted.text
        for _ in range(100):
            if started:
                break
            await asyncio.sleep(0.01)
        assert started == ["user"]


def test_a_packaged_interpreter_with_the_marker_counts_as_dedicated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from skulk.extensions import service_snapshot

    monkeypatch.setattr(service_snapshot.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(service_snapshot.sys, "base_prefix", str(tmp_path))
    assert not service_snapshot.dedicated_skulk_interpreter()

    (tmp_path / service_snapshot.PACKAGED_RUNTIME_MARKER).write_text("{}\n")
    assert service_snapshot.dedicated_skulk_interpreter()

    # A virtual environment is dedicated whatever its base holds.
    monkeypatch.setattr(service_snapshot.sys, "prefix", str(tmp_path / "venv"))
    (tmp_path / service_snapshot.PACKAGED_RUNTIME_MARKER).unlink()
    assert service_snapshot.dedicated_skulk_interpreter()


def test_setup_refuses_a_translocated_app() -> None:
    translocated = Path(
        "/private/var/folders/xy/T/AppTranslocation/ABCD/d/Skulk.app/Contents/"
        "Resources/Runtime/python/bin/python3.13"
    )
    with pytest.raises(ValueError, match="Applications folder"):
        service_setup._not_translocated(translocated)  # pyright: ignore[reportPrivateUsage]
    service_setup._not_translocated(  # pyright: ignore[reportPrivateUsage]
        Path("/Applications/Skulk.app/Contents/Resources/Runtime/python/bin/python3.13")
    )


async def test_runner_re_registers_a_user_service_whose_interpreter_moved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts["user"].root)
    scopes: list[str | None] = []
    release = asyncio.Event()

    async def setup(scope: str | None, _report: object) -> SetupOperation:
        scopes.append(scope)
        await release.wait()
        return _operation()

    async def silent(_root: Path) -> bool:
        return False

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", silent)

    def moved(_base: Path) -> bool:
        return False

    monkeypatch.setattr(service_autosetup, "registered_unit_names_base", moved)

    def sealed(_root: Path, _base: Path) -> bool:
        return True

    monkeypatch.setattr(
        service_autosetup.service_bootstrap, "selected_base_matches", sealed
    )
    runner = ServiceSetupRunner()

    repairing = await runner.status()
    assert (repairing.state, repairing.scope) == ("setting_up", "user")
    release.set()
    await _settle(runner)

    # Once per process: a service still silent after its repair is reported,
    # not re-registered in a loop.
    after = await runner.status()
    assert after.state == "unavailable"
    assert scopes == ["user"]


async def test_runner_leaves_a_silent_service_on_the_right_interpreter_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts["user"].root)

    async def setup(_scope: str | None, _report: object) -> SetupOperation:
        raise AssertionError("a restarting service is not set up again")

    async def silent(_root: Path) -> bool:
        return False

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", silent)

    def same(_base: Path) -> bool:
        return True

    def sealed(_root: Path, _base: Path) -> bool:
        return True

    monkeypatch.setattr(service_autosetup, "registered_unit_names_base", same)
    monkeypatch.setattr(
        service_autosetup.service_bootstrap, "selected_base_matches", sealed
    )

    assert (await ServiceSetupRunner().status()).state == "unavailable"


async def test_runner_re_registers_when_an_update_replaced_the_interpreter_in_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An app update keeps the interpreter's path but changes its bytes."""
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts["user"].root)
    scopes: list[str | None] = []

    async def setup(scope: str | None, _report: object) -> SetupOperation:
        scopes.append(scope)
        return _operation()

    async def silent(_root: Path) -> bool:
        return False

    def same_path(_base: Path) -> bool:
        return True

    def resealed(_root: Path, _base: Path) -> bool:
        return False

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", silent)
    monkeypatch.setattr(service_autosetup, "registered_unit_names_base", same_path)
    monkeypatch.setattr(
        service_autosetup.service_bootstrap, "selected_base_matches", resealed
    )
    runner = ServiceSetupRunner()

    assert (await runner.status()).state == "setting_up"
    await _settle(runner)
    assert scopes == ["user"]


def test_selected_base_matches_tracks_the_interpreters_bytes(tmp_path: Path) -> None:
    import hashlib
    import json

    from skulk.extensions import service_bootstrap

    root = tmp_path / "service"
    for directory in (
        root,
        root / "core-runtimes",
        root / "core-runtimes" / ("a" * 32),
    ):
        private_directory(directory)
    base = tmp_path / "python3.13"
    base.write_bytes(b"interpreter v1")
    library = base.with_name(
        f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    )
    if sys.platform == "win32":
        # The interpreter there is a small program that loads this library
        # from its own folder; the seal records both.
        library.write_bytes(b"library v1")
    generation = "a" * 32
    manifest = json.dumps(
        service_bootstrap.base_identity(base),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    write_private(root / "core-runtimes" / generation / "snapshot.json", manifest)
    write_private(
        root / "core-runtime.json",
        json.dumps(
            {
                "generation": generation,
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            }
        ).encode(),
    )

    assert service_bootstrap.selected_base_matches(root, base)
    if sys.platform == "win32":
        library.write_bytes(b"library v2")
        assert not service_bootstrap.selected_base_matches(root, base)
        library.write_bytes(b"library v1")
        assert service_bootstrap.selected_base_matches(root, base)
    base.write_bytes(b"interpreter v2, re-signed by an app update")
    assert not service_bootstrap.selected_base_matches(root, base)
    assert not service_bootstrap.selected_base_matches(tmp_path / "missing", base)


def _stat(mode: int, uid: int, gid: int) -> os.stat_result:
    return os.stat_result((mode, 0, 0, 1, uid, gid, 0, 0, 0, 0))


@posix_only
def test_group_write_in_the_owners_private_group_is_still_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ubuntu's 0002 umask leaves every file group-writable in a private group."""
    import grp
    import pwd

    from skulk.extensions import runtime_files

    runtime_files._private_group.cache_clear()  # pyright: ignore[reportPrivateUsage]
    account = pwd.struct_passwd(
        ("owner", "x", 1000, 1000, "", "/home/owner", "/bin/sh")
    )
    groups = {
        1000: grp.struct_group(("owner", "x", 1000, [])),
        1001: grp.struct_group(("shared", "x", 1001, ["owner", "colleague"])),
    }

    def account_for(_user_id: int) -> pwd.struct_passwd:
        return account

    def group_for(group_id: int) -> grp.struct_group:
        return groups[group_id]

    monkeypatch.setattr(runtime_files.pwd, "getpwuid", account_for)
    monkeypatch.setattr(runtime_files.grp, "getgrgid", group_for)
    try:
        writable = runtime_files.writable_only_by
        assert writable(_stat(0o100644, 1000, 1000), 1000)
        assert writable(_stat(0o100664, 1000, 1000), 1000)
        assert not writable(_stat(0o100664, 1000, 1001), 1000)
        assert not writable(_stat(0o100664, 1002, 1000), 1000)
        assert not writable(_stat(0o100646, 1000, 1000), 1000)
    finally:
        runtime_files._private_group.cache_clear()  # pyright: ignore[reportPrivateUsage]


@posix_only
def test_a_staged_runtime_is_made_private_whatever_the_umask(tmp_path: Path) -> None:
    """A 0002 umask leaves venv's skeleton group-writable; staging removes it."""
    from skulk.extensions import service_snapshot

    runtime = tmp_path / "runtime"
    (runtime / "bin").mkdir(parents=True)
    script = runtime / "bin" / "activate"
    script.write_text("# shell\n")
    runtime.chmod(0o775)
    (runtime / "bin").chmod(0o775)
    script.chmod(0o664)
    (runtime / "lib64").symlink_to("lib")

    service_snapshot._protect(runtime)  # pyright: ignore[reportPrivateUsage]

    assert runtime.stat().st_mode & 0o777 == 0o755
    assert (runtime / "bin").stat().st_mode & 0o777 == 0o755
    assert script.stat().st_mode & 0o777 == 0o644


async def test_the_extensions_kill_switch_stops_node_driven_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, None)

    async def setup(_scope: str | None, _report: object) -> SetupOperation:
        raise AssertionError("a node with extensions turned off sets up nothing")

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setenv("SKULK_EXTENSIONS_DISABLE", "1")
    runner = ServiceSetupRunner()
    runner.start()

    status = await runner.status()
    assert status.state == "unsupported"
    assert status.error is not None and "SKULK_EXTENSIONS_DISABLE" in status.error


def _bundled_python(tmp_path: Path, identifier: object) -> Path:
    """An interpreter inside a Mac app bundle laid out like the packaged app."""
    contents = tmp_path / "Applications" / "Skulk.app" / "Contents"
    python = contents / "Resources" / "Runtime" / "python" / "bin" / "python3.13"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    (contents / "Info.plist").write_bytes(
        plistlib.dumps({"CFBundleIdentifier": identifier, "CFBundleName": "Skulk"})
    )
    return python


@posix_only
def test_an_agent_from_the_mac_app_names_the_app(tmp_path: Path) -> None:
    """Login Items shows Skulk, not the interpreter, for the packaged app's agent."""
    layout = _user_layout(tmp_path, "macos-arm64")
    python = _bundled_python(tmp_path, "ai.foxlight.skulk")

    agent = cast(dict[str, object], plistlib.loads(layout.definition(python)))

    assert agent["AssociatedBundleIdentifiers"] == ["ai.foxlight.skulk"]
    layout.verify_existing(layout.definition(python))
    # A source install's interpreter is in no bundle and names nothing.
    plain = layout.definition(Path("/opt/python/bin/python3.13"))
    assert b"AssociatedBundleIdentifiers" not in plain


@posix_only
def test_an_agent_whose_app_moved_is_still_recognized(tmp_path: Path) -> None:
    """Repair after an app move must not refuse the agent the app wrote."""
    layout = _user_layout(tmp_path, "macos-arm64")
    python = _bundled_python(tmp_path, "ai.foxlight.skulk")
    written = layout.definition(python)
    shutil.rmtree(tmp_path / "Applications")

    layout.verify_existing(written)
    with pytest.raises(ValueError, match="association"):
        layout.verify_existing(
            written.replace(b"ai.foxlight.skulk", b"ai.foxlight.skulk;x")
        )
    with pytest.raises(ValueError, match="differs"):
        layout.verify_existing(written.replace(b"RunAtLoad", b"RunAtLoaded"))


@pytest.mark.parametrize("identifier", [7, "", "bad identifier", "x" * 300])
def test_a_bundle_without_a_valid_identifier_names_nothing(
    tmp_path: Path, identifier: object
) -> None:
    python = _bundled_python(tmp_path, identifier)

    assert service_registration.associated_bundle(python) is None


def _updating_services(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> tuple[ManagedServices, asyncio.Event, dict[str, bool]]:
    """A node observing a manager left on the previous Skulk build by an update.

    Staging waits for the returned event, and the attachment refuses the build
    while the returned flag says the manager still runs the previous one.
    """
    from skulk.extensions import managed_services
    from skulk.extensions.managed_attachment import ManagedAttachment
    from skulk.extensions.runtime_manager import (
        InventoryRequest,
        ManagerBuildMismatchError,
    )
    from skulk.extensions.service_snapshot import ServiceSnapshot
    from skulk.extensions.tests.test_steward_tools import context

    copied = asyncio.Event()
    manager = {"previous_build": True}

    async def stage(_root: Path) -> ServiceSnapshot:
        await copied.wait()
        return ServiceSnapshot(
            generation="d" * 32,
            manifest_sha256="e" * 64,
            skulk_build_sha256="f" * 64,
            copied_files=1,
            copied_bytes=1,
        )

    async def request(_root: Path, sent: object) -> dict[str, JsonValue]:
        if isinstance(sent, InventoryRequest):
            return {"result": {"installations": [], "reload_runtime": True}}
        return {"result": {"generation": "d" * 32, "restarting": True}}

    services = ManagedServices(root / "unused-connection.json")

    async def attach() -> None:
        if manager["previous_build"]:
            raise ManagerBuildMismatchError("a" * 64, "f" * 64)

    monkeypatch.setattr(managed_services, "stage_service_runtime", stage)
    monkeypatch.setattr(managed_services, "manager_request", request)
    monkeypatch.setattr(managed_services, "service_source_identity", lambda: "9" * 64)
    monkeypatch.setattr(services, "_connect", attach)
    services.connection = ServiceConnection(manager_root=str(root), profile_id="a" * 32)
    services.context = context()
    services.attachment = ManagedAttachment(root, "a" * 32)
    return services, copied, manager


async def test_a_skulk_update_reads_as_setting_up_until_the_manager_attaches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The minutes an update spends refreshing the manager are not an outage."""
    from skulk.extensions.runtime_manager import ManagerBuildMismatchError

    layouts = _layouts(monkeypatch, tmp_path)
    root = layouts["user"].root
    _connect(monkeypatch, tmp_path, root)
    setups: list[str | None] = []

    async def setup(scope: str | None, _report: object) -> SetupOperation:
        setups.append(scope)
        return _operation()

    async def answers(_root: Path) -> bool:
        # The previous build's manager keeps answering while the copy runs.
        return True

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", answers)
    services, copied, manager = _updating_services(monkeypatch, root)

    def this_interpreter(_base: Path) -> bool:
        return True

    monkeypatch.setattr(
        "skulk.extensions.managed_services.registered_unit_names_base",
        this_interpreter,
    )
    app = FastAPI()
    app.include_router(
        create_plugins_router(LoadedExtensions([], managed_services=services), None)
    )
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 52000))
    owner = {"X-Skulk-Dashboard": "pairing-v1", "Origin": "https://localhost"}
    prefix = "/v1/plugins/managed/service"
    async with httpx.AsyncClient(
        transport=transport, base_url="https://localhost"
    ) as client:
        with pytest.raises(ManagerBuildMismatchError):
            await services.refresh()
        assert services.first_observation.is_set()
        refresh = services.runtime_refresh
        assert refresh is not None and not refresh.done()

        # The copy is still running: the status answers without waiting on it.
        staging = await client.get(prefix, headers=owner)
        assert staging.status_code == 200, staging.text
        assert staging.json() == {
            "state": "setting_up",
            "scope": "user",
            "progress": (
                "Skulk was updated. Updating the plugin service to match; "
                "plugins come back in a minute or two."
            ),
            "error": None,
            "purpose": "update",
        }
        # The owner cannot start a setup under the refresh.
        started = await client.post(prefix + "/setup", headers=owner)
        assert started.status_code == 200, started.text
        assert started.json()["state"] == "setting_up"
        await asyncio.sleep(0)
        assert setups == []

        copied.set()
        await refresh
        # Reloaded, but the manager has not attached on the new build yet.
        restarting = await client.get(prefix, headers=owner)
        assert restarting.json()["state"] == "setting_up"
        assert restarting.json()["purpose"] == "update"

        manager["previous_build"] = False
        await services.refresh()
        ready = await client.get(prefix, headers=owner)
        assert ready.json() == {
            "state": "ready",
            "scope": "user",
            "progress": None,
            "error": None,
            "purpose": None,
        }
    assert services.runtime_update() is None
    assert setups == []
    await services._settle_store_trust()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("failure", "scope", "remedy"),
    [
        ("refused", "user", "Try again"),
        ("other_interpreter", "user", "Try again"),
        ("not_restarted", "user", "Try again"),
        ("staging_failed", "user", "Free some disk space"),
        pytest.param("refused", "system", "setup --system", marks=posix_only),
    ],
)
async def test_a_failed_update_names_its_next_step_until_a_setup_supersedes_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: RuntimeUpdateFailure,
    scope: Literal["user", "system"],
    remedy: str,
) -> None:
    """An update that did not finish is a failure, not a ready manager."""
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts[scope].root)

    async def setup(_scope: str | None, _report: object) -> SetupOperation:
        return _operation()

    async def answers(_root: Path) -> bool:
        # The previous build's manager answers even though it cannot attach.
        return True

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", answers)
    runner = ServiceSetupRunner()
    update = RuntimeUpdate("failed", time.monotonic(), failure)

    failed = await runner.status(update)
    assert (failed.state, failed.scope, failed.purpose) == ("failed", scope, "update")
    assert failed.error is not None
    assert failed.error.startswith("Skulk was updated, but")
    assert remedy in failed.error
    if scope == "system":
        return

    # Try again re-registers the service; while it runs it reads as the update.
    runner.start()
    retrying = await runner.status(update)
    assert (retrying.state, retrying.purpose) == ("setting_up", "update")
    assert retrying.progress is not None and "Skulk was updated" in retrying.progress
    await _settle(runner)
    # The setup ended after the failure; its outcome is the newer answer.
    assert (await runner.status(update)).state == "ready"


async def test_registering_again_happens_once_and_only_for_a_user_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An update found under another interpreter repairs itself, without a loop."""
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts["user"].root)
    scopes: list[str | None] = []

    async def setup(scope: str | None, _report: object) -> SetupOperation:
        scopes.append(scope)
        return _operation()

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    runner = ServiceSetupRunner()
    runner.register_again()
    await _settle(runner)
    runner.register_again()
    await _settle(runner)
    assert scopes == ["user"]


async def test_try_again_waits_for_a_background_retry_of_a_failed_update(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Try again neither contends with a running refresh retry nor is dropped."""
    layouts = _layouts(monkeypatch, tmp_path)
    root = layouts["user"].root
    _connect(monkeypatch, tmp_path, root)
    setups: list[str | None] = []

    async def setup(scope: str | None, _report: object) -> SetupOperation:
        setups.append(scope)
        return _operation()

    async def silent(_root: Path) -> bool:
        return False

    def moved(_base: Path) -> bool:
        return False

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", silent)
    monkeypatch.setattr(service_autosetup, "registered_unit_names_base", moved)
    services = ManagedServices(tmp_path / "unused-connection.json")
    services.update_started = time.monotonic()
    services._update_failed("refused")  # pyright: ignore[reportPrivateUsage]
    retrying = asyncio.Event()

    async def retry() -> None:
        await retrying.wait()

    services.runtime_refresh = asyncio.create_task(retry())
    app = FastAPI()
    app.include_router(
        create_plugins_router(LoadedExtensions([], managed_services=services), None)
    )
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 52000))
    owner = {"X-Skulk-Dashboard": "pairing-v1", "Origin": "https://localhost"}
    prefix = "/v1/plugins/managed/service"
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="https://localhost"
        ) as client:
            # The request is taken at once; the setup itself waits.
            pressed = await client.post(prefix + "/setup", headers=owner)
            assert pressed.status_code == 200, pressed.text
            assert pressed.json()["state"] == "setting_up"
            assert pressed.json()["purpose"] == "update"
            await asyncio.sleep(0.05)
            assert setups == []

            # The attempt ends, and the owner's setup starts without another press.
            retrying.set()
            await services.runtime_refresh
            for _ in range(100):
                if setups:
                    break
                await asyncio.sleep(0.01)
            assert setups == ["user"]
    finally:
        retrying.set()


async def test_a_retry_that_fails_keeps_the_update_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The previous build's manager answering is not readiness after a failed retry."""
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts["user"].root)

    async def setup(_scope: str | None, _report: object) -> SetupOperation:
        raise ValueError("the volume needs 2.1 GB free for the plugin runtime copy")

    async def answers(_root: Path) -> bool:
        return True

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", answers)
    runner = ServiceSetupRunner()
    update = RuntimeUpdate("failed", time.monotonic(), "staging_failed")

    runner.start()
    await _settle(runner)
    retried = await runner.status(update)
    assert (retried.state, retried.purpose) == ("failed", "update")
    assert retried.error == "the volume needs 2.1 GB free for the plugin runtime copy"


async def test_a_moved_interpreter_reads_as_an_update_not_a_first_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Registering a silent service again keeps the owner's plugins; say so."""
    layouts = _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, layouts["user"].root)
    release = asyncio.Event()

    async def setup(_scope: str | None, report: object) -> SetupOperation:
        assert callable(report)
        report("Registering the plugin service for this user...")
        await release.wait()
        return _operation()

    async def silent(_root: Path) -> bool:
        return False

    def moved(_base: Path) -> bool:
        return False

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    monkeypatch.setattr(service_autosetup, "_manager_answers", silent)
    monkeypatch.setattr(service_autosetup, "registered_unit_names_base", moved)
    runner = ServiceSetupRunner()

    repairing = await runner.status()
    assert (repairing.state, repairing.purpose) == ("setting_up", "update")
    assert repairing.progress is not None
    assert repairing.progress.startswith("Skulk moved or was updated.")
    # Its registration steps are not what the owner needs to read.
    await asyncio.sleep(0)
    assert (await runner.status()).progress == repairing.progress
    release.set()
    await _settle(runner)


async def test_a_first_setup_keeps_its_step_by_step_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _layouts(monkeypatch, tmp_path)
    _connect(monkeypatch, tmp_path, None)
    release = asyncio.Event()

    async def setup(_scope: str | None, report: object) -> SetupOperation:
        assert callable(report)
        report("Preparing verified independent manager runtime...")
        await release.wait()
        return _operation()

    monkeypatch.setattr(service_autosetup, "setup_service", setup)
    runner = ServiceSetupRunner()
    runner.start()
    await asyncio.sleep(0)
    first = await runner.status()
    assert (first.state, first.purpose, first.progress) == (
        "setting_up",
        "setup",
        "Preparing verified independent manager runtime...",
    )
    release.set()
    await _settle(runner)


@pytest.mark.parametrize("authority", ["root", "borrowed"])
async def test_remove_refuses_an_account_that_is_not_the_plain_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, authority: str
) -> None:
    _connect(monkeypatch, tmp_path, None)
    monkeypatch.setattr(
        service_setup, "has_root_authority", lambda: authority == "root"
    )
    monkeypatch.setattr(
        service_setup, "has_borrowed_identity", lambda: authority == "borrowed"
    )
    with pytest.raises(
        service_setup.ServiceRemovalRefusedError, match="existing Skulk owner"
    ):
        await service_setup.remove_service("user")


async def test_remove_service_refuses_attached_node_foreign_config_and_active_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from skulk.extensions.runtime_attachment import HostSettings
    from skulk.extensions.runtime_files import RuntimeLock

    layouts = _layouts(monkeypatch, tmp_path)
    root = layouts["user"].root
    private_directory(root)
    config = (tmp_path / "config").resolve()
    config.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", config)
    monkeypatch.setattr(service_autosetup, "SKULK_CONFIG_HOME", config)
    registered: list[str] = []

    async def record_register(_layout: object, action: str) -> None:
        registered.append(action)

    monkeypatch.setattr(service_setup, "_register", record_register)

    # 1. Refuses when bound to another Skulk configuration.
    foreign = SetupOperation(
        operation_id="b" * 32,
        profile_id="a" * 32,
        skulk_build_sha256="c" * 64,
        source_sha256="d" * 64,
        configuration_directory=str((tmp_path / "other-config").resolve()),
        phase="preparing",
    )
    write_private(root / "setup.json", foreign.model_dump_json().encode())
    with pytest.raises(
        service_setup.ServiceRemovalRefusedError,
        match="bound to another Skulk configuration",
    ):
        await service_setup.remove_service(report=lambda _m: None)
    assert registered == []
    assert root.exists()

    # Bind to our configuration and write connection.json + host.json.
    ours = foreign.model_copy(update={"configuration_directory": str(config)})
    write_private(root / "setup.json", ours.model_dump_json().encode())
    write_private(
        root / "host.json",
        HostSettings(transport_node_id="node.1", profile_id="a" * 32)
        .model_dump_json()
        .encode(),
    )
    write_private(
        config / "managed-service" / "connection.json",
        ServiceConnection(manager_root=str(root), profile_id="a" * 32)
        .model_dump_json()
        .encode(),
    )

    # 2. Refuses while a live Skulk node holds attachment.lock.
    attachment = RuntimeLock(root, "attachment.lock")
    try:
        with pytest.raises(
            service_setup.ServiceRemovalRefusedError,
            match="stop Skulk before removing",
        ):
            await service_setup.remove_service(report=lambda _m: None)
    finally:
        attachment.close()
    assert registered == []
    assert (config / "managed-service" / "connection.json").exists()

    # 3. Refuses if a plugin supervisor lock remains held past quiescence window.
    install_dir = root / "installations" / "managed.demo"
    private_directory(install_dir)
    supervisor = RuntimeLock(install_dir, "supervisor.lock")
    monkeypatch.setattr(service_setup, "_REMOVE_QUIESCE_SECONDS", 0.3)
    try:
        with pytest.raises(
            service_setup.ServiceRemovalRefusedError,
            match="plugin process is still stopping",
        ):
            await service_setup.remove_service(report=lambda _m: None)
    finally:
        supervisor.close()
    assert registered == ["uninstall"]
    assert root.exists()

    # 4. Once locks are free, remove_service removes connection.json and root cleanly,
    #    leaves ServiceSetupRunner reporting absent, and is idempotent on rerun.
    registered.clear()
    removed = await service_setup.remove_service(report=lambda _m: None)
    assert removed == {"removed": True, "scope": "user"}
    assert registered == ["uninstall"]
    assert not root.exists()
    assert not (config / "managed-service").exists()
    assert (await ServiceSetupRunner().status()).state == "absent"

    again = await service_setup.remove_service(report=lambda _m: None)
    assert again == {"removed": False, "scope": "user"}


async def test_remove_service_serializes_against_concurrent_setup_through_deletion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Setup and attachment remain fenced until service tree deletion completes."""
    import threading

    from skulk.extensions.runtime_artifacts import QualifiedHost
    from skulk.utils.runtime_files import RuntimeLock

    layout = _user_layout(tmp_path, "macos-arm64")
    config = (tmp_path / "config").resolve()
    config.mkdir()
    root = layout.root
    private_directory(root)

    def fixed_layout(_scope: str) -> ServiceLayout:
        return layout

    def ignore_path(_path: Path) -> None:
        return None

    monkeypatch.setattr(service_setup, "owner_layout", fixed_layout)
    monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", config)
    monkeypatch.setattr(service_setup, "has_root_authority", lambda: False)
    monkeypatch.setattr(service_setup, "has_borrowed_identity", lambda: False)
    monkeypatch.setattr(
        service_setup,
        "measure_host",
        lambda: QualifiedHost("macos-arm64", "3.13.13", "1.5.2", "b" * 64),
    )
    monkeypatch.setattr(service_setup, "service_source_identity", lambda: "c" * 64)
    monkeypatch.setattr(service_setup, "_not_translocated", ignore_path)
    monkeypatch.setattr(service_setup, "_outside_checkout", ignore_path)

    write_private(
        root / "setup.json",
        SetupOperation(
            operation_id="b" * 32,
            profile_id="a" * 32,
            skulk_build_sha256="c" * 64,
            source_sha256="d" * 64,
            configuration_directory=str(config),
            phase="preparing",
        )
        .model_dump_json()
        .encode(),
    )
    write_private(
        config / "managed-service" / "connection.json",
        ServiceConnection(manager_root=str(root), profile_id="a" * 32)
        .model_dump_json()
        .encode(),
    )

    entered_delete = threading.Event()
    allow_delete = threading.Event()
    real_retire = service_setup._retire_and_remove_service_tree  # pyright: ignore[reportPrivateUsage]

    def gated_retire(
        target_root: Path,
        *,
        scope: service_setup.ServiceScope,
        held_root_locks: list[RuntimeLock],
    ) -> bool:
        entered_delete.set()
        assert allow_delete.wait(timeout=5.0)
        return real_retire(target_root, scope=scope, held_root_locks=held_root_locks)

    async def fake_register(_actual: object, _action: str) -> None:
        # While uninstall runs, attachment.lock must already be held so no node
        # can attach mid-teardown.
        with pytest.raises(BlockingIOError):
            RuntimeLock(root, "attachment.lock")

    monkeypatch.setattr(service_setup, "_register", fake_register)
    monkeypatch.setattr(service_setup, "_retire_and_remove_service_tree", gated_retire)

    removal = asyncio.create_task(service_setup.remove_service(report=lambda _m: None))
    await asyncio.to_thread(entered_delete.wait, 5.0)
    try:
        # Both same-config and different-config setup_service calls are blocked
        # while tree deletion is still in progress.
        with pytest.raises(BlockingIOError):
            await service_setup.setup_service("user", report=lambda _m: None)
        other_config = (tmp_path / "other-config").resolve()
        other_config.mkdir()
        monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", other_config)
        with pytest.raises(BlockingIOError):
            await service_setup.setup_service("user", report=lambda _m: None)
    finally:
        monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", config)
        allow_delete.set()
    outcome = await removal
    assert outcome == {"removed": True, "scope": "user"}
    assert not root.exists()


async def test_remove_service_retains_lifecycle_fences_until_cancelled_cleanup_finishes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Caller cancellation does not release lifecycle fences before deletion ends."""
    import threading

    from skulk.extensions.runtime_artifacts import QualifiedHost
    from skulk.utils.runtime_files import RuntimeLock

    layout = _user_layout(tmp_path, "macos-arm64")
    config = (tmp_path / "config").resolve()
    config.mkdir()
    root = layout.root
    private_directory(root)

    def fixed_layout(_scope: str) -> ServiceLayout:
        return layout

    def ignore_path(_path: Path) -> None:
        return None

    async def noop_register(_actual: object, _action: str) -> None:
        return None

    monkeypatch.setattr(service_setup, "owner_layout", fixed_layout)
    monkeypatch.setattr(service_setup, "SKULK_CONFIG_HOME", config)
    monkeypatch.setattr(service_setup, "has_root_authority", lambda: False)
    monkeypatch.setattr(service_setup, "has_borrowed_identity", lambda: False)
    monkeypatch.setattr(
        service_setup,
        "measure_host",
        lambda: QualifiedHost("macos-arm64", "3.13.13", "1.5.2", "b" * 64),
    )
    monkeypatch.setattr(service_setup, "service_source_identity", lambda: "c" * 64)
    monkeypatch.setattr(service_setup, "_not_translocated", ignore_path)
    monkeypatch.setattr(service_setup, "_outside_checkout", ignore_path)
    monkeypatch.setattr(service_setup, "_register", noop_register)

    write_private(
        root / "setup.json",
        SetupOperation(
            operation_id="b" * 32,
            profile_id="a" * 32,
            skulk_build_sha256="c" * 64,
            source_sha256="d" * 64,
            configuration_directory=str(config),
            phase="preparing",
        )
        .model_dump_json()
        .encode(),
    )
    write_private(
        config / "managed-service" / "connection.json",
        ServiceConnection(manager_root=str(root), profile_id="a" * 32)
        .model_dump_json()
        .encode(),
    )

    entered_delete = threading.Event()
    allow_delete = threading.Event()
    real_retire = service_setup._retire_and_remove_service_tree  # pyright: ignore[reportPrivateUsage]

    def gated_retire(
        target_root: Path,
        *,
        scope: service_setup.ServiceScope,
        held_root_locks: list[RuntimeLock],
    ) -> bool:
        entered_delete.set()
        assert allow_delete.wait(timeout=5.0)
        return real_retire(target_root, scope=scope, held_root_locks=held_root_locks)

    monkeypatch.setattr(service_setup, "_retire_and_remove_service_tree", gated_retire)

    removal = asyncio.create_task(service_setup.remove_service(report=lambda _m: None))
    await asyncio.to_thread(entered_delete.wait, 5.0)
    try:
        removal.cancel()
        await asyncio.sleep(0.05)
        assert not removal.done()
        with pytest.raises(BlockingIOError):
            await service_setup.setup_service("user", report=lambda _m: None)
    finally:
        allow_delete.set()
    with pytest.raises(asyncio.CancelledError):
        await removal
    assert not root.exists()
