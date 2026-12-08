"""One local owner command for independent managed-plugin services."""

import argparse
import asyncio
import contextlib
import getpass
import json
import os
import shutil
import sqlite3
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Self, final
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    model_validator,
)

from skulk.extensions import service_bootstrap, service_registration
from skulk.extensions.local_setup import manage_installed_plugin, setup_installed_plugin
from skulk.extensions.runtime_artifacts import (
    Digest,
    measure_host,
    protocol_refusal_sentence,
)
from skulk.extensions.runtime_attachment import (
    HostSettings,
    ProfileIdentifier,
    ServiceConnection,
)
from skulk.extensions.runtime_catalog import catalog_refusal, catalog_refusal_sentence
from skulk.extensions.runtime_files import (
    RuntimeLock,
    no_other_account_can_change,
    read_private,
    remove_private,
    write_private,
)
from skulk.extensions.runtime_install import finish_runtime_work
from skulk.extensions.runtime_manager import (
    MANAGER_REQUEST,
    CatalogRead,
    CatalogRequest,
    InstallationRequest,
    InventoryRequest,
    ManagerRequest,
    ReloadRuntimeRequest,
    manager_request,
)
from skulk.extensions.service_registration import (
    OwnerLayout,
    ServiceLayout,
    ServiceScope,
    has_registered_service,
    owner_layout,
    registered_for,
    registrable_scopes,
)
from skulk.extensions.service_snapshot import (
    ServiceSnapshot,
    activate_service_runtime,
    selected_generation,
    service_source_identity,
    stage_service_runtime,
)
from skulk.extensions.terminal_install import TerminalInstaller
from skulk.shared.constants import SKULK_CONFIG_HOME
from skulk.utils.runtime_files import (
    examine,
    has_borrowed_identity,
    has_root_authority,
    is_private_directory,
    sync_directory,
)

# The service's bootstrap verifies the seal of its whole copied runtime (every
# file's digest, gigabytes for a full Skulk environment) before the manager
# starts, so a first start from a cold disk takes minutes, not seconds.
_READINESS_WAIT_SECONDS = 600.0
_STARTING_MESSAGE = (
    "Starting the plugin service; it verifies its runtime first, "
    "which can take a few minutes..."
)
# How long a manager that answered nothing gets to show the selection it made.
_RELOAD_SETTLE_SECONDS = 10.0
# How long stopped plugin owners and installer children get to release locks.
_REMOVE_QUIESCE_SECONDS = 35.0
# Brief retry window for Windows file-handle release during directory removal.
_REMOVE_DELETE_SECONDS = 5.0


class SetupOperation(BaseModel):
    """Retained local installation progress, independent of terminal lifetime."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    operation_id: ProfileIdentifier = Field(
        description="Generated local setup operation identity."
    )
    profile_id: ProfileIdentifier = Field(
        description="Stable generated local service profile."
    )
    skulk_build_sha256: Digest = Field(
        description="Measured source core build for this setup."
    )
    source_sha256: Digest = Field(
        description="Exact source Python/core/dependency inventory identity."
    )
    configuration_directory: str = Field(
        max_length=4096, description="Existing local Skulk configuration directory."
    )
    phase: Literal["preparing", "staged", "selected", "registered", "ready"] = Field(
        description="Last durable completed local setup stage."
    )
    snapshot: ServiceSnapshot | None = Field(
        default=None,
        description="Exact verified staged manager runtime, when available.",
    )

    @model_validator(mode="after")
    def complete_stage(self) -> Self:
        """Bind completed preparation to the exact core being installed."""
        if self.phase != "preparing" and self.snapshot is None:
            raise ValueError("setup stage is missing its runtime")
        if (
            self.snapshot is not None
            and self.snapshot.skulk_build_sha256 != self.skulk_build_sha256
        ):
            raise ValueError("setup core identity differs")
        return self


@final
class ServiceReadinessPendingError(Exception):
    """Report successful registration whose management readiness is not yet proven."""

    def __init__(self, operation_id: str) -> None:
        """Retain only the local operation identity for safe terminal diagnostics."""
        super().__init__(operation_id)
        self.operation_id = operation_id


def _save(root: Path, operation: SetupOperation) -> None:
    raw = operation.model_dump_json().encode()
    write_private(root / "setup-operations" / (operation.operation_id + ".json"), raw)
    write_private(root / "setup.json", raw)


def setup_state_names(root: Path, generation: str) -> bool:
    """Whether the retained setup state already names ``generation``.

    Missing setup state counts as named: there is nothing to reconcile
    without a setup operation to carry the generation. Any other read failure
    propagates, so a caller does not remember a state it could not read.
    """
    try:
        operation = SetupOperation.model_validate_json(
            read_private(root / "setup.json")
        )
    except FileNotFoundError:
        return True
    return (
        operation.snapshot is not None and operation.snapshot.generation == generation
    )


def record_refreshed_snapshot(
    root: Path, snapshot: ServiceSnapshot, source_sha256: str
) -> None:
    """Record the generation a running manager was moved to without setup.

    The host refreshes the manager runtime on its own after a Skulk update;
    the retained setup state then names that generation as registered, with
    the build and the source identity of the environment it was staged from,
    so ``service_status`` verifies the copy the service runs on and a setup
    rerun completes on it rather than staging another. Missing setup state
    is left alone: there is nothing to reconcile. Any other failure
    propagates, so the caller can retry rather than believe it recorded.
    """
    try:
        operation = SetupOperation.model_validate_json(
            read_private(root / "setup.json")
        )
    except FileNotFoundError:
        return
    _save(
        root,
        operation.model_copy(
            update={
                "snapshot": snapshot,
                "skulk_build_sha256": snapshot.skulk_build_sha256,
                "source_sha256": source_sha256,
                "phase": "registered",
            }
        ),
    )


def _outside_checkout(path: Path) -> None:
    if any((parent / ".git").exists() for parent in (path, *path.parents)):
        raise ValueError(
            "service interpreter and Skulk configuration must be outside Git checkouts"
        )


def _not_translocated(path: Path) -> None:
    # macOS runs an app opened straight from a download at a randomized
    # read-only path that disappears when it quits; a service registered to
    # that path could never start again.
    if "AppTranslocation" in path.parts:
        raise ValueError(
            "Move Skulk to the Applications folder and open it from there, then set up plugins"
        )


@final
class ServiceRemovalRefusedError(ValueError):
    """Actionable fixed refusal message when plugin-service removal cannot proceed."""


async def _elevate(
    layout: ServiceLayout,
    action: Literal["prepare", "stop", "install", "uninstall"],
) -> None:
    # The only elevated Python entry is a fixed standard-library-only file.
    # Provider code, dependency preparation and all state activation remain here,
    # running as the existing nonroot Skulk owner.
    process = await asyncio.create_subprocess_exec(
        "/usr/bin/sudo",
        str(service_bootstrap.current_base()),
        "-I",
        "-S",
        "-B",
        str(Path(service_registration.__file__).resolve(strict=True)),
        action,
        "--uid",
        str(layout.user_id),
    )
    if await process.wait() != 0:
        raise ValueError("explicit local service registration did not complete")


async def _register(
    layout: OwnerLayout,
    action: Literal["prepare", "stop", "install", "uninstall"],
) -> None:
    """Perform one registration action in this layout's scope.

    A system service needs one explicit elevation for the fixed helper; a user
    service registers as the owner, with no elevation, so the node itself can
    set it up.
    """
    if layout.scope == "user" or not isinstance(layout, ServiceLayout):
        await asyncio.to_thread(service_registration.register_user, layout, action)
        return
    await _elevate(layout, action)


def connected_scope() -> ServiceScope | None:
    """The scope of the manager this Skulk configuration is connected to, if any.

    Setup keeps the scope a host already uses, so rerunning it repairs that
    service instead of creating a second one beside it.

    Raises:
        ValueError: On a host where the plugin service cannot be registered,
            whether or not it was ever set up: such a host is unsupported
            from the start, not merely without a service yet.
    """
    scopes = registrable_scopes()
    # Asked before the connection is read, so the refusal does not depend on
    # a connection existing.
    roots = {scope: owner_layout(scope).root for scope in scopes}
    try:
        connection = ServiceConnection.model_validate_json(
            read_private(SKULK_CONFIG_HOME / "managed-service" / "connection.json")
        )
    except FileNotFoundError:
        return None
    root = Path(connection.manager_root)
    for scope in scopes:
        if roots[scope] == root:
            return scope
    return None


async def _selected_within(root: Path, generation: str, seconds: float) -> bool:
    """Whether the manager selects ``generation`` before ``seconds`` pass."""
    deadline = time.monotonic() + seconds
    while selected_generation(root) != generation:
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.5)
    return True


async def _inventory(root: Path) -> dict[str, JsonValue] | None:
    """What the manager serving ``root`` answers, or None when none answers."""
    try:
        reply = await manager_request(root, InventoryRequest())
    except (OSError, ValueError, TimeoutError):
        return None
    result = reply.get("result")
    if "error" in reply or not isinstance(result, dict):
        return None
    return result


async def _observe(root: Path) -> bool:
    """Whether any manager answers for ``root``, whichever copy it runs."""
    return await _inventory(root) is not None


async def _serves(root: Path, snapshot: ServiceSnapshot) -> bool:
    """Whether the manager that answers was started from ``snapshot``.

    An answer alone does not say which manager gave it. After a reload the
    old manager goes on answering for a moment with its successor already
    selected, and the successor may be a while in coming. Only a manager
    that names the copy it was started from, and names this one, is the
    service setup is waiting for. One that names another copy, or none, is
    not, however healthy it is.
    """
    inventory = await _inventory(root)
    return inventory is not None and inventory.get("runtime") == {
        "generation": snapshot.generation,
        "manifest_sha256": snapshot.manifest_sha256,
    }


def registered_unit_names_base(base: Path) -> bool:
    """Whether this user's registered OS service invokes ``base``.

    A generation staged from this process is sealed to its interpreter; a
    service registered to invoke another one cannot start on it, so a host
    checks this before it selects a generation the OS service must start.
    The service checked is the one this configuration is connected to.
    """
    scope = connected_scope()
    if scope is None:
        return False
    return registered_for(owner_layout(scope), base)


def _ready_installation(
    layout: OwnerLayout, snapshot: ServiceSnapshot, base: Path
) -> bool:
    try:
        selected = service_bootstrap.document(
            read_private(layout.root / "core-runtime.json")
        )
        if selected != {
            "generation": snapshot.generation,
            "manifest_sha256": snapshot.manifest_sha256,
        }:
            return False
        service_bootstrap.verified_runtime(layout.root)
        # A system definition belongs to root; a user definition to its owner.
        return registered_for(layout, base, protected=True)
    except (OSError, ValueError):
        return False


def _print_progress(message: str) -> None:
    print(message, flush=True)


async def setup_service(
    scope: ServiceScope | None = None,
    report: Callable[[str], None] = _print_progress,
) -> SetupOperation:
    """Prepare, register and verify the owner's fixed manager service without paid work.

    Rerunning resumes a retained staged runtime. A verified healthy registration
    is completed without elevation or stopping it. Preparation uses the existing
    qualified core environment read-only. A user-scope service needs no
    elevation at all; for a system service, local sudo only provisions its
    parent directory and installs/stops/starts the fixed nonroot OS service
    definition.

    Args:
        scope: Where to register the manager. ``None`` keeps the scope this
            configuration is already connected to, and otherwise chooses
            ``user``.
        report: Receives each progress sentence (the terminal by default).

    Returns:
        The completed setup operation.
    """
    if has_root_authority() or has_borrowed_identity():
        raise ValueError("run setup as the existing Skulk owner, not under sudo")
    layout = owner_layout(scope or connected_scope() or "user")
    base = service_bootstrap.current_base()
    configuration = SKULK_CONFIG_HOME.resolve()
    _not_translocated(base)
    _outside_checkout(base)
    _outside_checkout(configuration)
    lifecycle_fences = _acquire_lifecycle_fences(configuration, layout)
    lock: RuntimeLock | None = None
    try:
        host = await asyncio.to_thread(measure_host)
        source_identity = await asyncio.to_thread(service_source_identity)
        # First installation needs a root-owned parent before the owner can lock its
        # state. Existing healthy registrations can be verified without another sudo
        # prompt; all repair paths still validate that parent through the fixed helper.
        try:
            # Interrupted initial preparation may leave an empty root-owned leaf.
            # The privileged helper must adopt or reject it before owner-side locking.
            prepared = not is_private_directory(layout.root)
        except FileNotFoundError:
            prepared = True
        if prepared:
            await finish_runtime_work(asyncio.create_task(_register(layout, "prepare")))
        lock = RuntimeLock(layout.root, "setup.lock")

        async def install() -> SetupOperation:
            refresh = False
            try:
                operation = SetupOperation.model_validate_json(
                    read_private(layout.root / "setup.json")
                )
            except FileNotFoundError:
                operation = None
            try:
                settings = HostSettings.model_validate_json(
                    read_private(layout.root / "host.json")
                )
            except FileNotFoundError:
                settings = None
            profile_id = settings.profile_id if settings is not None else None
            if operation is not None:
                if operation.configuration_directory != str(configuration):
                    raise ValueError(
                        "this service is already bound to another Skulk configuration"
                    )
                if profile_id is not None and operation.profile_id != profile_id:
                    raise ValueError("setup profile differs from service identity")
                profile_id = operation.profile_id
                if (
                    operation.skulk_build_sha256 != host.skulk_build_sha256
                    or operation.source_sha256 != source_identity
                ):
                    # The environment moved under a registered, answering
                    # service: the fresh operation below reloads it without
                    # elevation. Otherwise a corrected local build must be able
                    # to replace failed setup the same way. Either way the prior
                    # operation is retained and a new one begins.
                    # The source identity always moves with the build, so the
                    # gate is the registered service definition still naming
                    # this interpreter (a moved interpreter re-registers) and
                    # the manager answering.
                    refresh = (
                        operation.phase in {"registered", "ready"}
                        and operation.snapshot is not None
                        and await asyncio.to_thread(registered_for, layout, base)
                        and await _observe(layout.root)
                    )
                    operation = None
            profile_id = profile_id or uuid4().hex
            connection = ServiceConnection(
                manager_root=str(layout.root), profile_id=profile_id
            )
            configuration.mkdir(mode=0o700, parents=True, exist_ok=True)
            custody = examine(configuration)
            if (
                custody.kind != "directory"
                or not custody.owned
                or not no_other_account_can_change(configuration)
            ):
                raise ValueError(
                    "Skulk configuration must be owned by this account and not writable by others"
                )
            # Existing Skulk configuration commonly uses 0755. Keep its permissions
            # intact and create a private child for managed-service connection data.
            connection_path = configuration / "managed-service" / "connection.json"
            try:
                previous = ServiceConnection.model_validate_json(
                    read_private(connection_path)
                )
            except FileNotFoundError:
                previous = None
            if previous is not None and previous != connection:
                raise ValueError("Skulk already has a different local service profile")
            if operation is None:
                operation = SetupOperation(
                    operation_id=uuid4().hex,
                    profile_id=profile_id,
                    skulk_build_sha256=host.skulk_build_sha256,
                    source_sha256=source_identity,
                    configuration_directory=str(configuration),
                    phase="preparing",
                )
                _save(layout.root, operation)
            # A live manager alone proves neither boot registration nor integrity
            # of its selected copy. Verify both before treating setup as complete.
            if (
                not refresh
                and operation.phase in {"registered", "ready"}
                and operation.snapshot is not None
                and await asyncio.to_thread(
                    _ready_installation, layout, operation.snapshot, base
                )
            ):
                # The selection, its seal and the registration are this
                # operation's. What is left to know is who answers.
                registered = operation.snapshot
                served = await _serves(layout.root, registered)
                if not served and await _observe(layout.root):
                    # A manager answers, but not from this copy: the one this
                    # service replaces has not gone yet, or its successor has
                    # not come. Nothing is wrong with the registration, so it
                    # is left alone and the service is waited for. Registering
                    # again would restart a service that is only on its way,
                    # and for a system service ask for elevation to do it.
                    report(_STARTING_MESSAGE)
                    deadline = time.monotonic() + _READINESS_WAIT_SECONDS
                    while not (
                        await _serves(layout.root, registered)
                        and await asyncio.to_thread(
                            _ready_installation, layout, registered, base
                        )
                    ):
                        if time.monotonic() >= deadline:
                            raise ServiceReadinessPendingError(operation.operation_id)
                        await asyncio.sleep(0.5)
                    served = True
                if served:
                    write_private(
                        connection_path, connection.model_dump_json().encode()
                    )
                    if operation.phase == "registered":
                        operation = operation.model_copy(update={"phase": "ready"})
                        _save(layout.root, operation)
                    return operation
            reply: dict[str, JsonValue] | None = None
            if refresh and operation.snapshot is None:
                # The OS service is registered and answering; only the Skulk
                # environment moved. Stage a matching runtime here and let the
                # running manager select it and restart itself: no elevation.
                report("Refreshing the manager runtime to the live Skulk build...")
                snapshot = await stage_service_runtime(layout.root)
                if (
                    snapshot.skulk_build_sha256 != host.skulk_build_sha256
                    or await asyncio.to_thread(service_source_identity)
                    != source_identity
                ):
                    raise ValueError("source environment changed during local setup")
                operation = operation.model_copy(
                    update={"snapshot": snapshot, "phase": "staged"}
                )
                _save(layout.root, operation)
                try:
                    reply = await manager_request(
                        layout.root,
                        ReloadRuntimeRequest(
                            generation=snapshot.generation,
                            manifest_sha256=snapshot.manifest_sha256,
                        ),
                    )
                except (OSError, TimeoutError):
                    reply = {}
                if "result" not in reply and not await _selected_within(
                    layout.root, snapshot.generation, _RELOAD_SETTLE_SECONDS
                ):
                    # A manager from before this protocol, or one that refused:
                    # the staged copy is kept and the ordinary path below
                    # re-registers it with elevation. A lost reply is not a
                    # refusal: the manager may have selected the generation
                    # while restarting, which the pointer shows.
                    report("Manager did not reload; re-registering.")
                    reply = None
            if refresh and reply is not None and operation.snapshot is not None:
                selected = operation.snapshot
                operation = operation.model_copy(update={"phase": "registered"})
                _save(layout.root, operation)
                report(_STARTING_MESSAGE)
                deadline = time.monotonic() + _READINESS_WAIT_SECONDS
                while not (
                    await _serves(layout.root, selected)
                    and await asyncio.to_thread(
                        _ready_installation, layout, selected, base
                    )
                ):
                    if time.monotonic() >= deadline:
                        raise ServiceReadinessPendingError(operation.operation_id)
                    await asyncio.sleep(0.5)
                write_private(connection_path, connection.model_dump_json().encode())
                operation = operation.model_copy(update={"phase": "ready"})
                _save(layout.root, operation)
                return operation
            if not prepared:
                await _register(layout, "prepare")
            if operation.snapshot is None:
                report("Preparing verified independent manager runtime...")
                snapshot = await stage_service_runtime(layout.root)
                if (
                    snapshot.skulk_build_sha256 != host.skulk_build_sha256
                    or await asyncio.to_thread(service_source_identity)
                    != source_identity
                ):
                    raise ValueError("source environment changed during local setup")
                operation = operation.model_copy(
                    update={"snapshot": snapshot, "phase": "staged"}
                )
                _save(layout.root, operation)
            assert operation.snapshot is not None
            report(
                "Registering the plugin service for this user..."
                if layout.scope == "user"
                else "Registering nonroot system service..."
            )
            await _register(layout, "stop")
            # The selector repeats complete seal verification with the manager
            # stopped; failed activation retains every prior generation/state file.
            await asyncio.to_thread(
                activate_service_runtime, layout.root, operation.snapshot
            )
            with_owner = RuntimeLock(layout.root, "manager.lock")
            try:
                try:
                    current = HostSettings.model_validate_json(
                        read_private(layout.root / "host.json")
                    )
                except FileNotFoundError:
                    current = HostSettings(transport_node_id="unattached." + profile_id)
                if current.profile_id not in (None, profile_id):
                    raise ValueError("service profile changed during preparation")
                write_private(
                    layout.root / "host.json",
                    current.model_copy(update={"profile_id": profile_id})
                    .model_dump_json()
                    .encode(),
                )
                write_private(connection_path, connection.model_dump_json().encode())
            finally:
                with_owner.close()
            operation = operation.model_copy(update={"phase": "selected"})
            _save(layout.root, operation)
            await _register(layout, "install")
            operation = operation.model_copy(update={"phase": "registered"})
            _save(layout.root, operation)
            report(_STARTING_MESSAGE)
            installed = operation.snapshot
            assert installed is not None
            deadline = time.monotonic() + _READINESS_WAIT_SECONDS
            while not await _serves(layout.root, installed):
                if time.monotonic() >= deadline:
                    raise ServiceReadinessPendingError(operation.operation_id)
                await asyncio.sleep(0.5)
            operation = operation.model_copy(update={"phase": "ready"})
            _save(layout.root, operation)
            return operation

        return await finish_runtime_work(asyncio.create_task(install()))
    finally:
        if lock is not None:
            lock.close()
        _close_locks(lifecycle_fences)


async def service_status() -> dict[str, str | bool]:
    """Distinguish historical setup completion from current management and integrity."""
    layout = owner_layout(connected_scope() or "user")
    operation = SetupOperation.model_validate_json(
        read_private(layout.root / "setup.json")
    )
    verified = operation.snapshot is not None and await asyncio.to_thread(
        _ready_installation,
        layout,
        operation.snapshot,
        service_bootstrap.current_base(),
    )
    available = await _observe(layout.root)
    return {
        "operation_id": operation.operation_id,
        "last_setup_phase": operation.phase,
        "registered_runtime_verified": verified,
        "management_available": available,
        "error_code": (
            "registration_or_integrity_unavailable"
            if not verified
            else "service_unavailable"
            if not available
            else "none"
        ),
    }


def _close_locks(locks: list[RuntimeLock]) -> None:
    for held in reversed(locks):
        held.close()
    locks.clear()


def _acquire_lifecycle_fences(
    configuration: Path, layout: OwnerLayout
) -> list[RuntimeLock]:
    """Serialize service setup and removal outside the deletable service root."""
    fences: list[RuntimeLock] = []
    try:
        fences.append(RuntimeLock(configuration / ".service-lifecycle", "setup.lock"))
        if layout.scope == "user":
            fences.append(
                RuntimeLock(
                    layout.root.parent / f".{layout.root.name}-lifecycle",
                    "setup.lock",
                )
            )
    except BaseException:
        _close_locks(fences)
        raise
    return fences


def _owned_child_directory(path: Path) -> bool:
    try:
        custody = examine(path)
    except FileNotFoundError:
        return False
    if custody.kind != "directory" or not custody.owned:
        raise ValueError("existing service state ownership differs")
    return True


def _try_acquire_all_service_locks(root: Path) -> list[RuntimeLock] | None:
    """Acquire and hold every service and installation lock under ``root``."""
    acquired: list[RuntimeLock] = []
    try:
        for name in (
            service_bootstrap.LIFETIME_LOCK,
            "manager.lock",
            "installer.lock",
        ):
            acquired.append(RuntimeLock(root, name))
        installations_dir = root / "installations"
        if not _owned_child_directory(installations_dir):
            return acquired
        for installation in sorted(installations_dir.iterdir()):
            try:
                custody = examine(installation)
            except FileNotFoundError:
                continue
            if custody.kind == "file":
                continue
            if custody.kind != "directory" or not custody.owned:
                raise ValueError("existing service state ownership differs")
            for name in ("manager.lock", "service.lock", "supervisor.lock"):
                acquired.append(RuntimeLock(installation, name))
            installer_dir = installation / "installer"
            if _owned_child_directory(installer_dir):
                acquired.append(RuntimeLock(installer_dir, "installer.lock"))
        return acquired
    except BlockingIOError:
        _close_locks(acquired)
        return None
    except BaseException:
        _close_locks(acquired)
        raise


def _acquire_quiesced_service_locks(
    root: Path, seconds: float
) -> list[RuntimeLock] | None:
    deadline = time.monotonic() + seconds
    while True:
        acquired = _try_acquire_all_service_locks(root)
        if acquired is not None:
            return acquired
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.25)


def _remove_connection_record(configuration: Path) -> bool:
    managed_dir = configuration / "managed-service"
    if not _owned_child_directory(managed_dir):
        return False
    connection_path = managed_dir / "connection.json"
    existed = connection_path.exists()
    remove_private(connection_path)
    with contextlib.suppress(OSError):
        managed_dir.rmdir()
    return existed


def _retire_and_remove_service_tree(
    root: Path,
    *,
    scope: ServiceScope,
    held_root_locks: list[RuntimeLock],
) -> bool:
    """Retire and delete ``root`` without exposing an unlocked live tree."""
    try:
        if not is_private_directory(root):
            raise ValueError("existing service state ownership differs")
    except FileNotFoundError:
        _close_locks(held_root_locks)
        return False
    if scope == "system":
        lock_names = {lock.path.name for lock in held_root_locks if lock.path.parent == root}
        entries = list(root.iterdir())
        for child in entries:
            if child.name in lock_names:
                continue
            if examine(child).kind == "directory":
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
        for held in reversed(held_root_locks):
            if held.path.parent == root:
                held.path.unlink(missing_ok=True)
            held.close()
        held_root_locks.clear()
        with contextlib.suppress(OSError):
            root.rmdir()
        return bool(entries) or not root.exists()
    retired = root.parent / f".{root.name}.removing-{uuid4().hex[:8]}"
    if sys.platform != "win32":
        # POSIX permits atomic directory rename while lock descriptors inside
        # ``root`` remain open, so no unlocked path ever exists at ``root``.
        os.replace(root, retired)
        with contextlib.suppress(OSError):
            sync_directory(root.parent)
        _close_locks(held_root_locks)
    else:
        # Windows requires handles inside ``root`` to close before rename; the
        # outer lifecycle fences remain held until ``retired`` is removed.
        _close_locks(held_root_locks)
        deadline = time.monotonic() + _REMOVE_DELETE_SECONDS
        while True:
            try:
                if not is_private_directory(root):
                    raise ValueError("existing service state ownership differs")
                os.replace(root, retired)
                break
            except FileNotFoundError:
                return True
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.25)
    deadline = time.monotonic() + _REMOVE_DELETE_SECONDS
    while True:
        try:
            shutil.rmtree(retired)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)


async def remove_service(
    scope: ServiceScope | None = None,
    report: Callable[[str], None] = _print_progress,
) -> dict[str, str | bool]:
    """Stop, unregister, and remove this account's local plugin service cleanly.

    Refuses root or borrowed authority, an attached live Skulk node, or a
    service bound to another Skulk configuration. Removes the OS unit or
    scheduled task, the local connection record, and the service state tree in
    an order that never leaves a stale connection profile behind.
    """
    if has_root_authority() or has_borrowed_identity():
        raise ServiceRemovalRefusedError(
            "run remove as the existing Skulk owner, not under sudo"
        )
    connected = connected_scope()
    if scope is not None and connected is not None and scope != connected:
        raise ServiceRemovalRefusedError(
            f"Skulk is connected to the {connected} plugin service"
        )
    resolved_scope: ServiceScope = scope or connected or "user"
    layout = owner_layout(resolved_scope)
    configuration = SKULK_CONFIG_HOME.resolve()
    connection_path = configuration / "managed-service" / "connection.json"
    try:
        previous = ServiceConnection.model_validate_json(read_private(connection_path))
    except FileNotFoundError:
        previous = None
    if previous is not None and Path(previous.manager_root) != layout.root:
        raise ServiceRemovalRefusedError(
            "Skulk already has a different local service profile"
        )
    try:
        if not is_private_directory(layout.root):
            raise ValueError("existing service state ownership differs")
        root_exists = True
    except FileNotFoundError:
        root_exists = False
    had_unit = await asyncio.to_thread(has_registered_service, layout)
    if not root_exists and previous is None and not had_unit:
        if sys.platform == "win32":
            # Task Scheduler queries cannot distinguish an absent task from an
            # unreadable one; verify authoritative absence before reporting clean.
            await finish_runtime_work(
                asyncio.create_task(_register(layout, "uninstall"))
            )
        return {
            "removed": False,
            "scope": resolved_scope,
        }
    lifecycle_fences = _acquire_lifecycle_fences(configuration, layout)
    held_root_locks: list[RuntimeLock] = []
    try:

        async def remove() -> dict[str, str | bool]:
            try:
                if not is_private_directory(layout.root):
                    raise ValueError("existing service state ownership differs")
                current_root_exists = True
            except FileNotFoundError:
                current_root_exists = False
            current_had_unit = await asyncio.to_thread(has_registered_service, layout)
            if not current_root_exists:
                if current_had_unit or layout.scope == "user":
                    await finish_runtime_work(
                        asyncio.create_task(_register(layout, "uninstall"))
                    )
                removed_connection = await asyncio.to_thread(
                    _remove_connection_record, configuration
                )
                return {
                    "removed": bool(current_had_unit or removed_connection),
                    "scope": resolved_scope,
                }
            held_root_locks.append(RuntimeLock(layout.root, "setup.lock"))
            try:
                operation = SetupOperation.model_validate_json(
                    read_private(layout.root / "setup.json")
                )
            except FileNotFoundError:
                operation = None
            if (
                operation is not None
                and operation.configuration_directory != str(configuration)
            ):
                raise ServiceRemovalRefusedError(
                    "this service is already bound to another Skulk configuration"
                )
            try:
                settings = HostSettings.model_validate_json(
                    read_private(layout.root / "host.json")
                )
            except FileNotFoundError:
                settings = None
            if (
                operation is not None
                and settings is not None
                and settings.profile_id is not None
                and operation.profile_id != settings.profile_id
            ):
                raise ValueError("setup profile differs from service identity")
            profile_id = (
                operation.profile_id
                if operation is not None
                else settings.profile_id
                if settings is not None
                else None
            )
            if (
                previous is not None
                and profile_id is not None
                and previous.profile_id != profile_id
            ):
                raise ServiceRemovalRefusedError(
                    "Skulk already has a different local service profile"
                )
            try:
                held_root_locks.append(RuntimeLock(layout.root, "attachment.lock"))
            except BlockingIOError:
                raise ServiceRemovalRefusedError(
                    "stop Skulk before removing the plugin service"
                ) from None
            report("Stopping and unregistering the plugin service...")
            if current_had_unit or layout.scope == "user":
                await finish_runtime_work(
                    asyncio.create_task(_register(layout, "uninstall"))
                )
            quiesced = await asyncio.to_thread(
                _acquire_quiesced_service_locks, layout.root, _REMOVE_QUIESCE_SECONDS
            )
            if quiesced is None:
                raise ServiceRemovalRefusedError(
                    "a plugin process is still stopping; wait a moment and rerun remove"
                )
            held_root_locks.extend(quiesced)
            report("Removing local plugin service state...")
            removed_connection = await asyncio.to_thread(
                _remove_connection_record, configuration
            )
            removed_tree = await asyncio.to_thread(
                _retire_and_remove_service_tree,
                layout.root,
                scope=resolved_scope,
                held_root_locks=held_root_locks,
            )
            return {
                "removed": bool(current_had_unit or removed_connection or removed_tree),
                "scope": resolved_scope,
            }

        return await finish_runtime_work(asyncio.create_task(remove()))
    finally:
        _close_locks(held_root_locks)
        _close_locks(lifecycle_fences)


class _ServiceArguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.action: str = ""
        self.setup_arguments: list[str] = []


class _InstallArguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.plugin_id: str | None = None
        self.bundle_id: str | None = None
        self.sequence: int | None = None
        self.platform: str | None = None


def _install_arguments(remaining: list[str]) -> _InstallArguments:
    """Parse ``install-plugin [MANAGED_ID] [--from-catalog BUNDLE [--sequence N] [--platform FAMILY]]``."""
    parser = argparse.ArgumentParser(
        prog="skulk-plugin-service install-plugin",
        description="Guided installation from a configured source, or from a listing in the host's signed catalog.",
    )
    parser.add_argument(
        "plugin_id",
        nargs="?",
        help="installation to resume or upgrade; omitted registers a new one",
    )
    parser.add_argument(
        "--from-catalog",
        dest="bundle_id",
        metavar="BUNDLE_ID",
        help="install the listed release of this bundle: the catalog supplies the feed and publisher",
    )
    parser.add_argument(
        "--sequence",
        type=int,
        help="a listed sequence instead of the newest that fits this host",
    )
    parser.add_argument(
        "--platform",
        help="the listed artifact family instead of the host's own match",
    )
    arguments = _InstallArguments()
    _ = parser.parse_args(remaining, namespace=arguments)
    if arguments.bundle_id is None and (
        arguments.sequence is not None or arguments.platform is not None
    ):
        raise ValueError("--sequence and --platform select a catalog listing")
    return arguments


def read_hidden_credential(prompt: str) -> str:
    """Refuse a terminal that cannot disable echo before reading a credential."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass(prompt)


def main() -> None:
    """Run one explicit local setup command; remote management never invokes sudo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "setup",
            "remove",
            "status",
            "manage",
            "setup-plugin",
            "manage-plugin",
            "install-plugin",
            "purge-plugin",
            "catalog",
        ),
    )
    parser.add_argument("setup_arguments", nargs=argparse.REMAINDER)
    arguments = _ServiceArguments()
    _ = parser.parse_args(namespace=arguments)
    try:
        remaining = TypeAdapter[list[str]](list[str]).validate_python(
            arguments.setup_arguments
        )
        action = TypeAdapter[str](str).validate_python(arguments.action)
        if action == "install-plugin":
            if (
                has_root_authority()
                or has_borrowed_identity()
                or not sys.stdin.isatty()
            ):
                raise ValueError(
                    "guided installation requires the nonroot owner terminal"
                )
            options = _install_arguments(remaining)
            connection = ServiceConnection.model_validate_json(
                read_private(
                    SKULK_CONFIG_HOME / "managed-service/connection.json", 8192
                )
            )

            async def install() -> None:
                async def request(value: ManagerRequest) -> dict[str, JsonValue]:
                    return await manager_request(Path(connection.manager_root), value)

                def output(message: str) -> None:
                    print(message, flush=True)

                installer = TerminalInstaller(
                    request, input, read_hidden_credential, output
                )
                if options.bundle_id is not None:
                    _ = await installer.run_from_catalog(
                        options.bundle_id,
                        sequence=options.sequence,
                        platform=options.platform,
                        plugin_id=options.plugin_id,
                    )
                else:
                    _ = await installer.run(options.plugin_id)

            asyncio.run(install())
            return
        if action in {"setup-plugin", "manage-plugin"}:
            if not remaining:
                raise ValueError("plugin command requires an installed plugin ID")
            fields = remaining[1:]
            if fields[:1] == ["--"]:
                fields = fields[1:]
            command = (
                setup_installed_plugin
                if action == "setup-plugin"
                else manage_installed_plugin
            )
            asyncio.run(command(remaining[0], tuple(fields)))
            return
        if action == "purge-plugin":
            # The explicit end of an uninstall: the installation leaves the
            # inventory with everything it retained. Refused for a live one.
            if has_root_authority():
                raise ValueError("plugin management requires the nonroot service owner")
            if len(remaining) != 1:
                raise ValueError("purge-plugin takes exactly one installed plugin ID")
            connection = ServiceConnection.model_validate_json(
                read_private(
                    SKULK_CONFIG_HOME / "managed-service" / "connection.json", 8192
                )
            )
            reply = asyncio.run(
                manager_request(
                    Path(connection.manager_root),
                    InstallationRequest(action="purge", plugin_id=remaining[0]),
                )
            )
            if set(reply) != {"result"}:
                print(
                    "Purge refused: the installation must be uninstalled, with no "
                    "operation or release download under way.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            print(json.dumps(reply["result"]))
            return
        if action == "setup" and remaining == ["--system"]:
            # The explicit opt-in for a service that also runs with nobody
            # logged in; registering it asks for one local elevation.
            operation = asyncio.run(setup_service("system"))
            print(
                json.dumps(
                    {"operation_id": operation.operation_id, "phase": operation.phase}
                )
            )
            return
        if action == "remove" and remaining == ["--system"]:
            print(json.dumps(asyncio.run(remove_service("system"))))
            return
        if remaining:
            raise ValueError("this service action accepts no additional arguments")
        if action == "setup":
            operation = asyncio.run(setup_service())
            print(
                json.dumps(
                    {"operation_id": operation.operation_id, "phase": operation.phase}
                )
            )
        elif action == "remove":
            print(json.dumps(asyncio.run(remove_service())))
        elif action == "catalog":
            if has_root_authority():
                raise ValueError("plugin management requires the nonroot service owner")
            connection = ServiceConnection.model_validate_json(
                read_private(
                    SKULK_CONFIG_HOME / "managed-service" / "connection.json", 8192
                )
            )
            reply = asyncio.run(
                manager_request(
                    Path(connection.manager_root),
                    CatalogRequest(action="read_catalog"),
                )
            )
            listing = reply.get("result")
            if set(reply) != {"result"} or not isinstance(listing, dict):
                # A refused read fails the command with its own sentence: an
                # unconfigured, unreachable or refused catalog must not look
                # like an empty listing, and protocol and catalog refusals are
                # named with the one sentence every surface uses rather than
                # the generic failure the outer handler prints.
                catalog_refused = catalog_refusal(reply)
                kind, offered, accepted = (
                    reply.get("kind"),
                    reply.get("offered"),
                    reply.get("accepted"),
                )
                if (
                    reply.get("error") == "release_protocol_unsupported"
                    and isinstance(kind, str)
                    and isinstance(offered, int)
                    and isinstance(accepted, list)
                ):
                    print(
                        protocol_refusal_sentence(
                            kind,
                            offered,
                            tuple(item for item in accepted if isinstance(item, int)),
                        ),
                        file=sys.stderr,
                    )
                elif catalog_refused is not None:
                    print(
                        catalog_refusal_sentence(
                            catalog_refused.code, catalog_refused.status
                        ),
                        file=sys.stderr,
                    )
                else:
                    print(
                        "The plugin manager refused the catalog read. Check that "
                        "the plugin service is running, then retry.",
                        file=sys.stderr,
                    )
                raise SystemExit(1)
            # Either reply shape (a manager mid-reload answers with the bare
            # review). A read that deferred followers sets the manager's retry
            # flag, which the node reads and renews within five minutes.
            print(
                json.dumps(
                    CatalogRead.from_reply(listing).review.model_dump(mode="json"),
                    indent=2,
                )
            )
        elif action == "manage":
            if has_root_authority():
                raise ValueError("plugin management requires the nonroot service owner")
            connection = ServiceConnection.model_validate_json(
                read_private(
                    SKULK_CONFIG_HOME / "managed-service" / "connection.json", 8192
                )
            )
            raw = sys.stdin.buffer.read(16385)
            if len(raw) > 16384:
                raise ValueError("management request exceeds bound")
            request = MANAGER_REQUEST.validate_json(raw)
            print(
                json.dumps(
                    asyncio.run(manager_request(Path(connection.manager_root), request))
                )
            )
        else:
            print(json.dumps(asyncio.run(service_status())))
    except ServiceReadinessPendingError as error:
        print(
            json.dumps(
                {
                    "operation_id": error.operation_id,
                    "phase": "registered",
                    "error_code": "service_readiness_pending",
                }
            )
        )
        print(
            "System service registered; management readiness is still pending. "
            "Inspect skulk-plugin-service status. Once runtime verification and "
            "management availability pass, rerun the same setup command to finish "
            "this operation without restarting the service or requesting sudo.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    except ServiceRemovalRefusedError as error:
        print(f"Plugin service removal refused: {error}.", file=sys.stderr)
        raise SystemExit(1) from None
    except (EOFError, KeyboardInterrupt):
        print(
            "Terminal closed. Accepted local operations remain recorded; inspect retained status before retrying. For guided installation, use the printed resume command.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    except (OSError, ValueError, TimeoutError, sqlite3.Error, getpass.GetPassWarning):
        print(
            "Guided installation incomplete. Use the printed resume command with its installation ID; inspect retained status before recovery."
            if arguments.action == "install-plugin"
            else "Plugin service command incomplete. Rerun the same local command with the qualified Skulk environment; inspect protected setup and OS service status.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
