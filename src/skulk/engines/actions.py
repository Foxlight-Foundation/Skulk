"""The three changes a person may make to an engine package on one node.

Activate makes an installed build the one new launches use, roll back returns
to the build that was active before, and remove deletes one build or the whole
package. Each is a change to the node's own packages folder, made by that
node's worker, which is the only thing that knows what is running there.

Nothing here installs anything, starts an engine or touches a running one. A
launch that is already running keeps the build it was started from, which is
why a build something still runs on cannot be removed.
"""

from collections.abc import Callable, Container
from pathlib import Path
from typing import Final, Literal, final

from skulk.engines.inventory import engine_build_fit_refusal
from skulk.engines.on_demand import (
    check_installed_build_not_revoked,
    retained_engine_trust_or_none,
)
from skulk.extensions.capability_store import StoreTrustClient
from skulk.provisioning.engine_install import (
    ENGINE_PACKAGES_DIR,
    InstalledEngine,
    activate_engine_generation,
    active_engine_generation,
    installed_engine_generation,
    remove_engine_generation,
    remove_engine_package,
    rollback_engine,
    rollback_engine_generation,
)
from skulk.provisioning.engine_packages import (
    EngineLane,
    EnginePackageRefusedError,
)
from skulk.shared.backends import (
    engine_packages_disabled,
    engine_packages_off_phrase,
)
from skulk.shared.types.engine_packages import EnginePackageAction

EngineActionRefusalCode = Literal[
    "active_build_changed",
    "pin_conflict",
    "pin_revision_conflict",
    "pin_limit_reached",
    "pin_operation_in_progress",
    "operation_id_conflict",
    "too_many_operations",
    "node_unavailable",
    "autoprovision_disabled",
    "host_unsupported",
    "build_mismatch",
    "change_failed",
]
"""Typed refusal codes for guarded engine package actions, updates and pins."""


@final
class EngineActionRefusedError(Exception):
    """A guarded engine package action or update was refused with a typed code."""

    def __init__(self, code: EngineActionRefusalCode, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code: Final[EngineActionRefusalCode] = code
        self.message: Final = message


def _require_runnable(
    installed: InstalledEngine,
    engine_id: str,
    lane: EngineLane,
    *,
    trust_client: StoreTrustClient | None = None,
) -> None:
    """Refuse a build that is revoked, misplaced or unfit for this Skulk."""
    claims = installed.claims
    if claims.engine_id != engine_id or claims.lane != lane:
        raise EnginePackageRefusedError(
            "installation_damaged",
            "that build belongs to another engine or accelerator class",
        )
    check_installed_build_not_revoked(
        installed, retained_engine_trust_or_none(trust_client)
    )
    unfit = engine_build_fit_refusal(claims)
    if unfit is not None:
        raise EnginePackageRefusedError(
            unfit, "this Skulk version cannot run that build"
        )


def change_engine_package(
    engine_id: str,
    lane: EngineLane,
    action: EnginePackageAction,
    build: str | None,
    *,
    builds_in_use: Container[str],
    root: Path = ENGINE_PACKAGES_DIR,
    expected_active_build: str | None = None,
    require_expected_active_build: bool = False,
    pinned_build: str | None = None,
    authorize_commit: Callable[[InstalledEngine | None], None] | None = None,
    trust_client: StoreTrustClient | None = None,
) -> str | None:
    """Activate, roll back or remove an engine package build on this node.

    The optional authorization runs under the lane lock. Removal passes
    ``None`` because a damaged lane may have no readable active generation.

    Returns:
        The newly committed active build digest for ``activate`` or ``rollback``,
        or ``None`` for ``remove``.
    """
    if engine_packages_disabled():
        raise EnginePackageRefusedError(
            "packages_disabled",
            f"engine packages are turned off on this node ({engine_packages_off_phrase()})",
        )
    missing = EnginePackageRefusedError(
        "generation_missing", "that engine build is not installed on this node"
    )
    in_use = EnginePackageRefusedError(
        "generation_in_use", "a model is running on that engine build"
    )
    check_expected = (
        expected_active_build is not None or require_expected_active_build
    )
    if authorize_commit and not check_expected and action == "activate":
        expected_active_build = active_engine_generation(engine_id, lane, root=root)
        check_expected = True
    if action == "activate":
        if build is None:
            raise missing
        if check_expected:
            current_active = active_engine_generation(engine_id, lane, root=root)
            if current_active != expected_active_build:
                raise EngineActionRefusedError(
                    "active_build_changed",
                    "the active engine build changed before activation",
                )
        if pinned_build is not None and build != pinned_build:
            raise EngineActionRefusedError(
                "pin_conflict",
                "this engine lane is pinned to another build",
            )
        installed = installed_engine_generation(engine_id, lane, build, root=root)
        _require_runnable(
            installed,
            engine_id,
            lane,
            trust_client=trust_client,
        )

        def _activate_guard(current_active: str | None, new_active: str) -> None:
            if check_expected and current_active != expected_active_build:
                raise EngineActionRefusedError(
                    "active_build_changed",
                    "the active engine build changed before activation",
                )
            if pinned_build is not None and new_active != pinned_build:
                raise EngineActionRefusedError(
                    "pin_conflict",
                    "this engine lane is pinned to another build",
                )

            if authorize_commit:
                authorize_commit(installed)

        committed = activate_engine_generation(
            engine_id,
            lane,
            build,
            root=root,
            before_commit=_activate_guard,
        )
        return committed.digest
    if action == "rollback":
        current_active = active_engine_generation(engine_id, lane, root=root)
        if check_expected and current_active != expected_active_build:
            raise EngineActionRefusedError(
                "active_build_changed",
                "the active engine build changed before rollback",
            )
        if not check_expected and build is not None and build == current_active:
            if pinned_build is not None and build != pinned_build:
                raise EngineActionRefusedError(
                    "pin_conflict",
                    "this engine lane is pinned to another build",
                )
            if authorize_commit:
                authorize_commit(
                    installed_engine_generation(engine_id, lane, build, root=root)
                )
            return build
        if authorize_commit and not check_expected:
            expected_active_build = current_active
            check_expected = True
        earlier = rollback_engine_generation(engine_id, lane, root=root)
        if earlier is None or (build is not None and build != earlier):
            raise EnginePackageRefusedError(
                "generation_missing", "there is no such earlier build to return to"
            )
        if pinned_build is not None and earlier != pinned_build:
            raise EngineActionRefusedError(
                "pin_conflict",
                "this engine lane is pinned to another build",
            )
        installed = installed_engine_generation(engine_id, lane, earlier, root=root)
        _require_runnable(
            installed,
            engine_id,
            lane,
            trust_client=trust_client,
        )

        def _rollback_guard(current_active: str | None, new_active: str) -> None:
            if check_expected and current_active != expected_active_build:
                raise EngineActionRefusedError(
                    "active_build_changed",
                    "the active engine build changed before rollback",
                )
            if build is not None and new_active != build:
                raise EnginePackageRefusedError(
                    "generation_missing",
                    "there is no such earlier build to return to",
                )
            if pinned_build is not None and new_active != pinned_build:
                raise EngineActionRefusedError(
                    "pin_conflict",
                    "this engine lane is pinned to another build",
                )
            if new_active != earlier:
                if authorize_commit:
                    raise EngineActionRefusedError(
                        "active_build_changed", "Rollback source changed"
                    )
                _require_runnable(
                    installed_engine_generation(
                        engine_id, lane, new_active, root=root
                    ),
                    engine_id,
                    lane,
                    trust_client=trust_client,
                )

            if authorize_commit:
                authorize_commit(installed)

        committed = rollback_engine(
            engine_id,
            lane,
            root=root,
            before_commit=_rollback_guard,
            already_active_target=None if check_expected else build,
        )
        return committed.digest

    def authorize_removal(generations: tuple[str, ...]) -> None:
        if any(digest in builds_in_use for digest in generations):
            raise in_use
        if (
            check_expected
            and active_engine_generation(engine_id, lane, root=root)
            != expected_active_build
        ):
            raise EngineActionRefusedError(
                "active_build_changed", "The active build changed before removal."
            )
        if authorize_commit:
            authorize_commit(None)

    if build is not None:
        if build in builds_in_use:
            raise in_use
        remove_engine_generation(
            engine_id, lane, build, root=root, before_remove=authorize_removal
        )
    else:
        remove_engine_package(
            engine_id, lane, root=root, before_remove=authorize_removal
        )
    return None
