"""What a node reports about the engine packages it holds."""

from pathlib import Path

import pytest

from skulk.engines import inventory as inventory_module
from skulk.engines import on_demand
from skulk.engines.inventory import (
    EnginePackageReport,
    installed_engine_for_backend,
    node_engine_package_report,
    read_engine_package_inventory,
)
from skulk.engines.tests.package_fixtures import install_test_package
from skulk.extensions.runtime_artifacts import RuntimeTrust
from skulk.provisioning.engine_install import activate_engine_generation
from skulk.provisioning.engine_packages import EnginePackageRefusedError
from skulk.shared.backends import ENGINE_PACKAGES_DISABLE_ENV
from skulk.worker.runner.bootstrap import installed_engine_package


def test_a_node_without_packages_reports_nothing(tmp_path: Path) -> None:
    """No packages root, or an empty one, is an empty inventory."""
    assert read_engine_package_inventory(root=tmp_path / "absent").active == {}
    (tmp_path / "packages").mkdir()
    inventory = read_engine_package_inventory(root=tmp_path / "packages")
    assert inventory.active == {} and inventory.unusable == ()


def test_only_an_active_generation_is_offered(tmp_path: Path) -> None:
    """An installed generation is not offered until it is activated."""
    packages = tmp_path / "packages"
    waiting = install_test_package(tmp_path, packages, activate=False)
    inventory = read_engine_package_inventory(root=packages)
    assert inventory.active == {} and inventory.unusable == ()
    assert (
        installed_engine_for_backend(
            waiting.claims.backend_tag, waiting.digest, root=packages
        )
        is None
    )

    # Rebuilding the archive could change its gzip timestamp and signed digest.
    active = activate_engine_generation(
        waiting.claims.engine_id, waiting.claims.lane, waiting.digest, root=packages
    )
    assert active.digest == waiting.digest
    inventory = read_engine_package_inventory(root=packages)
    assert inventory.builds == {"tensorfold-rocm": active.digest}
    assert inventory.unusable == ()


def test_lanes_of_one_engine_are_offered_separately(tmp_path: Path) -> None:
    """Each lane has its own active generation and its own backend tag."""
    packages = tmp_path / "packages"
    rocm = install_test_package(tmp_path, packages, lane="rocm")
    cuda = install_test_package(tmp_path, packages, lane="cuda")
    assert read_engine_package_inventory(root=packages).builds == {
        "tensorfold-rocm": rocm.digest,
        "tensorfold-cuda": cuda.digest,
    }


def test_a_damaged_active_generation_is_reported_not_offered(tmp_path: Path) -> None:
    """A lost file withdraws the backend and says why."""
    packages = tmp_path / "packages"
    installed = install_test_package(tmp_path, packages)
    installed.adapter.unlink()

    inventory = read_engine_package_inventory(root=packages)

    assert inventory.active == {}
    assert [
        (entry.engine_id, entry.lane, entry.reason) for entry in inventory.unusable
    ] == [("foxlight.tensorfold", "rocm", "installation_damaged")]


def test_a_tag_claimed_by_two_engines_is_offered_by_neither(tmp_path: Path) -> None:
    """Two publishers' engines with one name cannot both own a backend tag."""
    packages = tmp_path / "packages"
    first = install_test_package(tmp_path, packages, engine_id="foxlight.tensorfold")
    install_test_package(tmp_path, packages, engine_id="another.tensorfold")

    inventory = read_engine_package_inventory(root=packages)

    assert inventory.active == {}
    assert (
        installed_engine_for_backend(
            first.claims.backend_tag, first.digest, root=packages
        )
        is None
    )
    assert sorted((entry.engine_id, entry.reason) for entry in inventory.unusable) == [
        ("another.tensorfold", "backend_tag_ambiguous"),
        ("foxlight.tensorfold", "backend_tag_ambiguous"),
    ]


def test_a_package_cannot_take_a_built_in_engines_tag(tmp_path: Path) -> None:
    """A package named after a built-in engine never replaces that engine."""
    packages = tmp_path / "packages"
    install_test_package(
        tmp_path, packages, engine_id="foxlight.llama_server", lane="cuda"
    )

    inventory = read_engine_package_inventory(root=packages)

    assert inventory.active == {}
    assert [entry.reason for entry in inventory.unusable] == ["backend_tag_ambiguous"]


def test_directories_that_are_not_packages_are_ignored(tmp_path: Path) -> None:
    """Stray directories under the packages root are neither offered nor reported."""
    packages = tmp_path / "packages"
    installed = install_test_package(tmp_path, packages)
    (packages / "Not A Package").mkdir()
    (packages / "foxlight.tensorfold" / "quantum").mkdir()

    inventory = read_engine_package_inventory(root=packages)

    assert inventory.builds == {"tensorfold-rocm": installed.digest}
    assert inventory.unusable == ()


def test_a_stamped_placement_keeps_its_own_generation(tmp_path: Path) -> None:
    """Activating a newer generation does not move a placement stamped with an older one."""
    packages = tmp_path / "packages"
    first = install_test_package(tmp_path, packages, generation=1)
    second = install_test_package(tmp_path, packages, generation=2)
    assert first.digest != second.digest
    tag = "tensorfold-rocm"

    stamped = installed_engine_for_backend(tag, first.digest, root=packages)
    unstamped = installed_engine_for_backend(tag, None, root=packages)

    assert stamped is not None and stamped.digest == first.digest
    assert unstamped is not None and unstamped.digest == second.digest


def test_stamped_bootstrap_checks_revocation_of_the_exact_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Revocation denies only the affected generation of an otherwise healthy lane."""
    root = tmp_path / "packages"
    old = install_test_package(tmp_path, root, generation=1)
    new = install_test_package(tmp_path, root, generation=2)
    tag = old.claims.backend_tag
    trust = RuntimeTrust(
        revision=1,
        expires_at=2_000_000_000,
        publishers={old.claims.publisher: "a" * 64},
        revoked_artifacts=(new.digest,),
    )
    monkeypatch.setattr(on_demand, "retained_engine_trust_or_none", lambda: trust)
    assert installed_engine_package(tag, None, packages_root=root) is None
    retained = installed_engine_package(tag, old.digest, packages_root=root)
    assert retained and retained.digest == old.digest
    trust = trust.model_copy(update={"revoked_artifacts": (old.digest,)})
    assert read_engine_package_inventory(root=root).builds[tag] == new.digest
    with pytest.raises(RuntimeError, match="artifact_revoked"):
        installed_engine_package(tag, old.digest, packages_root=root)


@pytest.mark.parametrize(
    ("protocol", "python_requires", "reason"),
    [
        ((3, 4), ">=3.12", "protocol_unsupported"),
        ((1, 2), ">=99", "adapter_python_unsupported"),
    ],
)
def test_stamped_bootstrap_rejects_unfit_retained_build(
    tmp_path: Path, protocol: tuple[int, int], python_requires: str, reason: str
) -> None:
    """A runnable active generation cannot supply a retained build's host fit."""
    root = tmp_path / "packages"
    old = install_test_package(
        tmp_path, root, protocol=protocol, python_requires=python_requires
    )
    new = install_test_package(tmp_path, root, generation=2)
    tag = new.claims.backend_tag
    assert read_engine_package_inventory(root=root).builds[tag] == new.digest
    with pytest.raises(RuntimeError, match=reason):
        installed_engine_package(tag, old.digest, packages_root=root)


def test_retained_stamp_cannot_cross_publisher_or_use_damaged_files(
    tmp_path: Path,
) -> None:
    """Reject a moved generation even if a different publisher uses the same tag."""
    root = tmp_path / "packages"
    other = install_test_package(
        tmp_path, root, engine_id="other.tensorfold", activate=False
    )
    old = install_test_package(tmp_path, root)
    new = install_test_package(tmp_path, root, generation=2)
    other.root.rename(new.root.parent / other.digest)
    old.adapter.unlink()
    for digest in (other.digest, old.digest):
        with pytest.raises(EnginePackageRefusedError, match="installation_damaged"):
            installed_engine_for_backend(new.claims.backend_tag, digest, root=root)


def test_an_unknown_stamp_or_tag_finds_nothing(tmp_path: Path) -> None:
    """A removed generation, a malformed stamp and an unheld tag all return nothing."""
    packages = tmp_path / "packages"
    install_test_package(tmp_path, packages)
    tag = "tensorfold-rocm"

    assert installed_engine_for_backend(tag, "f" * 64, root=packages) is None
    assert installed_engine_for_backend(tag, "../../outside", root=packages) is None
    assert installed_engine_for_backend("tensorfold-cuda", None, root=packages) is None


def test_packages_turned_off_report_nothing_whatever_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A good package and a damaged one both vanish; clearing the switch brings them back."""
    packages = tmp_path / "packages"
    good = install_test_package(tmp_path, packages)
    damaged = install_test_package(tmp_path, packages, lane="cuda")
    damaged.adapter.unlink()
    tag = "tensorfold-rocm"
    before = read_engine_package_inventory(root=packages)
    assert before.builds == {tag: good.digest} and len(before.unusable) == 1

    monkeypatch.setenv(ENGINE_PACKAGES_DISABLE_ENV, "1")
    empty = read_engine_package_inventory(root=tmp_path / "absent")
    turned_off = read_engine_package_inventory(root=packages)

    # Exactly what a node with no packages reports.
    assert turned_off == empty
    assert turned_off.active == {} and turned_off.unusable == ()
    assert installed_engine_for_backend(tag, None, root=packages) is None
    assert installed_engine_for_backend(tag, good.digest, root=packages) is None

    monkeypatch.delenv(ENGINE_PACKAGES_DISABLE_ENV)
    assert read_engine_package_inventory(root=packages) == before


def test_the_cluster_setting_turns_packages_off_like_the_launch_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = tmp_path / "packages"
    node = tmp_path / "node"
    node.mkdir()
    good = install_test_package(tmp_path, packages)
    tag = "tensorfold-rocm"
    monkeypatch.delenv(ENGINE_PACKAGES_DISABLE_ENV, raising=False)
    monkeypatch.chdir(node)
    before = read_engine_package_inventory(root=packages)
    assert before.builds == {tag: good.digest}

    _ = (node / "skulk.yaml").write_text("engines:\n  packages_enabled: false\n")
    turned_off = read_engine_package_inventory(root=packages)

    assert turned_off.active == {} and turned_off.unusable == ()
    assert installed_engine_for_backend(tag, good.digest, root=packages) is None

    _ = (node / "skulk.yaml").write_text("engines:\n  packages_enabled: true\n")
    assert read_engine_package_inventory(root=packages) == before


@pytest.mark.parametrize("value", ["", "0", "true", "yes", "on", "2"])
def test_only_the_value_one_turns_packages_off(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = tmp_path / "packages"
    good = install_test_package(tmp_path, packages)

    monkeypatch.setenv(ENGINE_PACKAGES_DISABLE_ENV, value)

    assert read_engine_package_inventory(root=packages).builds == {
        "tensorfold-rocm": good.digest
    }


def test_a_package_this_build_can_no_longer_run_is_reported_not_offered(
    tmp_path: Path,
) -> None:
    """Skulk and its interpreter can change under an installed package."""
    packages = tmp_path / "packages"
    install_test_package(tmp_path, packages)
    install_test_package(tmp_path, packages, lane="cuda", protocol=(3, 4))

    def reasons(
        *, skulk_version: str | None = None, python_version: str | None = None
    ) -> dict[str, str]:
        found = read_engine_package_inventory(
            root=packages, skulk_version=skulk_version, python_version=python_version
        )
        return {entry.lane: entry.reason for entry in found.unusable}

    now = read_engine_package_inventory(root=packages)
    assert set(now.active) == {"tensorfold-rocm"}
    assert reasons() == {"cuda": "protocol_unsupported"}
    assert reasons(skulk_version="1.9.0") == {
        "rocm": "skulk_version_unsupported",
        "cuda": "skulk_version_unsupported",
    }
    assert reasons(python_version="3.11.9")["rocm"] == "adapter_python_unsupported"
    assert (
        read_engine_package_inventory(root=packages, python_version="3.11.9").active
        == {}
    )


def test_the_node_report_names_builds_and_problems_without_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = tmp_path / "packages"
    good = install_test_package(tmp_path, packages)
    damaged = install_test_package(tmp_path, packages, lane="cuda")
    damaged.adapter.unlink()

    report = node_engine_package_report(root=packages)

    assert report.builds == {"tensorfold-rocm": good.digest}
    # The memory the held build's signed manifest declares, for admission.
    assert report.overhead_bytes == {
        "tensorfold-rocm": good.claims.conservative_overhead_bytes
    }
    assert report.problems == ("foxlight.tensorfold (cuda): installation_damaged",)
    assert str(tmp_path) not in "".join(report.problems)
    # No packages, and packages turned off, give the same empty report.
    nothing = node_engine_package_report(root=tmp_path / "absent")
    assert nothing == EnginePackageReport({}, {}, ())
    monkeypatch.setenv(ENGINE_PACKAGES_DISABLE_ENV, "1")
    assert node_engine_package_report(root=packages) == nothing


def test_the_node_report_lists_each_held_lane_for_the_engines_report(
    tmp_path: Path,
) -> None:
    """Active and unusable lanes are both listed, with their builds and no path."""
    packages = tmp_path / "packages"
    first = install_test_package(tmp_path, packages, generation=1)
    second = install_test_package(tmp_path, packages, generation=2)
    damaged = install_test_package(tmp_path, packages, lane="cuda")
    damaged.adapter.unlink()

    cuda, rocm = node_engine_package_report(root=packages).packages

    assert rocm.status == "active"
    assert rocm.engine_id == "foxlight.tensorfold"
    assert rocm.backend_tag == "tensorfold-rocm"
    assert rocm.build == second.digest
    assert rocm.generation == 2
    assert rocm.engine_version == second.claims.engine_version
    assert rocm.publisher == second.claims.publisher
    assert set(rocm.installed_builds) == {first.digest, second.digest}
    assert rocm.rollback_build == first.digest
    assert rocm.overhead_bytes == second.claims.conservative_overhead_bytes
    assert rocm.problem is None
    assert cuda.status == "unusable"
    assert cuda.backend_tag == "tensorfold-cuda"
    assert cuda.problem == "installation_damaged"
    assert cuda.build is None
    assert cuda.installed_builds == (damaged.digest,)
    assert str(tmp_path) not in rocm.model_dump_json() + cuda.model_dump_json()


def test_an_unreadable_packages_folder_offers_nothing_and_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A problem with an optional package must not stop a node from starting."""

    def unreadable(**_keywords: object) -> None:
        raise PermissionError(13, "denied", str(tmp_path / "secret"))

    monkeypatch.setattr(inventory_module, "read_engine_package_inventory", unreadable)

    report = node_engine_package_report(root=tmp_path)

    assert report.builds == {}
    assert report.overhead_bytes == {}
    assert report.problems == ("the engine packages folder could not be read",)
