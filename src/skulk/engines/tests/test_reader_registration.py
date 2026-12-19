"""Election, upgrade, withdrawal and delayed telemetry on the public reader path."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from skulk.engines.compatibility import node_conditions_for_backend
from skulk.engines.profile_authority import PROFILE_READER, reader_deadline
from skulk.engines.tests.test_profile_dispatch import register_test_reader
from skulk.engines.worker_observation import readiness_deadline
from skulk.shared import profile_readers
from skulk.shared.topology import Topology
from skulk.shared.types.common import NodeId, SessionId
from skulk.shared.types.profiling import NodeResources
from skulk.shared.types.telemetry import NodeTelemetry, TelemetryView

_A = NodeId("api")
_B = NodeId("worker")
_C = NodeId("observer")
_NOW = 1_800_000_000
_ROW = NodeResources(
    backends=frozenset(), hardware_classes=frozenset({"provider", "reservation"})
)
_ADMIN = _ROW.model_copy(update={"participation": "management"})


def _topology(*nodes: NodeId) -> Topology:
    topology = Topology()
    for node in nodes:
        topology.add_node(node)
    return topology


def _apply(
    view: TelemetryView, node: NodeId, row: NodeResources, now: int = _NOW
) -> None:
    message = NodeTelemetry(node_id=node, info=row)
    # Only the opaque class travels on the telemetry wire.
    parsed = NodeTelemetry.model_validate_json(message.model_dump_json(by_alias=True))
    assert isinstance(parsed.info, NodeResources)
    assert parsed.info.reader_roster is None
    view.apply(parsed, received_at=datetime.fromtimestamp(now, timezone.utc))


@pytest.mark.parametrize(
    ("release", "runtime"),
    [
        ("", "2.6.1"),
        ("2.6.0", "2.6.0"),
        ("2.6.1", "2.6.0"),
        ("2.6.1rc1", "2.6.1rc1"),
        ("2.6.1", "2.7.0"),
        ("3.0.0", "3.0.0"),
        ("2.6.1", "2.6.1+partial"),
    ],
)
def test_opt_in_requires_exact_final_reader(
    monkeypatch: pytest.MonkeyPatch, release: str, runtime: str
) -> None:
    """Permit only an explicitly selected final runtime with a distinct version."""
    view = register_test_reader(monkeypatch, _A, _ROW, _NOW)
    monkeypatch.setenv("SKULK_ENGINE_PROFILE_VERSION", release)
    monkeypatch.setattr(profile_readers, "get_skulk_version", lambda: runtime)
    assert view.profile_readers.advertise(_A, _ROW) is _ROW
    assert reader_deadline(_topology(_A), view.node_resources, _NOW) is None


def test_memory_identity_token_and_resource_each_expire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent a fresh heartbeat from extending any older readiness evidence."""
    view = register_test_reader(monkeypatch, _A, _ROW, _NOW)
    t = _topology(_A)
    roster = view.profile_readers
    row = view.node_resources[_A]
    assert row.hardware_classes >= _ROW.hardware_classes | {PROFILE_READER}
    assert readiness_deadline(t, view, _A, _NOW) == _NOW + 60
    _apply(view, _A, row, _NOW + 45)
    assert readiness_deadline(t, view, _A, _NOW + 45) == _NOW + 60
    replacement = roster.advertise(_A, _ROW)
    _apply(view, _A, replacement, _NOW + 45)
    assert node_conditions_for_backend(
        row, "tensorfold-rocm"
    ) == node_conditions_for_backend(replacement, "tensorfold-rocm")
    assert reader_deadline(t, {_A: row}, _NOW + 45) is None
    assert readiness_deadline(t, view, _A, _NOW + 45) == _NOW + 60
    assert readiness_deadline(t, view, _A, _NOW + 60) is None
    roster.memory[_A] = _NOW + 45
    assert readiness_deadline(t, view, _A, _NOW + 60) is None
    roster.identity.clear()
    assert readiness_deadline(t, view, _A, _NOW + 45) is None
    _apply(
        view,
        _A,
        _ROW.model_copy(update={"hardware_classes": frozenset({PROFILE_READER})}),
    )
    assert reader_deadline(t, view.node_resources, _NOW) is None


def test_retirement_allows_fresh_boot_but_no_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admit a fresh process after retirement and ignore the prior boot’s reports."""
    view = register_test_reader(monkeypatch, _A, _ADMIN, _NOW)
    installation = uuid4()
    t = _topology(_A, _B)
    register_test_reader(
        monkeypatch, _B, _ROW, _NOW, view=view, installation=installation
    )
    old = view.node_resources.copy()
    assert reader_deadline(t, old, _NOW) == _NOW + 60
    register_test_reader(
        monkeypatch, _B, _ROW, _NOW + 1, view=view, installation=installation
    )
    assert reader_deadline(t, old, _NOW + 1) is None
    view.prune(_B)
    _apply(view, _B, old[_B], _NOW + 2)
    assert _B not in view.node_resources
    assert reader_deadline(t, view.node_resources, _NOW + 2) is None
    register_test_reader(
        monkeypatch, _B, _ROW, _NOW + 3, view=view, installation=installation
    )
    current = view.node_resources[_B]
    assert reader_deadline(t, view.node_resources, _NOW + 3) == _NOW + 60
    _apply(view, _B, old[_B], _NOW + 4)
    assert current is view.node_resources[_B]
    assert reader_deadline(t, old, _NOW + 4) is None
    assert reader_deadline(t, view.node_resources, _NOW + 4) == _NOW + 60
    view.prune(_B)
    register_test_reader(
        monkeypatch, _B, _ROW, _NOW + 5, view=view, installation=uuid4()
    )
    assert reader_deadline(t, view.node_resources, _NOW + 5) is None


def test_duplicate_install_and_stale_identity_stay_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block duplicates and require a new report after the conflicting row leaves."""
    view = register_test_reader(monkeypatch, _A, _ADMIN, _NOW)
    t = _topology(_A, _B)
    install = uuid4()
    register_test_reader(monkeypatch, _B, _ROW, _NOW, view=view, installation=install)
    prior = view.node_resources.copy()
    register_test_reader(monkeypatch, _C, _ROW, _NOW, view=view, installation=install)
    assert reader_deadline(t, view.node_resources, _NOW) is None
    assert reader_deadline(t, prior, _NOW) is None
    view.prune(_C)
    assert reader_deadline(t, prior, _NOW) is None


def test_mixed_observer_and_master_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Require observer coverage and fresh evidence after the elected master changes."""
    view = register_test_reader(monkeypatch, _A, _ADMIN, _NOW)
    t = _topology(_A, _B)
    register_test_reader(monkeypatch, _B, _ROW, _NOW, view=view)
    old = view.node_resources.copy()
    _apply(view, _C, _ROW)
    assert reader_deadline(t, view.node_resources, _NOW) is None
    assert reader_deadline(t, old, _NOW) is None
    register_test_reader(
        monkeypatch,
        _C,
        _ROW.model_copy(update={"participation": "capability"}),
        _NOW,
        view=view,
    )
    assert reader_deadline(t, view.node_resources, _NOW) == _NOW + 60
    old = view.node_resources.copy()
    next_session = SessionId(master_node_id=_B, election_clock=2)
    view.profile_readers.elect(next_session)
    for node, resources in old.items():
        _apply(view, node, resources)
    assert reader_deadline(t, view.node_resources, _NOW) is None
    assert reader_deadline(t, old, _NOW) is None
    for node, resources in old.items():
        sender = profile_readers.ReaderRoster()
        sender.elect(next_session)
        sender.installation = view.node_identities[node].node_install_id
        sender.boot = next(
            tag.split(":")[-3]
            for tag in resources.hardware_classes
            if tag.startswith(PROFILE_READER + ":")
        )
        assert sender.installation
        view.profile_readers.identify(node, sender.installation, "2.6.1", _NOW + 1)
        view.profile_readers.memory[node] = _NOW + 1
        _apply(
            view,
            node,
            sender.advertise(
                node, resources.model_copy(update={"hardware_classes": frozenset()})
            ),
            _NOW + 1,
        )
    assert reader_deadline(t, view.node_resources, _NOW + 1) == _NOW + 61
