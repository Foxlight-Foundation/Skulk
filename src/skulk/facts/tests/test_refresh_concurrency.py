# pyright: reportPrivateUsage=false, reportUnknownLambdaType=false, reportUnknownArgumentType=false
"""A facts refresh never blocks readers of the current snapshot."""

import threading
from typing import cast

import pytest

import skulk.facts as facts_module
from skulk.shared.types.node_facts import NodeFacts


def test_readers_keep_the_old_snapshot_while_a_refresh_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = cast(NodeFacts, cast(object, "old-facts"))
    new = cast(NodeFacts, cast(object, "new-facts"))
    probing = threading.Event()
    release = threading.Event()

    def _slow_gather() -> NodeFacts:
        probing.set()
        assert release.wait(5), "the probe was never released"
        return new

    monkeypatch.setattr(facts_module, "_facts", old)
    monkeypatch.setattr(facts_module, "_derivation", "old-derivation")
    monkeypatch.setattr(facts_module, "gather_node_facts", _slow_gather)
    monkeypatch.setattr(facts_module, "_with_install_eligibility", lambda facts: facts)
    monkeypatch.setattr(
        facts_module, "derive_node_backends", lambda _facts: "new-derivation"
    )
    monkeypatch.setattr(facts_module, "_log_derivation", lambda *_args: None)

    refresher = threading.Thread(target=facts_module.refresh_node_facts)
    refresher.start()
    try:
        assert probing.wait(5)
        # The probe is still running: a reader must not wait for it.
        acquired = facts_module._lock.acquire(timeout=0.5)
        assert acquired, "the snapshot lock was held during the host probe"
        facts_module._lock.release()
        assert facts_module.current_node_facts() is old
    finally:
        release.set()
        refresher.join(5)

    assert facts_module.current_node_facts() is new
    assert facts_module._derivation == "new-derivation"
