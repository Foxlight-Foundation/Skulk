"""Skulk's shared models build their schemas on first use, not at import.

Built eagerly, every model class carried its own copy of every nested schema,
so importing the event definitions cost a runner about 500 MB. These tests keep
that from coming back and check that deferred models still validate and
serialize as before.
"""

import json
import subprocess
import sys
from typing import TypedDict, cast

from skulk.utils.pydantic_ext import CamelCaseModel, FrozenModel

_PROBE = """
import json
import skulk.shared.types.events as events
from skulk.utils.pydantic_ext import CamelCaseModel, FrozenModel

def subclasses(base):
    found = set()
    pending = [base]
    while pending:
        for child in pending.pop().__subclasses__():
            if child not in found:
                found.add(child)
                pending.append(child)
    return found

models = subclasses(CamelCaseModel) | subclasses(FrozenModel)
built = sorted(
    f"{model.__module__}.{model.__qualname__}"
    for model in models
    if model.__pydantic_complete__
)
print(json.dumps({"models": len(models), "built": built}))
"""


class _ImportReport(TypedDict):
    """What the probe process reports about the shared models."""

    models: int
    built: list[str]


def test_shared_models_defer_schema_building() -> None:
    """Both shared base classes defer building until a model is first used."""
    assert CamelCaseModel.model_config.get("defer_build") is True
    assert FrozenModel.model_config.get("defer_build") is True


def test_importing_events_builds_no_event_command_or_state_schema() -> None:
    """A fresh process that imports the event definitions builds none of them.

    A few small configuration models are used as module-level constants and so
    build during import; the event, command and state models, which carry the
    large nested schemas, must not. The import runs in its own interpreter
    because this test session has already validated many of these models.
    """
    completed = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    report = cast(_ImportReport, json.loads(completed.stdout.strip().splitlines()[-1]))

    heavy = (
        "skulk.shared.types.events.",
        "skulk.shared.types.commands.",
        "skulk.shared.types.state.",
    )
    assert report["models"] > 100
    assert [name for name in report["built"] if name.startswith(heavy)] == []


def test_deferred_model_validates_and_serializes_on_first_use() -> None:
    """The first use of a deferred model builds it and behaves as before."""

    class Probe(CamelCaseModel):
        """A model defined after import, so it has never been used."""

        node_count: int

    assert Probe.__pydantic_complete__ is False
    probe = Probe.model_validate({"nodeCount": 3})

    assert probe.node_count == 3
    assert json.loads(probe.model_dump_json(by_alias=True)) == {"nodeCount": 3}
    assert Probe.__pydantic_complete__ is True
