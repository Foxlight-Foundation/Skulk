"""Requests the event log or the network format cannot carry."""

# pyright: reportPrivateUsage=false

import json
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, JsonValue

from skulk.api.main import _clean_json_body, _create_fastapi_app
from skulk.shared.request_json import MAX_JSON_DEPTH, clean_json
from skulk.shared.types.common import CommandId, ModelId
from skulk.shared.types.events import TaskCreated
from skulk.shared.types.tasks import TaskId, TextGeneration
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId
from skulk.utils.disk_event_log import DiskEventLog

HALF_EMOJI = '"cut \\ud83d"'


class _Echo(BaseModel):
    value: JsonValue


def _client() -> TestClient:
    app = _create_fastapi_app()

    async def echo(body: _Echo) -> JsonValue:
        return body.value

    app.post("/echo")(echo)
    return TestClient(app)


def _nested(levels: int) -> str:
    return "[" * levels + "]" * levels


@pytest.mark.parametrize(
    ("sent", "received"),
    [
        (HALF_EMOJI, "cut \ufffd"),
        ('{"cut \\ud83d": [' + HALF_EMOJI + "]}", {"cut \ufffd": ["cut \ufffd"]}),
        ('"\\ud83d\\ude00 h\\u00e9"', "😀 hé"),
        (str(2**64 - 1), 2**64 - 1),
        ("[true, null, 1.5, -7]", [True, None, 1.5, -7]),
    ],
)
def test_bodies_are_repaired_and_otherwise_unchanged(
    sent: str, received: JsonValue
) -> None:
    """Only broken characters change on the way in."""
    response = _client().post(
        "/echo",
        content='{"value": ' + sent + "}",
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 200
    assert response.json() == received


@pytest.mark.parametrize(
    "sent", [str(2**70), str(-(2**70)), _nested(MAX_JSON_DEPTH + 5), _nested(5000)]
)
def test_what_cannot_be_carried_is_refused(sent: str) -> None:
    """Refused with a client error, wherever it is in the body."""
    response = _client().post(
        "/echo",
        content='{"value": {"seed": ' + sent + "}}",
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400


def test_bodies_read_without_a_content_type_follow_the_same_rules() -> None:
    """The Ollama endpoints parse their bodies themselves."""
    assert json.loads(_clean_json_body(b'{"a": ' + HALF_EMOJI.encode() + b"}")) == {
        "a": "cut \ufffd"
    }
    assert _clean_json_body(b"not json") == b"not json"


@pytest.mark.parametrize(
    ("text", "seed"), [("cut \ud83d", 1), ("hi", 2**70), ("hi", -(2**70))]
)
def test_the_event_log_stores_any_request(
    tmp_path: Path, text: str, seed: int
) -> None:
    """An entry the log cannot store must not end the node that writes it.

    The deepest tool a request may carry is deeper still inside an event.
    """
    deepest = cast(
        dict[str, Any], json.loads('{"value": ' + _nested(MAX_JSON_DEPTH - 1) + "}")
    )
    log = DiskEventLog(tmp_path)
    log.append(
        TaskCreated(
            task_id=TaskId("task"),
            task=TextGeneration(
                task_id=TaskId("task"),
                command_id=CommandId("command"),
                instance_id=InstanceId("instance"),
                task_params=TextGenerationTaskParams(
                    model=ModelId("test"),
                    input=[InputMessage(role="user", content=text)],
                    chat_template_messages=[{"role": "user", "content": text}],
                    seed=seed,
                    tools=[deepest],
                ),
            ),
        )
    )

    (stored,) = list(log.read_all())

    assert isinstance(stored, TaskCreated)
    assert isinstance(stored.task, TextGeneration)
    assert stored.task.task_params.seed == clean_json(seed, clamp=True)
    log.close()
