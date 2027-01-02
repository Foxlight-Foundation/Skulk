"""Publisher-document companions: naming, and when a companion is fetched and judged."""

from pathlib import Path

import pytest

from skulk.security.pq_feed import PqRequiredError
from skulk.security.pq_publisher import (
    check_publisher_companion,
    publisher_document_name,
)
from skulk.security.tests import pq_fixtures

NAME = "engines.foxlight.ai/index-v1.json"
DOCUMENT = b'{"index": {}, "signature": "00"}'


def test_a_document_is_named_by_host_and_path() -> None:
    assert (
        publisher_document_name("https://engines.foxlight.ai/index-v1.json") == NAME
    )
    assert (
        publisher_document_name("https://Engines.Foxlight.AI:443/a/b.json")
        == "engines.foxlight.ai/a/b.json"
    )
    with pytest.raises(ValueError, match="needs a host"):
        publisher_document_name("/index-v1.json")


def test_no_checker_means_no_check_and_no_fetch() -> None:
    def fetch() -> bytes | None:
        raise AssertionError("fetched a companion with no checker")

    assert check_publisher_companion(None, NAME, DOCUMENT, fetch) is None


def test_a_store_without_a_policy_fetches_nothing(tmp_path: Path) -> None:
    checker = pq_fixtures.PolicyChecker(tmp_path, required=None)

    def fetch() -> bytes | None:
        raise AssertionError("fetched a companion the policy cannot use")

    assert check_publisher_companion(checker, NAME, DOCUMENT, fetch) is None
    assert checker.checked == []


@pytest.mark.parametrize("required", [False, True])
def test_a_valid_companion_verifies(tmp_path: Path, required: bool) -> None:
    checker = pq_fixtures.PolicyChecker(tmp_path, required=required)
    result = check_publisher_companion(
        checker,
        NAME,
        DOCUMENT,
        lambda: pq_fixtures.publisher_companion(NAME, DOCUMENT),
    )
    assert result is not None and result.outcome == "verified"


@pytest.mark.parametrize(
    "companion",
    [
        None,
        pq_fixtures.publisher_companion(NAME, b"another document"),
        pq_fixtures.publisher_companion("engines.foxlight.ai/other.json", DOCUMENT),
        pq_fixtures.companion(NAME, DOCUMENT, pq_fixtures.fixture_key("stranger")),
    ],
    ids=["missing", "other-bytes", "other-name", "untrusted-key"],
)
def test_an_optional_policy_reports_and_a_required_one_refuses(
    tmp_path: Path, companion: bytes | None
) -> None:
    optional = pq_fixtures.PolicyChecker(tmp_path / "optional", required=False)
    result = check_publisher_companion(optional, NAME, DOCUMENT, lambda: companion)
    assert result is not None and result.outcome != "verified"
    assert not result.enforced

    required = pq_fixtures.PolicyChecker(tmp_path / "required", required=True)
    with pytest.raises(PqRequiredError):
        check_publisher_companion(required, NAME, DOCUMENT, lambda: companion)
