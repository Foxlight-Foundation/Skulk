"""Run one part of the test suite, so CI can run several parts at the same time.

Load it with ``-p skulk.tests.pytest_shard`` and pass ``--shard 2/4``. Every part
collects the whole suite and keeps only its own files, so a new test file is
always in exactly one part and no list needs maintaining. A file is never split,
because module fixtures are shared within one.
"""

from collections.abc import Iterable
from typing import cast

import pytest


def parse_shard(value: str) -> tuple[int, int]:
    """Read ``INDEX/COUNT``, with the index counted from one."""
    index_text, separator, count_text = value.partition("/")
    if not (separator and index_text.isdecimal() and count_text.isdecimal()):
        raise pytest.UsageError(f"--shard needs INDEX/COUNT, got {value!r}")
    index, count = int(index_text), int(count_text)
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard index must be from 1 to {count}, got {index}")
    return index, count


def shard_files(files: Iterable[str], index: int, count: int) -> frozenset[str]:
    """Return the files one part runs.

    Dealing the sorted names out in turn spreads each package's slow files over
    all the parts, which matches measured run times closely enough.
    """
    return frozenset(sorted(set(files))[index - 1 :: count])


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the ``--shard`` option."""
    parser.addoption("--shard", help="Run only part INDEX of COUNT, such as 2/4.")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep only this part's files."""
    value = cast("str | None", config.getoption("--shard"))
    if value is None:
        return
    index, count = parse_shard(value)
    own = shard_files((item.nodeid.partition("::")[0] for item in items), index, count)
    kept = [item for item in items if item.nodeid.partition("::")[0] in own]
    dropped = [item for item in items if item.nodeid.partition("::")[0] not in own]
    config.hook.pytest_deselected(items=dropped)
    items[:] = kept
