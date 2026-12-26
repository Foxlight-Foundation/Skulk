"""The CI parts together run every test file exactly once."""

import pytest

from skulk.tests.pytest_shard import parse_shard, shard_files


@pytest.mark.parametrize("count", [1, 3, 4, 7])
def test_every_file_is_in_exactly_one_part(count: int) -> None:
    files = [f"src/skulk/area_{number % 5}/test_{number}.py" for number in range(23)]
    parts = [shard_files(files, index, count) for index in range(1, count + 1)]
    assert sorted(name for part in parts for name in part) == sorted(files)


@pytest.mark.parametrize("value", ["", "2", "0/4", "5/4", "a/4", "1/-4"])
def test_a_wrong_part_is_refused(value: str) -> None:
    with pytest.raises(pytest.UsageError):
        parse_shard(value)
