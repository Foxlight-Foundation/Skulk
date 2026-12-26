"""The CI parts together run every test file exactly once."""

import os
import subprocess
import sys
from pathlib import Path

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


def test_pytest_keeps_each_file_together_and_loses_nothing(tmp_path: Path) -> None:
    for name in ("alpha", "beta", "gamma"):
        (tmp_path / f"test_{name}.py").write_text(
            "import pytest\n"
            "@pytest.mark.parametrize('number', [1, 2])\n"
            "def test_number(number): pass\n"
            "@pytest.mark.slow\n"
            "def test_slow(): pass\n"
        )
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = slow: slow tests\n")

    def selected(*shard: str) -> list[str]:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "skulk.tests.pytest_shard", *shard]
            + ["-m", "not slow", "--import-mode=importlib", "--collect-only", "-q"],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTEST_ADDOPTS": "",
                "PYTHONPATH": os.pathsep.join(sys.path),
            },
            check=True,
            capture_output=True,
            text=True,
        )
        return [line for line in result.stdout.splitlines() if "::" in line]

    whole = selected()
    parts = [selected("--shard", "1/2"), selected("--shard", "2/2")]
    assert len(whole) == 6
    assert sorted(parts[0] + parts[1]) == sorted(whole)
    files = [{node.partition("::")[0] for node in part} for part in parts]
    assert files[0].isdisjoint(files[1])
