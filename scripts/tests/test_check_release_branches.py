"""Back-merge and release PR checks catch the 2.6.1 misses and pass clean states."""

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts.check_release_branches import (
    BackmergeReport,
    ReleaseTree,
    backmerge_report,
    changelog_problem,
    changelog_sections,
    main,
    parse_version,
    product_changes,
    release_pr_problems,
)


def _pyproject(version: str) -> str:
    return f'[project]\nname = "skulk"\nversion = "{version}"\n'


def _lock(version: str) -> str:
    return f'[[package]]\nname = "skulk"\nversion = "{version}"\nsource = {{ editable = "." }}\n'


def _complete_tree(version: str) -> ReleaseTree:
    return ReleaseTree(
        version=version,
        changelog=f"# Changelog\n\n## [Unreleased]\n\n## [{version}] - 2026-12-28\n\n- Fix.\n",
        sidebar=f'items: ["release-notes/release-next", "release-notes/{version}", "release-notes/2.6.0"],',
        lock=_lock(version),
        has_release_notes=True,
    )


def _fake_git(log: str, main_version: str, dev_version: str):
    def git(arguments: Sequence[str]) -> str:
        if arguments[0] == "log":
            return log
        assert arguments[0] == "show"
        return _pyproject(
            main_version if arguments[1].startswith("origin/main:") else dev_version
        )

    return git


def test_a_hotfix_left_on_main_is_reported() -> None:
    """The 2.6.1 state: two hotfix commits on main and dev at the same version."""
    report = backmerge_report(
        _fake_git(
            "979090ad6 Point the install guide at 2.6.1\n14cf6fecc Prepare 2.6.1\n",
            "2.6.1",
            "2.6.1",
        ),
        "origin/main",
        "origin/dev",
    )
    assert report.missing_commits == (
        "979090ad6 Point the install guide at 2.6.1",
        "14cf6fecc Prepare 2.6.1",
    )
    assert not report.dev_version_is_newer
    assert not report.ok
    body = report.render()
    assert "14cf6fecc Prepare 2.6.1" in body
    assert "2.6.1, not after" in body
    assert "merge commit" in body


def test_a_caught_up_dev_is_ok() -> None:
    """After the back-merge dev contains main and carries the next version."""
    report = backmerge_report(
        _fake_git("", "2.6.1", "2.7.0"), "origin/main", "origin/dev"
    )
    assert report.ok
    assert "contains every commit" in report.render()


def test_dev_at_the_released_version_is_reported_even_with_no_commits() -> None:
    """A promotion without the post-release bump leaves dev at the released number."""
    report = BackmergeReport("origin/main", "origin/dev", (), "2.7.0", "2.7.0")
    assert not report.ok
    assert "Commits on" not in report.render()


def test_versions_compare_numerically_and_reject_prereleases() -> None:
    """2.10.0 is after 2.9.0, and a pre-release cannot be ordered here."""
    assert parse_version("2.10.0") > parse_version("2.9.0")
    with pytest.raises(ValueError, match="MAJOR.MINOR.PATCH"):
        parse_version("2.7.0rc1")


def test_a_pr_that_keeps_the_version_is_not_a_release() -> None:
    """Docs or hotfix preparation PRs into main pass untouched."""
    incomplete = ReleaseTree("2.6.1", "", "", "", has_release_notes=False)
    assert release_pr_problems("2.6.1", incomplete) == []


def test_a_complete_release_passes() -> None:
    """Changelog, notes, sidebar and lock all at the new version."""
    assert release_pr_problems("2.6.0", _complete_tree("2.6.1")) == []


def test_the_missing_sidebar_entry_of_2_6_1_is_caught() -> None:
    """2.6.1 shipped its notes page without linking it in the sidebar."""
    tree = _complete_tree("2.6.1")
    unlinked = ReleaseTree(
        tree.version, tree.changelog, '["release-notes/2.6.0"]', tree.lock, True
    )
    problems = release_pr_problems("2.6.0", unlinked)
    assert len(problems) == 1
    assert "sidebars.ts" in problems[0]


def test_every_missing_piece_is_listed() -> None:
    """A version bump alone names each missing part, including a decrease."""
    bare = ReleaseTree(
        "2.5.9", "## [Unreleased]\n", "", _lock("2.6.0"), has_release_notes=False
    )
    problems = release_pr_problems("2.6.0", bare)
    assert len(problems) == 5
    assert "must increase" in problems[0]
    assert any("CHANGELOG.md" in problem for problem in problems)
    assert any("2.5.9.md does not exist" in problem for problem in problems)
    assert any("uv lock" in problem for problem in problems)


def test_an_unreleased_changelog_heading_does_not_count() -> None:
    """The section must be dated, not just mention the version."""
    tree = _complete_tree("2.6.1")
    undated = ReleaseTree(tree.version, "## [2.6.1]\n", tree.sidebar, tree.lock, True)
    assert any(
        "CHANGELOG.md" in problem for problem in release_pr_problems("2.6.0", undated)
    )


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_real_history_excludes_promotion_merges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A promotion merge is not reported; a hotfix commit is, until merged back."""
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "--quiet", "--initial-branch=dev")
    _git(repository, "config", "user.email", "test@example.com")
    _git(repository, "config", "user.name", "Test")
    (repository / "pyproject.toml").write_text(_pyproject("2.6.0"))
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "Release 2.6.0")
    _git(repository, "branch", "main")
    (repository / "pyproject.toml").write_text(_pyproject("2.7.0"))
    _git(repository, "commit", "--quiet", "-am", "Start 2.7.0")
    _git(repository, "checkout", "--quiet", "main")
    _git(repository, "merge", "--quiet", "--no-ff", "-m", "Promote dev", "dev")
    _git(repository, "checkout", "--quiet", "dev")
    (repository / "pyproject.toml").write_text(_pyproject("2.8.0"))
    _git(repository, "commit", "--quiet", "-am", "Start 2.8.0")
    _git(repository, "checkout", "--quiet", "main")
    monkeypatch.chdir(repository)
    body = tmp_path / "body.md"

    assert (
        main(["backmerge", "--main", "main", "--dev", "dev", "--body-file", str(body)])
        == 0
    )
    assert "contains every commit" in body.read_text()

    (repository / "hotfix.txt").write_text("fix")
    _git(repository, "add", "hotfix.txt")
    _git(repository, "commit", "--quiet", "-m", "Hotfix on main")
    output = tmp_path / "output"
    main(
        [
            "backmerge",
            "--main",
            "main",
            "--dev",
            "dev",
            "--body-file",
            str(body),
            "--github-output",
            str(output),
        ]
    )
    assert "Hotfix on main" in body.read_text()
    assert output.read_text() == "status=behind\n"


_BASE_CHANGELOG = (
    "# Changelog\n\n## [Unreleased]\n\n- Earlier change.\n\n"
    "## [2.6.1] - 2026-12-28\n\n- Fix.\n"
)


def test_a_shipped_change_without_a_changelog_line_fails() -> None:
    problem = changelog_problem(
        ["src/skulk/main.py", "src/skulk/utils/tests/test_pydantic_ext.py"],
        _BASE_CHANGELOG,
        _BASE_CHANGELOG,
    )
    assert problem is not None
    assert "`src/skulk/main.py`" in problem
    assert "test_pydantic_ext" not in problem
    assert "no-changelog" in problem


def test_a_line_under_unreleased_passes() -> None:
    head = _BASE_CHANGELOG.replace(
        "- Earlier change.\n", "- Earlier change.\n- Skulk starts faster.\n"
    )
    assert changelog_problem(["src/skulk/main.py"], _BASE_CHANGELOG, head) is None


def test_a_line_added_to_an_old_release_does_not_count() -> None:
    head = _BASE_CHANGELOG.replace("- Fix.\n", "- Fix.\n- Sneaked in.\n")
    assert changelog_problem(["src/skulk/main.py"], _BASE_CHANGELOG, head) is not None


def test_a_back_merge_bringing_a_released_section_passes() -> None:
    head = _BASE_CHANGELOG.replace(
        "## [2.6.1]", "## [2.6.2] - 2027-01-05\n\n- Hotfix.\n\n## [2.6.1]"
    )
    assert changelog_problem(["src/skulk/main.py"], _BASE_CHANGELOG, head) is None


@pytest.mark.parametrize(
    "changed",
    [
        ["scripts/check_release_branches.py", ".github/workflows/ci.yml"],
        ["website/docs/api-guide.md", "README.md"],
        ["src/skulk/api/tests/test_main.py", "dashboard-react/src/x.test.tsx"],
        ["dashboard-react/src/components/Card.stories.tsx"],
    ],
)
def test_changes_that_do_not_ship_pass(changed: list[str]) -> None:
    assert changelog_problem(changed, _BASE_CHANGELOG, _BASE_CHANGELOG) is None


def test_product_changes_cover_each_shipped_tree() -> None:
    assert product_changes(
        [
            "src/skulk/main.py",
            "dashboard-react/src/App.tsx",
            "rust/networking/src/swarm.rs",
            "packaging/skulk-mlx-video/pyproject.toml",
            "dashboard-react/package.json",
            "docs/x.md",
        ]
    ) == [
        "src/skulk/main.py",
        "dashboard-react/src/App.tsx",
        "rust/networking/src/swarm.rs",
        "packaging/skulk-mlx-video/pyproject.toml",
    ]


def test_changelog_sections_split_on_headings() -> None:
    sections = changelog_sections(_BASE_CHANGELOG)
    assert list(sections) == ["Unreleased", "2.6.1"]
    assert sections["Unreleased"] == "- Earlier change."


def test_the_changelog_command_reads_a_real_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "-q", "-b", "dev")
    _git(repository, "config", "user.email", "test@example.com")
    _git(repository, "config", "user.name", "Test")
    (repository / "CHANGELOG.md").write_text(_BASE_CHANGELOG)
    (repository / "src").mkdir()
    (repository / "src" / "main.py").write_text("print('a')\n")
    _git(repository, "add", ".")
    _git(repository, "commit", "-q", "-m", "base")
    _git(repository, "checkout", "-q", "-b", "feature")
    (repository / "src" / "main.py").write_text("print('b')\n")
    _git(repository, "commit", "-q", "-am", "change what ships")
    monkeypatch.chdir(repository)

    assert main(["changelog", "--base", "dev"]) == 1
    assert "adds nothing under `## [Unreleased]`" in capsys.readouterr().out

    (repository / "CHANGELOG.md").write_text(
        _BASE_CHANGELOG.replace("- Earlier change.\n", "- Earlier change.\n- New.\n")
    )
    _git(repository, "commit", "-q", "-am", "say what changed")
    assert main(["changelog", "--base", "dev"]) == 0
