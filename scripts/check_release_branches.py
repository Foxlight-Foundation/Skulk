"""Check that released work comes back to dev and that release PRs are complete.

Three commands, both standard-library only so CI can run them without installing
Skulk:

``backmerge``
    Reports commits on ``main`` that ``dev`` lacks, and a ``dev`` version that is
    not newer than ``main``'s. A hotfix released from ``main`` must be merged back
    into ``dev`` (or the next release from ``dev`` silently loses it), and ``dev``
    must carry the next version so its builds cannot be mistaken for a release.
    The ``backmerge-alarm`` workflow turns the report into one GitHub issue.

``release-pr``
    For a pull request into ``main`` that changes the project version, requires
    the changelog section, the release notes page, the docs sidebar entry and a
    matching lock file. A PR that leaves the version unchanged passes.

``changelog``
    For a pull request into ``dev`` that changes Skulk itself (anything under
    ``src/``, ``dashboard-react/src/``, ``rust/`` or ``packaging/`` other than
    tests), requires an addition to the changelog's ``[Unreleased]`` section or
    a new released section (a back-merge). The ``changelog-check`` workflow
    skips a PR labelled ``no-changelog``, for changes no user can notice.

Merge commits are excluded from the back-merge report: a promotion from ``dev``
adds a merge commit to ``main`` that brings nothing ``dev`` lacks, while a
hotfix always carries at least one ordinary commit.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

GitRunner = Callable[[Sequence[str]], str]
"""Runs ``git`` with the given arguments and returns its standard output."""

Version = tuple[int, int, int]

_VERSION_PATTERN: Final = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_LOCK_VERSION_PATTERN: Final = re.compile(
    r'^name = "skulk"\nversion = "([^"]+)"$', re.MULTILINE
)
CHANGELOG_PATH: Final = "CHANGELOG.md"
SIDEBAR_PATH: Final = "website/sidebars.ts"
LOCK_PATH: Final = "uv.lock"
PYPROJECT_PATH: Final = "pyproject.toml"


PRODUCT_PREFIXES: Final = ("src/", "dashboard-react/src/", "rust/", "packaging/")
"""Paths whose changes ship to users and so need a changelog line."""

_TEST_PATTERN: Final = re.compile(
    r"(^|/)(tests?|__tests__|__snapshots__)/|(^|/)test_[^/]*\.py$|_test\.py$|\.(test|spec|stories)\.[jt]sx?$"
)
_SECTION_HEADING: Final = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)


def run_git(arguments: Sequence[str]) -> str:
    """Run ``git`` in the current directory and return its standard output.

    Raises ``subprocess.CalledProcessError`` when git fails, so a missing ref
    stops the check rather than reading as "nothing to report".
    """
    completed = subprocess.run(
        ["git", *arguments], check=True, capture_output=True, text=True
    )
    return completed.stdout


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` version.

    Raises ``ValueError`` for anything else: a pre-release or malformed version
    would make the ordering checks meaningless.
    """
    match = _VERSION_PATTERN.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {text!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def project_version(pyproject_text: str) -> str:
    """Return ``[project].version`` from the text of a ``pyproject.toml``."""
    version = tomllib.loads(pyproject_text)["project"]["version"]
    if not isinstance(version, str):
        raise ValueError("pyproject.toml [project].version is not a string")
    return version


def release_notes_path(version: str) -> str:
    """Return the repository path of the release notes page for ``version``."""
    return f"website/docs/release-notes/{version}.md"


@final
@dataclass(frozen=True)
class BackmergeReport:
    """What ``dev`` lacks from ``main``.

    Attributes:
        main_ref: The ref read as ``main``.
        dev_ref: The ref read as ``dev``.
        missing_commits: ``"<short sha> <subject>"`` for each ordinary commit
            reachable from ``main`` but not ``dev``, newest first.
        main_version: The project version on ``main``.
        dev_version: The project version on ``dev``.
    """

    main_ref: str
    dev_ref: str
    missing_commits: tuple[str, ...]
    main_version: str
    dev_version: str

    @property
    def dev_version_is_newer(self) -> bool:
        """Whether ``dev`` already carries a version after ``main``'s."""
        return parse_version(self.dev_version) > parse_version(self.main_version)

    @property
    def ok(self) -> bool:
        """Whether ``dev`` contains ``main`` and carries a newer version."""
        return not self.missing_commits and self.dev_version_is_newer

    def render(self) -> str:
        """Render the report as the Markdown body of the tracking issue."""
        if self.ok:
            return (
                f"`{self.dev_ref}` contains every commit on `{self.main_ref}`, and carries "
                f"{self.dev_version}, after {self.main_ref}'s {self.main_version}.\n"
            )
        lines = ["Released work on `main` has not come back to `dev`.", ""]
        if self.missing_commits:
            lines.append(
                f"**Commits on `{self.main_ref}` that `{self.dev_ref}` lacks** ({len(self.missing_commits)}):"
            )
            lines.append("")
            lines.extend(f"- {commit}" for commit in self.missing_commits)
            lines.append("")
        if not self.dev_version_is_newer:
            lines.append(
                f"**Version:** `{self.dev_ref}` is {self.dev_version}, not after `{self.main_ref}`'s "
                f"{self.main_version}. Dev builds cannot be told apart from the release."
            )
            lines.append("")
        lines.extend(
            [
                "**To fix:** open a PR into `dev` that merges `main` with a merge commit "
                "(not a squash or rebase), keep dev's changes where they overlap, and set "
                "dev to the next planned version. This issue closes itself once `dev` catches up.",
                "",
            ]
        )
        return "\n".join(lines)


def backmerge_report(git: GitRunner, main_ref: str, dev_ref: str) -> BackmergeReport:
    """Compare ``main_ref`` with ``dev_ref`` using the injected ``git`` runner."""
    log = git(["log", "--no-merges", "--format=%h %s", f"{dev_ref}..{main_ref}"])
    missing = tuple(line for line in log.splitlines() if line.strip())
    return BackmergeReport(
        main_ref=main_ref,
        dev_ref=dev_ref,
        missing_commits=missing,
        main_version=project_version(git(["show", f"{main_ref}:{PYPROJECT_PATH}"])),
        dev_version=project_version(git(["show", f"{dev_ref}:{PYPROJECT_PATH}"])),
    )


@final
@dataclass(frozen=True)
class ReleaseTree:
    """The release-relevant files of one tree.

    Attributes:
        version: The project version.
        changelog: The text of ``CHANGELOG.md``.
        sidebar: The text of the docs sidebar.
        lock: The text of ``uv.lock``.
        has_release_notes: Whether the release notes page for ``version`` exists.
    """

    version: str
    changelog: str
    sidebar: str
    lock: str
    has_release_notes: bool


def release_pr_problems(base_version: str, head: ReleaseTree) -> list[str]:
    """List what a release PR is missing; empty when complete or not a release.

    Args:
        base_version: The project version on the PR's base branch (``main``).
        head: The PR's tree.
    """
    version = head.version
    if version == base_version:
        return []
    problems: list[str] = []
    if parse_version(version) <= parse_version(base_version):
        problems.append(
            f"the version goes from {base_version} to {version}; a release must increase it"
        )
    heading = re.compile(
        rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$", re.MULTILINE
    )
    if heading.search(head.changelog) is None:
        problems.append(
            f"{CHANGELOG_PATH} has no `## [{version}] - YYYY-MM-DD` section"
        )
    if not head.has_release_notes:
        problems.append(f"{release_notes_path(version)} does not exist")
    if f'"release-notes/{version}"' not in head.sidebar:
        problems.append(
            f'{SIDEBAR_PATH} does not list "release-notes/{version}", so the notes are not linked'
        )
    lock_match = _LOCK_VERSION_PATTERN.search(head.lock)
    lock_version = lock_match.group(1) if lock_match else None
    if lock_version != version:
        problems.append(
            f"{LOCK_PATH} records skulk {lock_version}, not {version}; run `uv lock`"
        )
    return problems


def read_release_tree(root: Path) -> ReleaseTree:
    """Read the release-relevant files of the working tree at ``root``."""
    version = project_version((root / PYPROJECT_PATH).read_text())
    return ReleaseTree(
        version=version,
        changelog=(root / CHANGELOG_PATH).read_text(),
        sidebar=(root / SIDEBAR_PATH).read_text(),
        lock=(root / LOCK_PATH).read_text(),
        has_release_notes=(root / release_notes_path(version)).is_file(),
    )


def product_changes(changed_paths: Sequence[str]) -> list[str]:
    """Return the changed paths that ship to users, leaving out tests.

    Args:
        changed_paths: Repository-relative paths the pull request changes.
    """
    return [
        path
        for path in changed_paths
        if path.startswith(PRODUCT_PREFIXES) and _TEST_PATTERN.search(path) is None
    ]


def changelog_sections(changelog: str) -> dict[str, str]:
    """Split a changelog into its ``## [name]`` sections, keyed by name.

    Each value is the section's body, without its heading. Text before the first
    section is dropped.
    """
    headings = list(_SECTION_HEADING.finditer(changelog))
    sections: dict[str, str] = {}
    for index, heading in enumerate(headings):
        end = (
            headings[index + 1].start() if index + 1 < len(headings) else len(changelog)
        )
        sections[heading.group(1)] = changelog[heading.end() : end].strip()
    return sections


def changelog_problem(
    changed_paths: Sequence[str], base_changelog: str, head_changelog: str
) -> str | None:
    """Say why a dev pull request needs a changelog line, or None when it passes.

    A PR passes when it changes nothing that ships, when it adds to the
    ``[Unreleased]`` section, or when it adds a released section (a back-merge
    from ``main`` brings its release's section with it).

    Args:
        changed_paths: Paths the PR changes.
        base_changelog: ``CHANGELOG.md`` at the PR's merge base.
        head_changelog: ``CHANGELOG.md`` in the PR.
    """
    shipped = product_changes(changed_paths)
    if not shipped:
        return None
    base = changelog_sections(base_changelog)
    head = changelog_sections(head_changelog)
    base_lines = set(base.get("Unreleased", "").splitlines())
    added = [
        line
        for line in head.get("Unreleased", "").splitlines()
        if line.strip() and line not in base_lines
    ]
    released = [name for name in head if name != "Unreleased" and name not in base]
    if added or released:
        return None
    listed = ", ".join(f"`{path}`" for path in shipped[:5])
    more = f" and {len(shipped) - 5} more" if len(shipped) > 5 else ""
    return (
        f"This PR changes Skulk ({listed}{more}) but adds nothing under "
        f"`## [Unreleased]` in {CHANGELOG_PATH}. Add a line saying what a user will "
        "notice, in plain words. If no user can notice the change, add the "
        "`no-changelog` label."
    )


def _write_github_output(path: str | None, values: dict[str, str]) -> None:
    if path is None:
        return
    with open(path, "a", encoding="utf-8") as output:
        for key, value in values.items():
            output.write(f"{key}={value}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the process exit status.

    ``backmerge`` exits 0 whether or not ``dev`` is behind: the workflow reads
    ``status`` and manages the issue. ``release-pr`` exits 1 when a release PR
    is incomplete, and ``changelog`` exits 1 when a PR that ships a change adds
    no changelog line, failing the check.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    backmerge = commands.add_parser("backmerge", help="report what dev lacks from main")
    backmerge.add_argument("--main", default="origin/main")
    backmerge.add_argument("--dev", default="origin/dev")
    backmerge.add_argument("--body-file", type=Path, help="write the issue body here")
    backmerge.add_argument(
        "--github-output", help="append status=ok|behind to this file"
    )
    release = commands.add_parser(
        "release-pr", help="check a PR into main that changes the version"
    )
    release.add_argument("--base", default="origin/main", help="the PR's base ref")
    release.add_argument(
        "--root", type=Path, default=Path("."), help="the PR's checked-out tree"
    )
    changelog = commands.add_parser(
        "changelog", help="check a PR into dev adds a changelog line"
    )
    changelog.add_argument("--base", default="origin/dev", help="the PR's base ref")
    changelog.add_argument(
        "--root", type=Path, default=Path("."), help="the PR's checked-out tree"
    )
    arguments = parser.parse_args(argv)

    if arguments.command == "changelog":
        merge_base = run_git(["merge-base", arguments.base, "HEAD"]).strip()
        changed = run_git(["diff", "--name-only", merge_base, "HEAD"]).split()
        problem = changelog_problem(
            changed,
            run_git(["show", f"{merge_base}:{CHANGELOG_PATH}"]),
            (arguments.root / CHANGELOG_PATH).read_text(),
        )
        if problem is not None:
            print(problem)
            return 1
        print("changelog: nothing that ships changed, or the changelog has the change")
        return 0

    if arguments.command == "backmerge":
        report = backmerge_report(run_git, arguments.main, arguments.dev)
        body = report.render()
        if arguments.body_file is not None:
            arguments.body_file.write_text(body)
        print(body)
        _write_github_output(
            arguments.github_output, {"status": "ok" if report.ok else "behind"}
        )
        return 0

    base_version = project_version(
        run_git(["show", f"{arguments.base}:{PYPROJECT_PATH}"])
    )
    head = read_release_tree(arguments.root)
    problems = release_pr_problems(base_version, head)
    if head.version == base_version:
        print(f"version unchanged at {base_version}; not a release PR")
        return 0
    if problems:
        print(f"Release {head.version} is incomplete:")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print(
        f"release {head.version}: changelog, release notes, sidebar and lock file are in place"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
