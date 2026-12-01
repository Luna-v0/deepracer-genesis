"""Documentation invariants that must stay true without a network or a build.

Enforces three cheap contracts: every mkdocs nav entry resolves and every page
under ``docs/`` is reachable from the nav, no page leaks a host-absolute
``/home`` or ``/mnt`` path outside code, and the README keeps its first screen
and its honest "What this is not" section.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
README = ROOT / "README.md"
TUTORIAL = ROOT / "TUTORIAL.md"

_FENCED_CODE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_ABS_HOST_PATH = re.compile(r"(?<![\w./-])/(?:home|mnt)/")
_README_IMAGE = re.compile(r"!\[[^\]]*\]\((docs/assets/[^)]+)\)")
_NAV_ITEM = re.compile(r"^\s*-\s+.*?([\w./-]+\.md)\s*$")


def _nav_pages(text: str) -> Iterator[str]:
    """Yield every markdown target in the mkdocs ``nav`` block.

    A deliberately small parser: the nav is a YAML list whose items are either
    ``- Title: path.md`` or ``- path.md``, so a line scan keeps this test free
    of the docs-only PyYAML dependency.

    Args:
        text: Contents of ``mkdocs.yml``.

    Yields:
        Relative page paths as written in the nav.
    """
    in_nav = False
    for line in text.splitlines():
        if re.match(r"^nav:\s*$", line):
            in_nav = True
            continue
        if in_nav:
            if line and not line.startswith((" ", "\t", "-")):
                break                       # next top-level key
            match = _NAV_ITEM.match(line)
            if match:
                yield match.group(1)


def _prose_without_code(text: str) -> str:
    """Strip fenced and inline code so path checks only see prose.

    Fenced blocks are replaced by their own newlines so reported line numbers
    still match the source file.

    Args:
        text: Raw markdown source.

    Returns:
        The source with code blocks and inline code removed.
    """
    def _blank(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    return _INLINE_CODE.sub("", _FENCED_CODE.sub(_blank, text))


def _docs_pages() -> set[str]:
    """Return every markdown page under ``docs/`` as a posix relative path."""
    return {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md")}


def test_nav_entries_resolve_and_cover_every_page() -> None:
    """The nav has no dead links and no docs page is orphaned."""
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    nav_pages = list(_nav_pages(config))

    missing = sorted({p for p in nav_pages if not (DOCS / p).is_file()})
    assert not missing, f"mkdocs nav points at missing files: {missing}"

    orphaned = sorted(_docs_pages() - set(nav_pages))
    assert not orphaned, (
        "these docs pages are not reachable from the mkdocs nav: " + ", ".join(orphaned)
    )


def test_no_host_absolute_paths_outside_code() -> None:
    """Docs must not hard-code the owner's filesystem (``/home``, ``/mnt``)."""
    offenders: list[str] = []
    pages = [README, TUTORIAL, *sorted(DOCS.rglob("*.md"))]
    for page in pages:
        prose = _prose_without_code(page.read_text(encoding="utf-8"))
        for lineno, line in enumerate(prose.splitlines(), start=1):
            if _ABS_HOST_PATH.search(line):
                offenders.append(f"{page.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "host-absolute paths in docs:\n" + "\n".join(offenders)


def test_readme_first_screen_and_honest_limits() -> None:
    """The README shows the project, one command, one image, and its limits."""
    text = README.read_text(encoding="utf-8")
    first_screen = text.split("## ", 1)[0]

    matches = _README_IMAGE.findall(first_screen)
    assert matches, "README first screen needs an image under docs/assets/"
    assert (ROOT / matches[0]).is_file(), f"README image does not exist: {matches[0]}"

    assert "scripts/host_bootstrap.sh" in first_screen, (
        "README first screen must show the one-command start"
    )
    assert "## What this is not" in text, (
        "README must keep the honest 'What this is not' section"
    )
