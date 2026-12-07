"""Every Python example in the README and the docs site must at least parse."""

import ast
import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def _python_blocks(path: Path) -> list[tuple[int, str]]:
    text = path.read_text()
    blocks = []
    for match in re.finditer(r"^```python\n(.*?)^```", text, flags=re.S | re.M):
        line = text.count("\n", 0, match.start()) + 1
        blocks.append((line, match.group(1)))
    return blocks


def _is_signature_listing(code: str) -> bool:
    """The README's API reference lists signatures (`name: type = default`), not code."""
    return bool(re.search(r"^\s+\w+: [\w\[\]| .]+ = ", code, flags=re.M))


@pytest.mark.parametrize("path", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_python_examples_parse(path):
    for line, code in _python_blocks(path):
        if _is_signature_listing(code):
            continue
        # Examples use top-level `await`, as in a notebook or `python -m asyncio`.
        wrapped = "async def _example():\n" + textwrap.indent(code, "    ") + "\n    pass\n"
        try:
            ast.parse(wrapped)
        except SyntaxError as e:
            pytest.fail(f"{path.name}:{line + (e.lineno or 1) - 1}: {e.msg}")


def test_every_docs_page_is_in_the_navigation():
    config = (ROOT / "zensical.toml").read_text()
    pages = {str(p.relative_to(ROOT / "docs")) for p in (ROOT / "docs").rglob("*.md")}
    listed = set(re.findall(r'= "([\w/.-]+\.md)"', config))

    assert pages == listed
