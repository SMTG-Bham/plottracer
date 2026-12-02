"""Tests that the README keeps up with the source tree."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_layout_lists_every_module() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    layout = readme.split("## Project layout", 1)[1].split("\n## ", 1)[0]
    modules = {
        path.name
        for path in (ROOT / "src" / "plottracer").glob("*.py")
        if not path.name.startswith("_")
    }
    assert set(re.findall(r"── (\w+\.py) ", layout)) == modules
