"""Tests that the README keeps up with the source tree and the code."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
EXAMPLES = [
    pytest.param(
        match.group(1), id=f"line {README[: match.start()].count(chr(10)) + 1}"
    )
    for match in re.finditer(r"^```python\n(.*?)^```", README, re.DOTALL | re.MULTILINE)
]


def test_layout_lists_every_module() -> None:
    layout = README.split("## Project layout", 1)[1].split("\n## ", 1)[0]
    modules = {
        path.name
        for path in (ROOT / "src" / "plottracer").glob("*.py")
        if not path.name.startswith("_")
    }
    assert set(re.findall(r"── (\w+\.py) ", layout)) == modules


@pytest.mark.parametrize("code", EXAMPLES)
def test_python_examples_run_and_print_what_they_say(
    code: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each example runs on its own, and prints what its ``# ...`` comment shows.

    A comment that ends ``, ...`` gives the first lines printed, joined by
    commas.
    """
    monkeypatch.chdir(ROOT)
    exec(compile(code, "README.md", "exec"), {})  # noqa: S102
    printed = capsys.readouterr().out.splitlines()
    (expected,) = re.findall(r"print\(.*\)\s+# (.*)", code) or [None]
    if expected is None:
        assert not printed
    elif expected.endswith(", ..."):
        shown = expected.removesuffix(", ...").split(", ")
        assert printed[: len(shown)] == shown
    else:
        assert printed == [expected]
