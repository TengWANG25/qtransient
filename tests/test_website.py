"""Check the texts from which tools/build_docs.py makes the website."""

import html
import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]
TEXTS = [*sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "notebooks").glob("*.ipynb")),
         *(ROOT / name for name in ("README.md", "CHANGELOG.md", "ROADMAP.md"))]


def formulas(path):
    """Formulas of a guide or tutorial, and whether each has a line of its own."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        text = "\n\n".join("".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "markdown")
    text = re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.S)
    return [(m[1] or m[2], bool(m[1])) for m in re.finditer(r"\$\$(.*?)\$\$|\$([^$\n]+)\$", text, re.S)]


@pytest.fixture(scope="module")
def pages():
    for name in ("markdown_it", "mdit_py_plugins", "pygments"):
        pytest.importorskip(name, reason="needs the docs extra")
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import pages
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return pages


@pytest.mark.parametrize("path", [path for path in TEXTS if path.suffix == ".md"], ids=lambda path: path.stem)
def test_github_keeps_the_formulas(path):
    # In Markdown a backslash in front of a punctuation mark vanishes, and GitHub applies this to
    # formulas too. So \, becomes a comma and \| a single bar. \thinspace and \Vert are safe.
    for tex, _ in formulas(path):
        assert not re.search(r"\\[^\w\s\\]|\\\\(?!\s*\n)", tex), tex


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_katex_sets_every_formula(tmp_path):
    found = [formula for path in TEXTS for formula in formulas(path)]
    assert len(found) > 600
    (tmp_path / "formulas.json").write_text(json.dumps(found), encoding="utf-8")
    script = """
        const katex = require(process.argv[1]);
        for (const [tex, displayMode] of require(process.argv[2])) katex.renderToString(tex, {displayMode});
    """
    subprocess.run(["node", "-e", script, str(ROOT / "website/katex/katex.min.js"), str(tmp_path / "formulas.json")],
                   check=True, timeout=300)


def test_navigation_has_every_guide_and_tutorial(pages):
    guides = [name for group in pages.GUIDES.values() for name in group if "." not in name]
    assert sorted(guides) == sorted(path.stem for path in (ROOT / "docs").glob("*.md"))
    assert sorted(pages.TUTORIALS) == sorted(path.stem for path in (ROOT / "notebooks").glob("*.ipynb"))


def test_reference_has_every_public_name(pages):
    shown = [pages.find(name) for names in pages.REFERENCE.values() for name in names]
    for part in ("", ".control", ".inverter", ".linsolve", ".powerflow", ".switching"):
        module = importlib.import_module(f"qtransient{part}")
        for name in module.__all__:
            thing = getattr(module, name)
            if not isinstance(thing, (ModuleType, str)):
                assert any(thing is other for other in shown), f"{module.__name__}.{name}"
    adders = {name for name in vars(qt.Circuit) if name.startswith("add_")}
    assert adders <= {name.rpartition(".")[2] for name in pages.REFERENCE["Circuits"]}
    assert not re.search(r"at 0x|``|:\w+:`|-{4}", pages.Reference().html)


@pytest.mark.parametrize("name", ["home.html", "validation.html"])
def test_differences_on_the_website_are_those_of_the_guides(name):
    """Every value in the tables is in the guide that its row links to."""
    page = (ROOT / "website" / name).read_text(encoding="utf-8")
    rows = [row for row in re.findall(r"<tr>(.*?)</tr>", page, re.S) if "<td>" in row]
    assert len(rows) > 8
    for row in rows:
        guide = (ROOT / re.search(r'href="repo:([^"#]+)', row)[1]).read_text(encoding="utf-8")
        numbers = {float(n.replace(",", "")) for n in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e-?\d+)?", guide)}
        for cell in re.findall(r"<td>(.*?)</td>", row, re.S)[1:]:
            cell = html.unescape(re.sub(r"<[^>]+>", "", cell))
            for value in re.findall(r"(\d+(?:\.\d+)?(?:e-?\d+)?) ?(?:°|µs|kA|kV|µV|mV|mA|MW|Hz|A|V|per unit)", cell):
                digits = len(value.partition(".")[2]) if "e" not in value else 15
                assert any(round(n, digits) == float(value) for n in numbers), (cell, value)
