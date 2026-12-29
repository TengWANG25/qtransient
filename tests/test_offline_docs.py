"""Verify the site's files on disk, including references inside downloads."""

import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import pytest
from conftest import needs_qiskit

import qtransient as qt


ROOT = Path(__file__).resolve().parents[1]


@needs_qiskit
def test_downloads_preserve_the_source_layout(tmp_path):
    for name in ("markdown_it", "mdit_py_plugins", "pygments"):
        pytest.importorskip(name, reason="needs the docs extra")
    site = tmp_path / "site"
    subprocess.run([sys.executable, str(ROOT / "tools/build_docs.py"), "--out", str(site)],
                   check=True, cwd=ROOT)
    files = site / "files"
    with ZipFile(files / f"qtransient-{qt.__version__}.zip") as source:
        for directory, pattern in (("docs", "*.md"), ("notebooks", "*.ipynb")):
            for original in (ROOT / directory).glob(pattern):
                relative = original.relative_to(ROOT)
                assert (files / relative).read_bytes() == source.read(f"qtransient/{relative.as_posix()}")

    pages = {page: page.read_text(encoding="utf-8") for page in site.rglob("*.html") if files not in page.parents}
    assert len(pages) > 60
    anchors = {page: set(re.findall(r' id="([^"]+)"', text)) for page, text in pages.items()}
    for page, text in pages.items():
        assert "{{" not in re.sub(r"<pre.*?</pre>", "", text, flags=re.S), page
        for link in re.findall(r'(?:href|src|data-file)="([^"]+)"', text):
            url = urlsplit(link)
            if not url.scheme:
                target = (page.parent / unquote(url.path)).resolve() if url.path else page
                assert target.exists(), (page, link)
                assert not url.fragment or target not in pages or unquote(url.fragment) in anchors[target], (page, link)

    search = json.loads((site / "search.js").read_text(encoding="utf-8").removeprefix("const SEARCH = ")[:-2])
    for link, *texts in search:
        page, _, anchor = link.partition("#")
        assert not anchor or anchor in anchors[site / page], link
        assert not re.search(r"\]\(|\*\*|``", texts[0] + texts[1])

    for doc in [*files.rglob("*.md"), *files.rglob("*.ipynb")]:
        body = doc.read_text(encoding="utf-8")
        if doc.suffix == ".ipynb":
            body = "\n".join("".join(cell["source"]) for cell in json.loads(body)["cells"]
                             if cell["cell_type"] == "markdown")
        for link in re.findall(r"\[[^\]\n]*\]\(([^)]+)\)", body):
            url = urlsplit(link)
            if not url.scheme and not url.netloc and url.path:
                target = (doc.parent / unquote(url.path)).resolve()
                assert target.is_relative_to(files) and target.exists(), (doc, link)
