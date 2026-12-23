"""Verify the site's files on disk, including references inside downloads."""

import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from conftest import needs_qiskit

import qtransient as qt


ROOT = Path(__file__).resolve().parents[1]


@needs_qiskit
def test_downloads_preserve_the_source_layout(tmp_path):
    site = tmp_path / "site"
    subprocess.run([sys.executable, str(ROOT / "tools/build_docs.py"), "--out", str(site)],
                   check=True, cwd=ROOT)
    files = site / "files"
    with ZipFile(files / f"qtransient-{qt.__version__}.zip") as source:
        for directory, pattern in (("docs", "*.md"), ("notebooks", "*.ipynb")):
            for original in (ROOT / directory).glob(pattern):
                relative = original.relative_to(ROOT)
                assert (files / relative).read_bytes() == source.read(f"qtransient/{relative.as_posix()}")

    html = (site / "index.html").read_text(encoding="utf-8")
    for link in re.findall(r'(?:href|src)="([^"]+)"', html):
        if link.startswith("#"):
            assert f'id="{link[1:]}"' in html
        elif not urlsplit(link).scheme:
            assert (site / link).is_file(), link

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
