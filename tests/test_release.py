"""A release names one version everywhere, and only its own tag can be published."""

from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from zipfile import ZipFile

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]


def check(*options):
    return subprocess.run([sys.executable, str(ROOT / "tools/check_release.py"), *options],
                          capture_output=True, text=True)


def distributions(folder, version, inside):
    """Write a wheel and a source archive that hold only their metadata."""
    folder.mkdir()
    data = f"Metadata-Version: 2.4\nName: qtransient\nVersion: {inside}\n".encode()
    with ZipFile(folder / f"qtransient-{version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"qtransient-{version}.dist-info/METADATA", data)
    with tarfile.open(folder / f"qtransient-{version}.tar.gz", "w:gz") as source:
        info = tarfile.TarInfo(f"qtransient-{version}/PKG-INFO")
        info.size = len(data)
        source.addfile(info, BytesIO(data))
    return str(folder)


def test_every_file_names_the_version_of_the_package():
    done = check()
    assert (done.returncode, done.stdout.strip()) == (0, qt.__version__), done.stderr


def test_only_the_tag_of_this_version_passes():
    for tag in ("v0.3.0", "refs/heads/main"):
        done = check("--tag", tag)
        assert done.returncode != 0 and "the tag" in done.stderr
    # Between releases the changelog begins with another heading and holds the tag back.
    heading = re.match(r"# (\S+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")).group(1)
    assert (check("--tag", f"v{qt.__version__}").returncode == 0) == (heading == qt.__version__)


def test_distributions_must_carry_the_version(tmp_path):
    good = distributions(tmp_path / "good", qt.__version__, qt.__version__)
    assert check("--dist", good).returncode == 0
    for name, inside in ((qt.__version__, "0.0.1"), ("0.0.1", "0.0.1")):
        done = check("--dist", distributions(tmp_path / f"{name}-{inside}", name, inside))
        assert done.returncode != 0 and "0.0.1" in done.stderr
