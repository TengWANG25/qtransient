"""Check that a release names one version everywhere.

    python tools/check_release.py                  the files of the source tree
    python tools/check_release.py --tag v1.0.0     also the tag and the changelog
    python tools/check_release.py --dist dist      also the wheel and the source archive

Prints the version, or says what differs and fails.
"""

import argparse
from email import message_from_bytes
from pathlib import Path
import re
import sys
import tarfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "pyproject.toml": r'^version = "(.+)"$',
    "src/qtransient/__init__.py": r'^__version__ = "(.+)"$',
    "CITATION.cff": r"^version: (.+)$",
}


def read(name, pattern):
    match = re.search(pattern, (ROOT / name).read_text(encoding="utf-8"), re.M)
    return match.group(1) if match else "no version"


def check(tag=None, dist=None):
    """Return the version and a list of everything that does not fit it."""
    versions = {name: read(name, pattern) for name, pattern in FILES.items()}
    version = versions["pyproject.toml"]
    if tag is not None:
        # Between releases the changelog may begin with "Unreleased". A tag needs its own entry.
        versions["CHANGELOG.md"] = read("CHANGELOG.md", r"\A# (\S+)")
        versions["the tag"] = tag[1:] if tag.startswith("v") else tag
    if dist is not None:
        wheel, source = f"qtransient-{version}-py3-none-any.whl", f"qtransient-{version}.tar.gz"
        found = sorted(path.name for path in Path(dist).iterdir())
        if found != sorted((wheel, source)):
            return version, [f"{dist} holds {', '.join(found) or 'nothing'}"]
        with ZipFile(Path(dist) / wheel) as archive:
            data = {wheel: archive.read(f"qtransient-{version}.dist-info/METADATA")}
        with tarfile.open(Path(dist) / source) as archive:
            data[source] = archive.extractfile(f"qtransient-{version}/PKG-INFO").read()
        for name, metadata in data.items():
            versions[name] = message_from_bytes(metadata)["Version"]
    return version, [f"{name} has {value}" for name, value in versions.items() if value != version]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", help="the tag to publish, for example v1.0.0")
    parser.add_argument("--dist", type=Path, help="folder with the built wheel and source archive")
    options = parser.parse_args()
    version, wrong = check(options.tag, options.dist)
    if wrong:
        sys.exit(f"pyproject.toml has {version}, but " + " and ".join(wrong) + ".")
    print(version)
