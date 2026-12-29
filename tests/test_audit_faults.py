"""Round-trip a fresh archive and detect corruption without external data or NWQLib."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    folder = tmp_path_factory.mktemp("faults")
    subprocess.run([sys.executable, str(EXAMPLES / "score_faults.py"), "--hhl-only", "--out", str(folder)],
                   check=True, timeout=300)
    return folder


@pytest.fixture
def audit(archive, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from audit_faults import audit
    folder = tmp_path / "changed"
    shutil.copytree(archive, folder)
    return folder, audit


def test_protocol_metadata(audit):
    folder, check = audit
    path = folder / "fault_systems.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["environment"]["lu_max_calls"] == 1 and "max_calls" not in data["environment"]
    data["measurement_seeds"].pop()
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="measurement seeds"):
        check(folder, hhl_only=True)


def test_audit_cli(archive):
    command = [sys.executable, str(EXAMPLES / "audit_faults.py"), str(archive)]
    report = json.loads(subprocess.check_output([*command, "--hhl-only"], text=True))
    assert (report["systems"], report["groups"], report["trials"]) == (6, 24, 546)
    assert report["solved"] + report["failed"] == 546 and 0 < report["failed"] < 546
    assert subprocess.run(command, capture_output=True).returncode != 0  # missing QSVT


@pytest.mark.parametrize("field", ["A", "b", "previous_v", "reference_v", "rhs_a", "limit"])
def test_changed_equations(audit, field):
    folder, check = audit
    path = folder / "fault_systems.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    system = data["systems"][1]
    if field == "limit":
        system[field] *= 2
    elif field == "A":
        system[field][0][0] += 1
    else:
        system[field][0] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        check(folder, hhl_only=True)


@pytest.mark.parametrize("table,field,value", [
    ("trials", "seed", "31"), ("trials", "policy", "six-calls"), ("trials", "calls", "1"),
    ("trials", "imbalance", "nan"), ("trials", "solved", "True"), ("trials", "uses", "1e30"),
    ("solvers", "mean_runs", "0"), ("solvers", "solved", "1"), ("solvers", "max_calls", "7"),
])
def test_changed_failed_trials_and_totals(audit, table, field, value):
    folder, check = audit
    path = folder / f"fault_{table}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # The first 4096-copy group misses the target. Its costs count too.
    row = next(t for t in rows if t["copies"] == "4096")
    assert row[field] != value
    row[field] = value
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        check(folder, hhl_only=True)
