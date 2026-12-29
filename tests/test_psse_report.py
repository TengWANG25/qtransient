"""The report must distinguish parse failures, coverage, model changes and startup."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from qtransient import powerflow as pf

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RAW, DYR = EXAMPLES / "two_area.raw", EXAMPLES / "two_area.dyr"


def changed(tmp_path, path, old, new):
    out = tmp_path / path.name
    text = path.read_text(encoding="utf-8")
    assert old in text
    out.write_text(text.replace(old, new), encoding="utf-8")
    return out


def test_every_record_retained_can_still_mean_review():
    r = pf.psse_report(RAW, DYR, check_start=True)
    assert r["status"] == "review" and r["circuit_built"] and r["errors"] == []
    assert len(r["records"]) == 12 and not r["left_out"]
    assert [v["line"] for v in r["records"] if v["adjustments"]] == [12, 13, 14, 15]
    assert r["start"]["samples"] == 401 and r["start"]["buses"] == 4
    assert 0 <= r["start"]["max_relative_drift"] < 1e-7
    json.dumps(r, allow_nan=False)


def test_unmatched_and_duplicate_ids(tmp_path):
    raw = changed(tmp_path, RAW, "1, '1', 700.0", "1, 'a', 700.0")
    r = pf.psse_report(raw, DYR)
    assert r["status"] == "blocked" and not r["circuit_built"]
    assert [(u["ident"], u["status"]) for u in r["units"] if u["bus"] == 1] == [
        ("1", "DYR only"), ("A", "missing dynamics")]
    raw = changed(tmp_path, RAW, "2, '1', 700.0", "1, '1', 700.0")
    r = pf.psse_report(raw, DYR)
    assert r["units"][0]["raw_rows"] == 2
    assert r["status"] == "blocked" and "duplicate RAW ID" in r["errors"][0]


def test_plain_mapping_and_unused_unit(tmp_path):
    path = tmp_path / "simple.dyr"
    sources = "".join(f"{i} 'GENCLS' 1 0 0 /\n" for i in range(1, 5))
    path.write_text(sources)
    r = pf.psse_report(RAW, path)
    assert r["status"] == "mapped" and r["start"] is None
    assert all(u["kind"] == "source" for u in r["units"])
    path.write_text(sources + "99 'GENCLS' 1 0 0 /\n")
    r = pf.psse_report(RAW, path)
    assert r["units"][-1]["status"] == "DYR only" and r["status"] == "review"
    path.write_text(sources + "1 'TGOV1' 1 .05 .1 1 0 .2 .5 0 /\n")
    r = pf.psse_report(RAW, path)
    assert r["status"] == "review" and r["left_out"] == {"TGOV1": 1}
    assert "TGOV1" in r["warnings"][0] and r["records"][-1]["reason"]


def test_no_automatic_replacement(tmp_path):
    path = changed(tmp_path, DYR, "IEEEST", "OTHER")
    r = pf.psse_report(RAW, path)
    assert r["status"] == "blocked" and "4 OTHER" in r["errors"][0]
    r = pf.psse_report(RAW, path, replace={"OTHER": None})
    assert r["status"] == "review" and r["left_out"] == {"OTHER": 4}
    assert r["records"][-1]["reason"]
    r = pf.psse_report(RAW, path, replace={"OTHER": "IEEEST"})
    assert r["records"][-1]["replacement"] == "IEEEST" and not r["left_out"]


def test_both_parse_errors_are_reported(tmp_path):
    raw = changed(tmp_path, RAW, "1, '1', 700.0", "1.9, '1', 700.0")
    dyr = changed(tmp_path, DYR, "6.175", "NaN")
    r = pf.psse_report(raw, dyr, check_start=True)
    assert r["status"] == "blocked" and r["start"] is None
    assert [error.split(":")[0] for error in r["errors"]] == ["RAW", "DYR"]


@pytest.mark.parametrize("strict, code", [(True, 1), (False, 0)])
def test_cli_status(tmp_path, strict, code):
    path = tmp_path / "report.json"
    cmd = [sys.executable, EXAMPLES / "psse/import_report.py", RAW, DYR, "--out", path]
    assert subprocess.run(cmd + (["--strict"] if strict else [])).returncode == code
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "review"
