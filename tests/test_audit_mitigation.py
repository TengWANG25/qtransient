"""Exercise the standalone RC counts audit on a synthetic single repetition."""

import csv
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "audit_mitigation.py"
audit = runpy.run_path(str(SCRIPT))["audit"]


@pytest.fixture
def rows():
    records = []
    trials = product(("fake_lima", "fake_manila"), ("assignment", "full"), (17, 42, 97))
    for seed, (backend, noise, compiler) in enumerate(trials):
        for sign, zeros in [(1, 768), (-1, 256)]:
            records.append(dict(mode="local_aer", backend=backend, noise=noise, compile_seed=compiler,
                                repeat=1, sample_seed=seed, polarity=sign, measured_qubit=1,
                                shots_per_block=1024, shared_a=zeros, shared_b=zeros,
                                raw_a=zeros, raw_b=zeros, cal0=896, cal1=128, scale_v=1,
                                raw_v=sign / 2, shared_v=sign / 2, contrast=.75,
                                target_v=sign * 2 / 3, corrected_v=sign * 2 / 3, resolved=True,
                                lo_v=sign * 2 / 3 - .08, hi_v=sign * 2 / 3 + .08))
    return records


def write(tmp_path, rows):
    path = tmp_path / "counts.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_cli_works_without_site_packages(tmp_path, rows):
    path = write(tmp_path, rows[::-1])
    command = [sys.executable, "-I", "-S", str(SCRIPT), str(path)]
    result = subprocess.run(command + ["--repeats", "1"], capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["shots"] == 24 * 6144
    assert report["raw_shots"] == report["mitigated_shots"] == 24 * 4096
    assert report["shared_shots"] == 24 * 2048
    assert report["by_backend"]["fake_manila"]["assignment"]["rows"] == 6
    for summary in report["by_noise"].values():
        assert summary["improved"] == summary["target_in_interval"] == 12
        assert summary["corrected_mae_v"] == 0
        assert summary["raw_mae_v"] == summary["shared_mae_v"] == pytest.approx(1 / 6)
    assert subprocess.run(command, capture_output=True).returncode == 2


def test_equal_cost_losers_ties_and_unresolved_stay_visible(tmp_path, rows):
    rows[0].update(cal0=704, cal1=320, contrast=.375, corrected_v=4/3, lo_v="", hi_v="")
    rows[1].update(cal0=1024, cal1=0, contrast=1, corrected_v=-.5, lo_v=-.55, hi_v=-.45)
    rows[2].update(cal0=512, cal1=512, contrast=0, raw_a=512, raw_v=.375,
                   resolved=False, corrected_v="", lo_v="", hi_v="")
    s = audit(write(tmp_path, rows), 1)["by_noise"]["assignment"]
    assert s["unresolved"] == s["empty_intervals"] == 1
    assert s["improved"] == s["target_in_interval"] == 9
    assert s["worse"] == s["ties"] == 1
    assert s["raw_mae_v"] > s["paired_raw_mae_v"] == pytest.approx(1 / 6)
    assert s["corrected_mae_v"] == pytest.approx((2/3 + 1/6) / 11)


def test_no_resolved_pairs(tmp_path, rows):
    for row in rows:
        row.update(cal0=500, cal1=500, contrast=0, resolved=False, corrected_v="", lo_v="", hi_v="")
    model = audit(write(tmp_path, rows), 1)["by_noise"]["full"]
    assert model["unresolved"] == 12
    assert model["paired_raw_mae_v"] is model["corrected_mae_v"] is None


@pytest.mark.parametrize("change", [
    {"mode": "physical"}, {"noise": "other"}, {"measured_qubit": 5},
    {"repeat": 2}, {"polarity": -1}, {"backend": "other"}, {"compile_seed": 18},
    {"shared_a": -1}, {"cal0": 1025}, {"raw_b": .1}, {"shots_per_block": 2048},
    {"lo_v": .8}, {"hi_v": "NaN"}, {"target_v": 0}, {"raw_v": "inf"}, {"scale_v": 2},
    {"corrected_v": 0}, {"contrast": .5}, {"resolved": False}, {"shared_v": .2},
    {"cal0": 128, "contrast": 0}, {"lo_v": "", "hi_v": ""},
])
def test_invalid_record(tmp_path, rows, change):
    rows[0].update(change)
    with pytest.raises(ValueError, match="line 2"):
        audit(write(tmp_path, rows), 1)


def test_changed_wire_across_noise_models(tmp_path, rows):
    rows[0]["measured_qubit"] = 2
    with pytest.raises(ValueError, match="wire"):
        audit(write(tmp_path, rows), 1)


def test_incomplete_and_reused_seed(tmp_path, rows):
    with pytest.raises(ValueError, match="incomplete"):
        audit(write(tmp_path, rows[:-1]), 1)
    rows[0]["sample_seed"] = 3
    with pytest.raises(ValueError, match="line 3.*seed"):
        audit(write(tmp_path, rows), 1)
    rows[0]["sample_seed"] = rows[1]["sample_seed"] = rows[2]["sample_seed"]
    with pytest.raises(ValueError, match="seed"):
        audit(write(tmp_path, rows), 1)
