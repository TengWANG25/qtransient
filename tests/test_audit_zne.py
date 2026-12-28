"""Check the standalone folding audit on synthetic measurements of both signs."""

import csv
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "audit_zne.py"
audit = runpy.run_path(str(SCRIPT))["audit"]


@pytest.fixture
def rows():
    data = []
    trials = product(("fake_lima", "fake_manila"), ("full", "assignment"), (17, 42, 97))
    for seed, (backend, noise, compiler) in enumerate(trials):
        for sign, x, y in [(1, 384, 320), (-1, 128, 192)]:
            data.append(dict(mode="local_aer", backend=backend, noise=noise,
                             compile_seed=compiler, repeat=1, sample_seed=seed, polarity=sign,
                             measured_qubit=2, cx=10, folded_cx=30, depth=24, folded_depth=42,
                             shots_per_block=512, cal0=992, cal1=32, base3=3*x, base4=4*x,
                             base6=6*x, base8=8*x, fold1=y, fold2=2*y, resolved=True,
                             target_v=sign*2/3, raw_v=sign/2, readout_v=sign*8/15,
                             zne_v=sign*5/8, combined_v=sign*2/3))
    return data


def write(tmp_path, rows):
    path = tmp_path / "study.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_stdlib_cli_and_costs(tmp_path, rows):
    command = [sys.executable, "-I", "-S", str(SCRIPT), str(write(tmp_path, rows[::-1]))]
    result = subprocess.run(command + ["--repeats", "1"], check=True, capture_output=True)
    report = json.loads(result.stdout)
    assert report["shots"] == 24 * 7168
    assert set(report["by_noise"]) == {"full", "assignment"}
    for s in report["by_noise"].values():
        assert s["rows"] == s["improved"] == 12
        assert s["mae_mv"] == pytest.approx(dict(raw=1000/6, readout=2000/15, zne=1000/24, combined=0))
        assert s["cx_executions"] == dict(raw=120*4096, readout=120*2048,
                                         zne=120*6144, combined=120*3072)
    assert subprocess.run(command, capture_output=True).returncode == 2


def test_uneven_blocks_asymmetric_calibration_and_mixed_routes(tmp_path, rows):
    rows[0].update(cal0=1000, cal1=96, base3=1200, base4=1520, base6=2024, base8=2800,
                   fold1=292, fold2=676, raw_v=752/2048, zne_v=324/1024, readout_v=424/904,
                   combined_v=720/904)
    for r in (rows[0], rows[6]):
        r.update(cx=12, folded_cx=36)
    s = audit(write(tmp_path, rows), 1)["by_noise"]["full"]
    assert s["mae_mv"]["combined"] == pytest.approx((720/904 - 2/3)*1000/12)
    assert s["cx_executions"]["combined"] == 122*3072


def test_ties_losses_and_unresolved_do_not_disappear(tmp_path, rows):
    rows[0].update(fold1=384, fold2=768, zne_v=.5, combined_v=8/15)
    rows[1].update(fold1=64, fold2=128, zne_v=-.375, combined_v=-.4)
    rows[2].update(cal0=500, cal1=500, resolved=False, combined_v="", readout_v="")
    s = audit(write(tmp_path, rows), 1)["by_noise"]["full"]
    assert s["ties"] == s["worse"] == s["unresolved"] == 1
    assert s["improved"] == 9
    assert s["mae_mv"]["combined"] == pytest.approx(400/11)
    assert s["cx_executions"]["combined"] == 120*3072
    for r in rows:
        r.update(cal0=512, cal1=512, resolved=False, combined_v="", readout_v="")
    s = audit(write(tmp_path, rows), 1)["by_noise"]["full"]
    assert s["mae_mv"]["combined"] is s["mae_mv"]["readout"] is None
    assert s["mae_mv"]["raw"] == pytest.approx(1000/6)


@pytest.mark.parametrize("damage", [
    dict(mode="physical"), dict(polarity=0), dict(repeat=3), dict(noise="other"),
    dict(measured_qubit=5), dict(cx=0, folded_cx=0), dict(folded_cx=31), dict(depth=0),
    dict(folded_depth=23), dict(folded_depth=45), dict(shots_per_block=1024),
    dict(cal1=-1), dict(cal0=1025), dict(cal1=1000), dict(resolved=False), dict(resolved=""),
    dict(base3=1023), dict(base4=1151), dict(base6=2600), dict(base8=2000),
    dict(fold1=127), dict(fold2=319), dict(fold2=900), dict(raw_v="nan"),
    dict(combined_v=0), dict(zne_v="inf"), dict(readout_v=.5), dict(target_v=1),
])
def test_reject_invalid_record(tmp_path, rows, damage):
    rows[0].update(damage)
    with pytest.raises(ValueError, match="line 2"):
        audit(write(tmp_path, rows), 1)


def test_trial_identities(tmp_path, rows):
    with pytest.raises(ValueError, match="duplicate"):
        audit(write(tmp_path, rows + rows[:1]), 1)
    with pytest.raises(ValueError, match="incomplete"):
        audit(write(tmp_path, rows[:-1]), 1)
    rows[0]["measured_qubit"] = 1
    with pytest.raises(ValueError, match="route"):
        audit(write(tmp_path, rows), 1)
    rows[0].update(measured_qubit=2, sample_seed=7)
    with pytest.raises(ValueError, match="seed"):
        audit(write(tmp_path, rows), 1)
    rows[1]["sample_seed"] = 7
    with pytest.raises(ValueError, match="reused"):
        audit(write(tmp_path, rows), 1)
