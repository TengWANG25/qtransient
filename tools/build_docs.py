"""Build the offline documentation with python tools/build_docs.py [--out PATH]."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Use the example and implementation shipped in this source tree.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

import qtransient as qt
from line_energization import build_circuit

ASSETS = ("index.html", "style.css", "app.js", "mark.svg")
DOWNLOADS = (
    "benchmarks/emt_accuracy.csv",
    "benchmarks/scaling.csv",
    "benchmarks/validation.csv",
    "benchmarks/power_flow.csv",
    "docs/accuracy.md",
    "docs/benchmarking.md",
    "docs/validation.md",
    "docs/measurement.md",
    "docs/switching.md",
    "docs/power_flow.md",
    "notebooks/01_line.ipynb",
    "notebooks/02_accuracy.ipynb",
    "notebooks/03_power_flow.ipynb",
    "notebooks/04_solver_study.ipynb",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "ROADMAP.md",
    "LICENSE",
)
# Publish only release inputs, even in a checkout with build outputs or private files.
SOURCE_PATTERNS = (
    *DOWNLOADS,
    *(f"website/{name}" for name in ASSETS),
    ".gitignore", "CHANGELOG.md", "MANIFEST.in", "README.md", "PYPI.md", "pyproject.toml",
    ".github/ISSUE_TEMPLATE/*.yml", ".github/pull_request_template.md",
    ".github/workflows/*.yml", "benchmarks/emt_accuracy.png", "docs/*.md",
    "examples/*.py", "examples/line_energization.png", "examples/ieee118_power_flow.png",
    "notebooks/README.md", "src/qtransient/*.py", "src/qtransient/linsolve/*.py",
    "src/qtransient/powerflow/*.py", "tests/conftest.py", "tests/test_*.py",
    "tools/build_docs.py", "website/README.md",
)
CLOCKS = range(5, 9)


def parse_value(key, value):
    if value == "":
        return None
    if key in {"case", "node", "method"}:
        return value
    if key in {"steps", "clock_qubits", "logical_calls", "modeled_qubits"}:
        return int(value)
    return float(value)


def benchmark_rows():
    with (ROOT / "benchmarks/emt_accuracy.csv").open(encoding="utf-8", newline="") as f:
        rows = [{k: parse_value(k, v) for k, v in row.items()} for row in csv.DictReader(f)]

    # The explorer needs exactly one row per network, time step, clock and strategy.
    expected = {
        (case, dt, m, method)
        for case, dt in (("line", 20e-6), ("line", 10e-6), ("rlc", 10e-6))
        for m in CLOCKS
        for method in ("unrefined", "fixed_2", "adaptive")
    }
    keys = {(r["case"], r["dt_s"], r["clock_qubits"], r["method"]) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("Expected all 36 distinct benchmark configurations")
    return rows


def line_traces(rows):
    """Check the full 20 ms runs before keeping the first 5 ms for the plot."""
    dt, end = 20e-6, 0.02
    circuit = build_circuit()
    ref = qt.simulate(circuit, dt, end)
    lu = ref.v("n4")
    traces = {"lu": lu[:251].tolist()}
    for m in CLOCKS:
        row = next(r for r in rows if r["case"] == "line" and r["dt_s"] == dt
                   and r["clock_qubits"] == m and r["method"] == "unrefined")
        if row["node"] != "n4" or row["end_s"] != end or row["steps"] != len(lu) - 1:
            raise ValueError("Unexpected line benchmark node or time grid")
        run = qt.simulate(circuit, dt, end, qt.HHLSolver(clock_qubits=m))
        v = run.v("n4")
        metrics = {
            "lu_peak_v": lu.max(),
            "lu_peak_time_s": ref.t[lu.argmax()],
            "peak_v": v.max(),
            "peak_time_s": run.t[v.argmax()],
            "max_error_v": np.abs(v - lu).max(),
        }
        for field, actual in metrics.items():
            if not np.isclose(actual, row[field], rtol=1e-8, atol=1e-12):
                raise ValueError(f"{m} clock qubits, {field} = {actual}, CSV has {row[field]}")
        traces[str(m)] = v[:251].tolist()
    return traces


def scaling_rows(rows):
    """Select the two adaptive strategies for every visible configuration."""
    expected = {(r["case"], r["dt_s"], r["clock_qubits"], scaling)
                for r in rows for scaling in ("none", "diagonal")}
    result = []
    with (ROOT / "benchmarks/scaling.csv").open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["method"] != "adaptive":
                continue
            key = r["case"], float(r["dt_s"]), int(r["clock_qubits"]), r["scaling"]
            if key not in expected or r["target_met"] != "True" or float(r["target_v"]) != 1e-3:
                raise ValueError(f"unexpected scaling result {key}")
            expected.remove(key)
            result.append(dict(case=key[0], dt_s=key[1], clock_qubits=key[2], scaling=key[3],
                               condition=float(r["solver_kappa"]), error=float(r["max_error_v"]),
                               calls=int(r["logical_calls"]), attempts=float(r["expected_attempts"])))
    if expected:
        raise ValueError("incomplete scaling study")
    return result


def source_files():
    paths = {path for pattern in SOURCE_PATTERNS for path in ROOT.glob(pattern)}
    for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Unexpected source path {path}")
        if not path.name.startswith(".") or path.name == ".gitignore":
            yield path.relative_to(ROOT).as_posix()


def build(out):
    out = out.resolve()
    sources = list(source_files())
    if out == ROOT or out in ROOT.parents or any(out in (ROOT / name).parents for name in sources):
        raise ValueError("Choose a separate site output directory")
    rows = benchmark_rows()
    data = json.dumps({"rows": rows, "traces": line_traces(rows),
                       "scaling": scaling_rows(rows)}, allow_nan=False)
    files = out / "files"
    files.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        (out / name).write_bytes((ROOT / "website" / name).read_bytes())
    (out / "data.js").write_text(f"const DATA = {data};\n", encoding="utf-8", newline="\n")
    for name in DOWNLOADS:
        target = "LICENSE.txt" if name == "LICENSE" else Path(name).name
        (files / target).write_bytes((ROOT / name).read_bytes())

    with ZipFile(files / f"qtransient-{qt.__version__}.zip", "w") as archive:
        for name in sources:
            # Stable timestamps and permissions independent of the host checkout.
            info = ZipInfo(f"qtransient/{name}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    print(f"Built {out / 'index.html'} with 36 baseline, 24 adaptive scaling rows and 5 traces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "site-output")
    build(parser.parse_args().out)
