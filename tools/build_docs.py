"""Build the documentation website with python tools/build_docs.py [--out PATH].

It needs the extras quantum and docs of the package. The pages come from tools/pages.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import posixpath
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Use the example and implementation shipped in this source tree.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples"), str(ROOT / "tools")]

import pages
import qtransient as qt
from line_energization import build_circuit
from fault_clearing import CLEAR, END, ON, continuous, feeder
from qtransient.switching import simulate_switched
from qtransient.inverter import cycle_metrics, three_phase_inverter
from validate_inverter import exact_delta
from validate_readout import RAMP_S, compare as compare_ramp, ramp_circuit
from readout_study import DT as PROBE_DT, network
from qtransient.measurement import prepare_hhl_readout
from qtransient.probe import voltage_probe

# Copied to the site as they are. The other files in website/ are parts of its pages.
ASSETS = tuple(sorted(path.relative_to(ROOT / "website").as_posix() for pattern in (
    "style.css", "site.js", "quantum.js", "mark.svg", "preview.png", "fonts/*", "katex/*", "katex/fonts/*")
    for path in (ROOT / "website").glob(pattern) if path.is_file()))
DOWNLOADS = (
    "docs/control.md",
    "benchmarks/control.csv",
    "docs/steady_start.md",
    "benchmarks/steady_start.csv",
    "benchmarks/power_flow_start.csv",
    "docs/case_to_circuit.md",
    "benchmarks/case_to_circuit.csv",
    "docs/psse.md",
    "benchmarks/psse_files.csv",
    "benchmarks/psse_dynamics.csv",
    "benchmarks/psse_dyr_files.csv",
    "docs/transformer.md",
    "benchmarks/transformer.csv",
    "docs/line.md",
    "benchmarks/line.csv",
    "docs/rectifier.md",
    "benchmarks/rectifier.csv",
    "docs/grid_following.md",
    "benchmarks/grid_following.csv",
    "benchmarks/grid_following_stability.csv",
    "docs/grid_forming.md",
    "benchmarks/grid_forming.csv",
    "benchmarks/grid_forming_stability.csv",
    "docs/battery.md",
    "benchmarks/battery.csv",
    "benchmarks/battery_stability.csv",
    "docs/induction_motor.md",
    "benchmarks/motor.csv",
    "docs/single_phase_motor.md",
    "benchmarks/single_phase_motor.csv",
    "docs/composite_load.md",
    "benchmarks/composite_load.csv",
    "docs/data_center.md",
    "benchmarks/data_center.csv",
    "docs/synchronous_generator.md",
    "benchmarks/generator.csv",
    "docs/generator_controls.md",
    "benchmarks/generator_controls.csv",
    "docs/models.md",
    "benchmarks/models.csv",
    "docs/api_compatibility.md",
    "docs/replication.md",
    "benchmarks/hardware.csv",
    "benchmarks/readout_spice.csv",
    "benchmarks/mesh_validation.csv",
    "notebooks/09_hardware.ipynb",
    "docs/hardware.md",
    "docs/readout_spice.md",
    "docs/mesh_validation.md",
    "benchmarks/large_networks.csv",
    "notebooks/08_scaling.ipynb",
    "docs/large_networks.md",
    "docs/signed_hhl.md",
    "docs/linear_systems.md",
    "benchmarks/linear_systems.csv",
    "docs/qsvt.md",
    "benchmarks/qsvt.csv",
    "docs/synthetic.md",
    "benchmarks/readout.csv",
    "docs/readout.md",
    "notebooks/07_readout.ipynb",
    "benchmarks/emt_accuracy.csv",
    "benchmarks/scaling.csv",
    "benchmarks/validation.csv",
    "benchmarks/power_flow.csv",
    "benchmarks/fault_clearing.csv",
    "benchmarks/spice.csv",
    "benchmarks/inverter.csv",
    "benchmarks/inverter_spice.csv",
    "docs/inverter.md",
    "docs/inverter_spice.md",
    "docs/mutual.md",
    "notebooks/06_inverter.ipynb",
    "docs/spice.md",
    "docs/switched_accuracy.md",
    "notebooks/05_fault_clearing.ipynb",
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
    *(f"website/{name}" for name in ASSETS), "website/*.html",
    ".gitignore", "CHANGELOG.md", "MANIFEST.in", "README.md", "PYPI.md", "pyproject.toml",
    ".github/ISSUE_TEMPLATE/*.yml", ".github/pull_request_template.md",
    ".github/workflows/*.yml", "benchmarks/emt_accuracy.png", "benchmarks/linear_systems.png",
    "benchmarks/two_area_andes.csv", "benchmarks/ieee39_andes.csv", "docs/*.md",
    "examples/*.py", "examples/first_simulation.png", "examples/closed_loop_converter.png",
    "examples/transformer_fault.png",
    "examples/line_reclosing.png", "examples/rectifier_sag.png", "examples/line_energization.png",
    "examples/solar_plant_fault.png", "examples/data_center_battery.png", "examples/motor_start.png",
    "examples/standby_generator.png", "examples/data_center_island.png", "examples/delayed_voltage_recovery.png",
    "examples/composite_loads_ieee39.png", "examples/data_centers_ieee39.png",
    "examples/cable_switch_off.png", "examples/two_area_system.png", "examples/ieee39_fault.png",
    "examples/ieee118_power_flow.png", "examples/two_area_stabilizer.png", "examples/psse_dynamics.png",
    "examples/two_area.raw", "examples/two_area.dyr",
    "notebooks/README.md", "src/qtransient/*.py", "src/qtransient/data/*.json", "src/qtransient/linsolve/*.py",
    "src/qtransient/powerflow/*.py", "tests/conftest.py", "tests/test_*.py",
    "tools/*.py", "website/README.md",
    "benchmarks/feedback/*.csv", "benchmarks/feedback/*.png",
    "benchmarks/krylov/*.csv", "benchmarks/krylov/*.png",
    "benchmarks/one_line_flow/*.csv", "benchmarks/one_line_flow/*.png",
    "benchmarks/statistical_switching/*.csv", "benchmarks/statistical_switching/*.png",
    "benchmarks/oracle/*.csv", "benchmarks/oracle/*.png",
    "examples/pscad/*.py", "examples/pscad/*.bat", "examples/pscad/*.csv", "examples/pscad/*.png",
    "examples/pscad/results/*.csv", "examples/psse/*.py",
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


def fault_traces():
    """Generate the three curves, checking them against the archived ngspice runs."""
    circuit, events = feeder()
    cases = {}
    with (ROOT / "benchmarks/spice.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["case"] != "fault":
                continue
            dt = float(row["dt_s"])
            key = round(dt * 1e6)
            ref = simulate_switched(circuit, dt, END, events, align_events=True)
            t, v = ref.t, ref.v("out")
            _, exact = continuous(t)
            peak = float(v[t > CLEAR].max())
            observed = float(row["lu_vs_ngspice_v"])
            difference = float(np.abs(v - exact).max())
            # The difference in two maximum errors is at most the maximum
            # discrepancy between their references (plus CSV rounding).
            if (key in cases or len(t) - 1 != int(row["steps"])
                    or abs(difference - observed) > float(row["ngspice_vs_continuous_v"]) + 1e-8
                    or float(row["hhl_vs_lu_v"]) > float(row["hhl_solver_bound_v"])
                    or float(row["hhl_solver_bound_v"]) > 1e-3):
                raise ValueError(f"inconsistent fault data at {key} microseconds")
            cases[key] = dict(samples=np.round(np.column_stack([1000 * t, v, exact]), 7).tolist(),
                              peak=peak, spice=observed, solver=float(row["hhl_vs_lu_v"]))
    if set(cases) != {20, 10, 5}:
        raise ValueError("expected three fault time steps")
    return dict(start=1000 * ON, stop=1000 * CLEAR, cases=cases)


def inverter_traces():
    """Solve both load cases. Check the balanced waveform before rounding for display."""
    with (ROOT / "benchmarks/inverter_spice.csv").open(encoding="utf-8", newline="") as stream:
        check = next(row for row in csv.DictReader(stream) if float(row["dt_s"]) == 20e-6)
    with (ROOT / "benchmarks/inverter.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(m, scaling) for m in range(6, 10) for scaling in ("none", "diagonal")}
    if len(rows) != 8 or {(int(r["clock_qubits"]), r["scaling"]) for r in rows} != expected:
        raise ValueError("incomplete inverter study")
    data = {}
    for resistance in (6, 3):
        circuit, gates = three_phase_inverter(resistance_ohm=(resistance, 6, 6))
        run = simulate_switched(circuit, 20e-6, .04, gates, align_events=True)
        coils = np.column_stack([run.i(name) for name in ("Lab", "Lbc", "Lca")])
        lines = coils - np.roll(coils, 1, axis=1)
        if resistance == 6:
            delta = np.max(np.abs(coils - exact_delta(run.t)))
            if abs(delta - float(check["lu_vs_exact_a"])) > 1e-8:
                raise ValueError("balanced inverter differs from recorded waveform check")
            balanced_c = lines[:, 2]
        elif not np.allclose(lines[:, 2], balanced_c, atol=1e-10, rtol=0):
            raise ValueError("line C changed unexpectedly")
        rms = [cycle_metrics(run.t, v).rms for v in np.column_stack([coils, lines]).T]
        if resistance == 6 and any(abs(float(r["lu_ab_rms_a"]) - rms[0]) > 1e-8 for r in rows):
            raise ValueError("inverter RMS mismatch")
        keep = run.t >= .02
        data[resistance] = dict(
            samples=np.round(np.column_stack([run.t * 1000, coils, lines])[keep], 7).tolist(),
            rms=rms, circulating=cycle_metrics(run.t, coils.mean(axis=1)).rms)
    return data


def readout_rows():
    """Check the archived count data without requiring a noisy simulator."""
    expected = {(step, m, channel, shots) for step in (1, 4) for m in (2, 3)
                for channel in ("ideal", "flips", "aer") for shots in (256, 4096, 65536)}
    probes = {s: voltage_probe(network(), PROBE_DT, s, "b") for s in (1, 4)}
    plans = {(s, m): prepare_hhl_readout(p.matrix, p.rhs, p.component, clock_qubits=m)
             for s, p in probes.items() for m in (2, 3)}
    rows = []
    with (ROOT / "benchmarks/readout.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step, m = int(row["step"]), int(row["clock_qubits"])
            shots, zeros = int(row["shots"]), int(row["zeros"])
            key = step, m, row["channel"], shots
            if key not in expected:
                raise ValueError(f"unexpected readout row {key}")
            expected.remove(key)
            plan = plans[step, m]
            result = plan.from_counts(zeros, shots - zeros)
            lo, hi = result.ci95
            checks = dict(lu_v=probes[step].reference_v, ideal_v=plan.ideal_value,
                          estimate_v=result.value, lo_v=lo, hi_v=hi)
            for name, x in checks.items():
                if not np.isclose(float(row[name]), x, rtol=0, atol=1e-9):
                    raise ValueError(f"{key} has inconsistent {name}")
            rows.append(dict(step=step, clock_qubits=m, shots=shots,
                             channel=row["channel"], mean_v=float(row["mean_v"]), **checks))
    if expected:
        raise ValueError("missing signed voltage results")
    return rows


def network_rows():
    """Validate the saved comparison without requiring PYPOWER at site build time."""
    cases = ("case14", "case57", "case118", "case300")
    grids = tuple(f"grid_{s}x{s}" for s in (16, 32, 64, 128))
    expected = {(case, flow, method) for case in cases + grids for flow in ("dc", "ac")
                for method in ("lu", "schur_lu", "schur_hhl_6", "schur_hhl_12")}
    expected.update((case, "dc", "direct_12") for case in cases)
    expected.add(("case14", "ac", "direct_12"))
    expected.update(("case300", "dc", method)
                    for method in ("direct_18_r4", "direct_18_r8", "direct_19_r4"))
    rows = []
    with (ROOT / "benchmarks/large_networks.csv").open(encoding="utf-8") as f:
        for item in csv.DictReader(f):
            key = item["case"], item["flow"], item["method"]
            if key not in expected:
                raise ValueError(f"unexpected large network result {key}")
            expected.remove(key)
            row = dict(case=key[0], flow=key[1], method=key[2])
            for field in ("matrix_size", "retained_size", "eliminated_size", "total_qubits",
                          "quantum_calls", "factor_bytes", "setup_rhs", "solve_rhs"):
                row[field] = int(item[field]) if item[field] else None
            for field in ("median_s", "mismatch_pu"):
                row[field] = float(item[field])
            row["met"] = row["mismatch_pu"] < 1e-8
            if str(row["met"]) != item["converged"] or row["median_s"] <= 0:
                raise ValueError(f"inconsistent network result {key}")
            if key[2].startswith("schur") and (row["retained_size"] != 8
                    or row["eliminated_size"] + row["retained_size"] != row["matrix_size"]):
                raise ValueError(f"incorrect partition for {key}")
            rows.append(row)
    if expected:
        raise ValueError("incomplete scaling data")
    return rows


def hardware_rows():
    """Replay RC references and check count decoding without optional backends."""
    with (ROOT / "benchmarks/readout_spice.csv").open(encoding="utf-8") as f:
        archive = list(csv.DictReader(f))
    indexed = {(int(r["polarity"]), int(r["steps"]), int(r["clock_qubits"])): r for r in archive}
    if len(archive) != 16 or len(indexed) != 16:
        raise ValueError("expected 16 distinct RC endpoint comparisons")
    plans, exact = {}, {}
    for sign in (1, -1):
        reference = indexed[sign, 1, 2]
        for result in compare_ramp(sign, float(reference["ngspice_v"])):
            row = indexed[sign, result["steps"], result["clock_qubits"]]
            for name, value in result.items():
                if not np.isclose(float(row[name]), value, rtol=0, atol=1e-10):
                    raise ValueError(f"inconsistent RC endpoint {name}")
        exact[sign] = float(reference["exact_v"])
        p = voltage_probe(ramp_circuit(sign), RAMP_S, 1, "b")
        plans[sign] = prepare_hhl_readout(p.matrix, p.rhs, p.component, clock_qubits=2)

    snapshots = {"fake_lima": "2021", "fake_manila": "2024"}
    expected = {(b, s, p) for b in snapshots for s in (17, 42, 97) for p in plans}
    rows = []
    with (ROOT / "benchmarks/hardware.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            backend, seed, sign = r["backend"], int(r["compile_seed"]), int(r["polarity"])
            key = backend, seed, sign
            if (key not in expected or r["mode"] != "local_aer"
                    or r["snapshot"][:4] != snapshots[backend] or int(r["logical_qubits"]) != 5):
                raise ValueError(f"unexpected simulated result {key}")
            expected.remove(key)
            estimate = plans[sign].from_counts(int(r["zeros"]), int(r["ones"]))
            mean = float(r["mean_v"])
            if not (-estimate.scale <= mean <= estimate.scale and estimate.shots == int(r["shots"]) == 8192):
                raise ValueError(f"inconsistent shot count or model mean for {key}")
            lo, hi = estimate.ci95
            checks = dict(ideal_v=estimate.ideal_value, scale_v=estimate.scale,
                          estimate_v=estimate.value, lo_v=lo, hi_v=hi)
            for name, value in checks.items():
                if not np.isclose(float(r[name]), value, rtol=0, atol=1e-9):
                    raise ValueError(f"inconsistent {name} for {key}")
            rows.append(dict(channel=backend, seed=seed, sign=sign, exact=exact[sign],
                             mean_v=mean, zeros=estimate.zeros, **checks))
    if expected:
        raise ValueError("missing device simulations")
    return rows


def mesh_max_mw():
    """Check the archived PYPOWER comparisons without importing PYPOWER."""
    cases = [(f"case{n}", "") for n in (14, 57, 118, 300)]
    cases += [(f"grid_{shape}", trial) for shape in ("9x12", "16x13", "23x17")
              for trial in ("1", "2", "3")]
    expected = {(name, trial, flow) for name, trial in cases for flow in ("ac", "dc")}
    maximum = 0.
    with (ROOT / "benchmarks/mesh_validation.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = r["case"], r["trial"], r["flow"]
            value = float(r["branch_p_error_mw"])
            if (key not in expected or not 0 <= value < 1e-5 or not 0 <= float(r["balance_pu"]) < 1e-8
                    or not 0 <= float(r["mismatch_pu"]) < 1e-8):
                raise ValueError(f"inconsistent mesh validation {key}")
            expected.remove(key)
            maximum = max(value, maximum)
    if expected:
        raise ValueError("incomplete mesh validation")
    return maximum


def source_files():
    paths = {path for pattern in SOURCE_PATTERNS for path in ROOT.glob(pattern)}
    for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Unexpected source path {path}")
        if not path.name.startswith(".") or path.name == ".gitignore":
            yield path.relative_to(ROOT).as_posix()


class Links(HTMLParser):
    """Anchors and links of one page."""

    def __init__(self, text):
        super().__init__()
        self.anchors, self.links = set(), []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            if attrs["id"] in self.anchors:
                raise ValueError(f"Repeated anchor {attrs['id']}")
            self.anchors.add(attrs["id"])
        self.links += [attrs[name] for name in ("href", "src", "data-file") if name in attrs]


def check_links(documents, texts, targets):
    """Check local links against this build, ignoring stale output files."""
    directories = {posixpath.dirname(name) for name in targets}
    parsed = {name: Links(text) for name, text in documents.items()}
    links = {name: page.links for name, page in parsed.items()}
    for name, text in texts.items():
        if name.endswith(".ipynb"):
            cells = json.loads(text)["cells"]
            text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        links[name] = re.findall(r"\[[^\]\n]*\]\(([^)]+)\)", text)
    for name, found in links.items():
        for link in found:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            path = unquote(url.path)
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), path)) if path else name
            if target not in targets and target not in directories:
                raise ValueError(f"Broken local link in {name}: {link}")
            if url.fragment and target in parsed and unquote(url.fragment) not in parsed[target].anchors:
                raise ValueError(f"No such heading in {name}: {link}")


def build(out):
    out = out.resolve()
    sources = list(source_files())
    if out == ROOT or out in ROOT.parents or any(out in (ROOT / name).parents for name in sources):
        raise ValueError("Choose a separate site output directory")
    rows = benchmark_rows()
    data = json.dumps({"rows": rows, "traces": line_traces(rows),
                       "scaling": scaling_rows(rows), "fault": fault_traces(),
                       "inverter": inverter_traces(), "readout": readout_rows(),
                       "hardware": hardware_rows(), "meshMaxMW": mesh_max_mw(),
                       "networks": network_rows()}, allow_nan=False)
    files = out / "files"
    files.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes((ROOT / "website" / name).read_bytes())
    documents = pages.write_pages(out)
    (out / "data.js").write_text(f"const DATA = {data};\n", encoding="utf-8", newline="\n")
    # Keep the source layout for figures and downloads. Without a network the pages
    # also open scripts and data from here.
    archive_name = f"qtransient-{qt.__version__}.zip"
    texts = {}
    targets = {*ASSETS, *documents, "data.js", f"files/{archive_name}"}
    targets |= {path.relative_to(out).as_posix() for path in (out / "tutorials").glob("*.png")}
    for name in sources:
        if name.startswith("website/") and not name.endswith((".md", ".png", ".txt", "LICENSE")):
            continue  # a part of the pages
        if name.startswith("."):
            continue
        dest = files / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = (ROOT / name).read_bytes()
        dest.write_bytes(data)
        key = f"files/{name}"
        targets.add(key)
        if name.endswith((".md", ".ipynb")):
            texts[key] = data.decode("utf-8")
    check_links(documents, texts, targets)

    with ZipFile(files / archive_name, "w") as archive:
        for name in sources:
            # Stable timestamps and permissions independent of the host checkout.
            info = ZipInfo(f"qtransient/{name}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    print(f"Built {out / 'index.html'} and {len(documents) - 1} other pages. Checked 36 benchmark runs, 24 scaling "
          "runs, 5 line traces, 3 fault runs, 2 inverter runs, 36 readouts, 72 power flows, 12 device simulations, "
          "16 RC endpoints and 26 comparisons with PYPOWER.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "site-output")
    build(parser.parse_args().out)
