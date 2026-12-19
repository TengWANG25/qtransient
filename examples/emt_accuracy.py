"""Reproduce the finite-horizon EMT benchmark with no hardware or network access.

From a checkout with the dev extra installed, run python examples/emt_accuracy.py.
Add --check-circuits to verify the line against ideal Qiskit circuits. Use
--no-plot for CSV only, or --out DIR to keep a separate set of results.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import qtransient as qt
from line_energization import build_circuit

TARGET = 1e-3
CLOCKS = (5, 6, 7, 8)


def series_rlc():
    c = qt.Circuit("Series RLC")
    c.add_voltage_source("Vs", "src", "0", qt.step(1))
    c.add_resistor("R", "src", "n1", 1)
    c.add_inductor("L", "n1", "n2", 1e-3)
    c.add_capacitor("C", "n2", "0", 100e-6)
    return c


def benchmark(check_circuits=False):
    cases = [
        ("line", build_circuit(), "n4", 20e-6, 20e-3),
        ("line", build_circuit(), "n4", 10e-6, 20e-3),
        ("rlc", series_rlc(), "n2", 10e-6, 5e-3),
    ]
    for name, c, node, dt, end in cases:
        for m in CLOCKS:
            test = qt.compare_histories(c, dt, end, qt.HHLSolver(m), node)
            ref = test.reference
            if check_circuits and name == "line" and dt == 20e-6:
                circuit = qt.simulate(c, dt, end, qt.HHLSolver(m, mode="circuit"))
                diff = test.feedback.max_error(circuit)
                print(f"Clock {m}, max circuit vs analytic difference {diff:.4g} V")
                if diff > 1e-8:
                    raise ArithmeticError("circuit cross-check failed")
            fixed = qt.simulate(c, dt, end, qt.HHLSolver(m, refine_iters=2))
            policy = qt.VoltageTolerance(node, TARGET, max_refinements=6, on_failure="raise")
            adaptive = qt.simulate(c, dt, end, qt.HHLSolver(m), accuracy=policy)
            report = adaptive.accuracy
            gain = report.gain.peak_ohm
            for method, run in [("unrefined", test.feedback), ("fixed_2", fixed), ("adaptive", adaptive)]:
                error = run.max_error(ref, node)
                peak = int(np.argmax(run.v(node)))
                bound = gain * max(run.residual_inf_a)
                # Compare two numerical trajectories, allowing for LU and arithmetic roundoff.
                allowance = gain * max(ref.residual_inf_a) + 1e-10
                if error > bound + allowance:
                    raise ArithmeticError(f"error exceeds residual bound for {name}, {method}")
                if method == "adaptive" and (not report.met or error > TARGET + allowance):
                    raise ArithmeticError("adaptive target missed")
                yield dict(
                    case=name, node=node, dt_s=dt, end_s=end, steps=len(run.t) - 1,
                    clock_qubits=m, method=method, kappa=run.solver["kappa"],
                    target_v=TARGET, gain_ohm=gain, residual_limit_a=report.residual_limit_a,
                    max_residual_a=max(run.residual_inf_a), max_relative_residual=max(run.residual),
                    bound_v=bound, max_error_v=error,
                    isolated_error_v=test.max_isolated_error_v if method == "unrefined" else "",
                    peak_v=run.v(node)[peak], peak_time_s=run.t[peak],
                    lu_peak_v=max(ref.v(node)), lu_peak_time_s=ref.t[ref.v(node).argmax()],
                    logical_calls=run.solver["quantum_calls"],
                    expected_attempts=run.solver["expected_postselection_attempts"],
                    modeled_qubits=run.solver["modeled_circuit_qubits"],
                )


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [r for r in rows if r["case"] == "line" and r["dt_s"] == 20e-6]
    raw = [r for r in data if r["method"] == "unrefined"]
    adaptive = [r for r in data if r["method"] == "adaptive"]
    fixed = [r for r in data if r["method"] == "fixed_2"]
    ink, teal, orange, blue = "#132f47", "#007668", "#bc490c", "#3665ad"
    grey, grid = "#485f71", "#dce5e9"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": grey,
                         "xtick.color": grey, "ytick.color": grey, "axes.edgecolor": grid})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.85))
    fig.subplots_adjust(left=.085, right=.966, top=.695, bottom=.22, wspace=.32)
    fig.text(.045, .905, "Voltage accuracy and the cost of refinement", size=17, weight="bold")
    fig.text(.045, .84, "Two-section line   /   1 V peak at 60 Hz   /   1,000 steps of 20 µs   /   Analytic HHL with ideal readout", color=grey)
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(which="both", length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid)
        ax.set_xticks(CLOCKS)
        ax.set_xlabel("HHL clock qubits")
    a.set_title("Maximum error at the load", loc="left", weight="bold", pad=12, size=11)
    a.set_yscale("log")
    a.set_ylim(2e-5, 700)
    a.set_xlim(4.65, 8.35)
    a.set_ylabel("Difference from LU (mV)")
    a.set_yticks([.0001, .001, .01, .1, 1, 10, 100], ["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"])
    a.axhline(TARGET * 1000, ls="--", color=grey, lw=1.2)
    a.text(4.75, 1.35, "1 mV target", color=grey, fontsize=9)
    for collection, color, dy, offset in [(raw, orange, -15, 0), (adaptive, teal, 7, -.07),
                                          (fixed, blue, -14, .07)]:
        y = [r["max_error_v"] * 1e3 for r in collection]
        positions = np.asarray(CLOCKS) + offset
        a.scatter(positions, y, color=color, s=30, zorder=3)
        for x, value in zip(positions, y):
            a.annotate(f"{value:.3g}", (x, value), (0, dy), textcoords="offset points",
                       ha="center", color=color, size=9, weight="bold")
    b.set_title("Logical HHL calls over 20 ms", loc="left", weight="bold", pad=12, size=11)
    x = np.asarray(CLOCKS)
    b.set_ylim(0, 3550)
    b.set_yticks([0, 1000, 2000, 3000])
    for i, (group, color) in enumerate([(raw, orange), (adaptive, teal), (fixed, blue)]):
        bars = b.bar(x + (i - 1) * .24, [r["logical_calls"] for r in group], width=.205, color=color)
        if group is adaptive:
            b.bar_label(bars, label_type="center", color="white", size=9, rotation=90, weight="bold")
    for offset, text, color in [(0, "Unrefined", orange), (.18, "Adaptive", teal), (.35, "Two fixed refinements", blue)]:
        fig.text(.085 + offset, .07, text, weight="bold", color=color)
    fig.text(.67, .07, "Call counts exclude sampling and readout.", size=9, color=grey)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-circuits", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks")
    args = parser.parse_args()
    rows = list(benchmark(args.check_circuits))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "emt_accuracy.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if not args.no_plot:
        plot(rows, args.out / "emt_accuracy.png")
    print(f"Verified {len(rows)} runs. Results in {args.out}")


if __name__ == "__main__":
    main()
