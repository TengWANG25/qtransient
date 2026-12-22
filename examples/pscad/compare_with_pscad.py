"""Compare qtransient's EMT engine with PSCAD/EMTDC on the benchmark circuits.

Run from the repository root after run_pscad_benchmark.py has written
examples/pscad/results/pscad_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_with_pscad.py            # sparse LU only
    python examples/pscad/compare_with_pscad.py --quantum  # also HHL and VQLS, and the figure

It prints the largest differences and writes pscad_benchmark_summary.csv (and,
with --quantum, pscad_benchmark.png) next to this script, or into --out DIR.

Every case runs twice with sparse LU: with the default start="rest", where all
voltages and currents are zero at t = 0, and with start="pscad", where the
sample at t = 0 is the mean of two backward Euler half steps from rest, as
PSCAD forms its first sample. After t = 0 both take the same trapezoidal steps.
When the source starts at zero the two starts are identical.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import qtransient as qt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

LINE = [
    ("L", "L1", "n1", "n2", 5e-3),
    ("C", "C1", "n2", "0", 20e-6),
    ("R", "R2", "n2", "n3", 2.0),
    ("L", "L2", "n3", "n4", 5e-3),
    ("C", "C2", "n4", "0", 20e-6),
    ("R", "Rload", "n4", "0", 50.0),
]
RLC = [("L", "L1", "n1", "n2", 1e-3), ("C", "C1", "n2", "0", 100e-6)]


def ac(phase_deg: float, dt: float = 20e-6, extra: str = ""):
    return (f"60 Hz, 1 V peak, phase {phase_deg:g} deg{extra}", LINE, dt, qt.sine(1.0, 60.0, phase_deg=phase_deg))


# name: description, elements, dt, source. PSCAD's DC source is on from the start, so a constant.
CASES = {
    "line_ph0": ac(0),
    "line_ph30": ac(30),
    "line_ph60": ac(60),
    "line_ph90": ac(90),
    "line_ph135": ac(135),
    "line_ph225": ac(225),
    "line_ph90_dt50": ac(90, 50e-6, ", dt = 50 us"),
    "line_dc": ("1 V DC", LINE, 20e-6, qt.constant(1.0)),
    "rlc_step": ("1 V DC behind 1 ohm, series 1 mH, 100 uF", RLC, 10e-6, qt.constant(1.0)),
}
QUANTUM = [  # run on line_ph0 only: (label, qubits, solver factory, figure key)
    ("HHL 5 clock qubits + 2 refinements", 8, lambda: qt.HHLSolver(clock_qubits=5, refine_iters=2), "hhl"),
    ("VQLS", 2, lambda: qt.VQLSSolver(seed=7), "vqls"),
]


def load_pscad(name: str) -> dict:
    """Read a CSV written by run_pscad_benchmark.py into {column: array}."""
    with open(RESULTS / f"pscad_{name}.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r]
    header = [h.strip().strip('"') for h in rows[0]]
    data = np.array([[float(x) if x.strip() else np.nan for x in r] for r in rows[1:]])
    return {h: data[:, k] for k, h in enumerate(header)}


def build(elements, source) -> qt.Circuit:
    ckt = qt.Circuit("PSCAD benchmark")
    ckt.add_voltage_source("Vs", "src", "0", source)
    ckt.add_resistor("Rs", "src", "n1", 1.0)  # the PSCAD source's 1 ohm resistive impedance
    for kind, name, a, b, val in elements:
        {"R": ckt.add_resistor, "L": ckt.add_inductor, "C": ckt.add_capacitor}[kind](name, a, b, val)
    return ckt


def compare(ps: dict, res) -> dict:
    """Differences to PSCAD. PSCAD's source current lags its node voltages by one sample."""
    t = ps["TIME"]
    cols = [c for c in ("V_n1", "V_n2", "V_n4") if c in ps]
    dv = np.max(np.column_stack([np.abs(ps[c] - res.v(c[2:])) for c in cols]), axis=1)
    return {
        "max_dV_t0": dv[0],
        "max_dV_after_t0": dv[1:].max(),
        "max_dV_last_5ms": dv[t >= t[-1] - 5e-3].max(),
        "max_dI_L1": np.nanmax(np.abs(ps["Is"][1:] - res.i("L1")[:-1])),
        "dv": dv,
    }


def window_peak(t, err, width=0.5e-3):
    """Peak of err in consecutive windows of ``width`` seconds, leaving out the t = 0 sample."""
    t1, e1 = t[1:], err[1:]
    edges = np.arange(0.0, t1[-1] + width / 2, width)
    k = np.clip(np.searchsorted(edges, t1 - 1e-12, side="left") - 1, 0, len(edges) - 2)
    return (edges[:-1] + edges[1:]) / 2, np.array([e1[k == j].max() for j in range(len(edges) - 1)])


def main(quantum: bool, out: Path = HERE) -> list:
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for name, (desc, elements, dt, source) in CASES.items():
        ps = load_pscad(name)
        runs = [("sparse LU", None, "lu", "rest", "lu"), ("sparse LU", None, "lu", "pscad", "pscad")]
        if quantum and name == "line_ph0":
            runs += [(label, qubits, make(), "rest", key) for label, qubits, make, key in QUANTUM]
        for label, qubits, solver, start, key in runs:
            res = qt.simulate(build(elements, source), dt, ps["TIME"][-1], solver=solver, start=start)
            d = compare(ps, res)
            rows.append((name, desc, dt, len(ps["TIME"]), f"qtransient, {label}", start, qubits, d))
            curves[(name, key)] = (ps, res, d["dv"])

    print(f"{'case':15s} {'model':47s} {'start':6s} {'|dV| t=0':>9s} {'max t>0':>9s} {'last 5ms':>9s} {'max|dI|':>9s}")
    for name, _, _, _, label, start, _, d in rows:
        print(f"{name:15s} {label:47s} {start:6s} {d['max_dV_t0']:9.2e} {d['max_dV_after_t0']:9.2e} "
              f"{d['max_dV_last_5ms']:9.2e} {d['max_dI_L1']:9.2e}")
    with open(out / "pscad_benchmark_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["case", "source", "dt_us", "samples", "model", "start", "qubits",
                      "max_dV_t0", "max_dV_after_t0", "max_dV_last_5ms", "max_dI_L1"])
        for name, desc, dt, n, label, start, qubits, d in rows:
            writer.writerow([name, desc, f"{dt * 1e6:g}", n, label, start, "" if qubits is None else qubits,
                          f"{d['max_dV_t0']:.3e}", f"{d['max_dV_after_t0']:.3e}",
                          f"{d['max_dV_last_5ms']:.3e}", f"{d['max_dI_L1']:.3e}"])
    print(f"Saved {out / 'pscad_benchmark_summary.csv'}")
    if quantum:
        try:
            plot(curves, out / "pscad_benchmark.png")
            print(f"Saved {out / 'pscad_benchmark.png'}")
        except ImportError:
            print("Install matplotlib to draw the figure: pip install matplotlib")
    return rows


def plot(curves: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False, "xtick.direction": "out",
        "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    ink, lu, hhl, vqls, grey = "#191919", "#257de0", "#f47230", "#00b894", "#6b6b6b"
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw=dict(hspace=0.55, wspace=0.34))

    def wave(ax, name, title):
        ps, res, _ = curves[(name, "lu")]
        t = ps["TIME"] * 1e3
        ax.plot(t, ps["V_n4"], color=ink, lw=1.7, label="PSCAD/EMTDC 5.0.2")
        ax.plot(t, res.v("n4"), color=lu, lw=1.0, ls=(0, (4, 3)), label="qtransient, sparse LU")
        ax.set(xlabel="Time (ms)", ylabel="Load-end voltage (V)", title=title, xlim=(0, 20))
        ax.margins(y=0.08)

    def errors(ax, series, title, ylim):
        for key, color, ls, text, y in series:
            ps, _, dv = curves[key]
            m, p = window_peak(ps["TIME"], dv)
            ax.plot(m * 1e3, p, color=color, lw=1.4, ls=ls, marker="o", ms=2.4)
            ax.text(0.6, y, text, color=color, ha="left", va="center")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.set(xlabel="Time (ms)", ylabel="Peak error vs PSCAD (V)", title=title, xlim=(0, 20), ylim=ylim)
        ax.text(0.97, 0.95, "\u2193 lower = better", transform=ax.transAxes, ha="right", va="top",
                color=grey, fontsize=8)

    wave(axs[0, 0], "line_ph0", "Starting at zero: curves coincide")
    errors(axs[0, 1], [
        (("line_ph0", "lu"), lu, "-", "Sparse LU", 1.5e-11),
        (("line_ph0", "hhl"), hhl, "-", "HHL, 2 refinements", 1.2e-4),
        (("line_ph0", "vqls"), vqls, "-", "VQLS", 3e-9),
    ], "LU at round-off; HHL and VQLS under 1e-5 V", (1e-14, 1e-3))
    wave(axs[1, 0], "line_ph90", "Peak switch-on: gap under 0.05 V")
    errors(axs[1, 1], [
        (("line_ph90", "lu"), lu, "-", 'start="rest" (default)', 4e-1),
        (("line_ph90", "pscad"), grey, (0, (4, 2)), 'start="pscad"', 2e-11),
    ], "The gap is the first step: PSCAD's start removes it", (1e-14, 3.0))
    for ax, letter in zip(axs.ravel(), "abcd"):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.08, 1.0), ncol=2)
    fig.subplots_adjust(top=0.88)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quantum", action="store_true", help="also run HHL and VQLS on line_ph0 and draw the figure")
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    args = parser.parse_args()
    main(args.quantum, args.out)
