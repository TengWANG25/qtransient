"""Statistical switching study: the 2% overvoltage by Monte Carlo and by QAE.

    python examples/statistical_switching.py [--out DIR]

The breaker that energizes the two-section line of line_energization.py closes
at a random point on the 60 Hz wave. For each closing angle the script takes
the peak voltage at the load end over 20 ms (dt = 20 us). It then

1. sweeps a fine grid of closing angles (superposition of the 0 and 90 degree
   runs, which is exact for this linear circuit) to get the exact distribution
   of the peak and its 2% value, the crest value exceeded with 2% probability;
2. runs a classical Monte Carlo study: 1000 full EMT runs at random angles;
3. estimates P(peak > 2% value) with canonical quantum amplitude estimation
   (QAE) on 2**8 equally likely closing angles and compares its error with
   classical sampling at the same number of simulation runs.

The QAE oracle here is a table filled in by classical simulations, so this
shows how the QAE error scales with the number of oracle calls, not a speedup.
A real advantage would need the EMT simulation itself to run inside the
oracle as a reversible quantum circuit.

It writes statistical_switching_summary.csv, qae_vs_monte_carlo.csv and
statistical_switching.png to benchmarks/statistical_switching (or --out).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

import qtransient as qt

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "statistical_switching"
DT, T_END, NODES = 20e-6, 0.02, ["n4"]  # load end; the source is 1 V peak, so volts are per unit
N_MC, N_INDEX, RUNS = 1000, 8, 4000


def build(angle_deg: float) -> qt.Circuit:
    ckt = qt.Circuit("line energization")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=angle_deg))
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    ckt.add_resistor("R2", "n2", "n3", 2.0)
    ckt.add_inductor("L2", "n3", "n4", 5e-3)
    ckt.add_capacitor("C2", "n4", "0", 20e-6)
    ckt.add_resistor("Rload", "n4", "0", 50.0)
    return ckt


def main(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    # 1. exact distribution on a fine grid of closing angles
    ang_fine = np.arange(0.0, 360.0, 0.05)
    peaks_fine = qt.closing_angle_peaks(build, ang_fine, DT, T_END, NODES)
    u2 = qt.two_percent_value(peaks_fine)

    # 2. classical Monte Carlo with full EMT runs
    ang_mc = np.random.default_rng(2026).uniform(0.0, 360.0, N_MC)
    t0 = time.perf_counter()
    peaks_mc = qt.closing_angle_peaks(build, ang_mc, DT, T_END, NODES, method="simulate")
    t_mc = time.perf_counter() - t0
    u2_mc = qt.two_percent_value(peaks_mc)
    p_mc = qt.exceedance_probability(peaks_mc, u2)

    # 3. QAE of P(peak > u2) on 2**N_INDEX equally likely angles
    ang_grid = 360.0 * np.arange(2**N_INDEX) / 2**N_INDEX
    peaks_grid = qt.closing_angle_peaks(build, ang_grid, DT, T_END, NODES)
    mask = peaks_grid > u2
    p = float(mask.mean())
    rng = np.random.default_rng(11)
    rows = []
    for m in range(2, 11):
        cost = qt.qae_cost(m)["state_prep"]  # 2M - 1 uses of the state preparation or its inverse
        e_qae = np.abs(qt.qae_run(m, p, runs=RUNS, rng=rng) - p)
        e_mc = np.abs(rng.binomial(cost, p, size=RUNS) / cost - p)
        pq = qt.qae_probabilities(m, p)
        within = pq[np.abs(qt.qae_estimates(m) - p) <= qt.qae_error_bound(p, m)].sum()
        rows.append(dict(eval_qubits=m, qubits=N_INDEX + m, M=2**m, cost_runs=cost,
                         qae_median_abs_err=np.median(e_qae), qae_p90_abs_err=np.quantile(e_qae, 0.9),
                         mc_median_abs_err=np.median(e_mc), mc_p90_abs_err=np.quantile(e_mc, 0.9),
                         brassard_bound=qt.qae_error_bound(p, m), qae_prob_within_bound=within))

    print(f"peak at the load end: {peaks_fine.min():.4f} to {peaks_fine.max():.4f} p.u.; 2% value {u2:.4f} p.u.")
    print(f"Monte Carlo, {N_MC} full runs in {t_mc:.1f} s: 2% value {u2_mc:.4f} p.u., "
          f"P(peak > {u2:.4f}) = {p_mc:.4f}")
    print(f"QAE target: {int(mask.sum())} of {mask.size} angles, p = {p:.5f}")
    print(f"{'m':>2s} {'qubits':>6s} {'runs':>5s} {'QAE median':>11s} {'MC median':>10s}")
    for r in rows:
        print(f"{r['eval_qubits']:2d} {r['qubits']:6d} {r['cost_runs']:5d} {r['qae_median_abs_err']:11.2e} "
              f"{r['mc_median_abs_err']:10.2e}")

    with open(out / "qae_vs_monte_carlo.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4e}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(out / "statistical_switching_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["quantity", "value"])
        w.writerows([("peak min (p.u.)", f"{peaks_fine.min():.4f}"), ("peak max (p.u.)", f"{peaks_fine.max():.4f}"),
                     ("2% value, exact grid (p.u.)", f"{u2:.4f}"), ("Monte Carlo runs", N_MC),
                     ("2% value, Monte Carlo (p.u.)", f"{u2_mc:.4f}"),
                     ("P(peak > exact 2% value), Monte Carlo", f"{p_mc:.4f}"),
                     ("QAE good angles", int(mask.sum())), ("QAE target probability", f"{p:.5f}")])
    try:
        plot(ang_fine, peaks_fine, peaks_mc, u2, ang_grid, peaks_grid, mask, rows, out / "statistical_switching.png")
    except ImportError:
        print("Install matplotlib to draw the figure: pip install matplotlib")
    return dict(u2=u2, u2_mc=u2_mc, p=p, rows=rows)


def plot(ang_fine, peaks_fine, peaks_mc, u2, ang_grid, peaks_grid, mask, rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    ink, blue, orange, orange_text, grey = "#191919", "#257de0", "#f47230", "#C4501C", "#6b6b6b"
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.38)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    ax_a.plot(ang_fine, peaks_fine, color=ink, lw=1.3)
    ax_a.axhline(u2, color=grey, lw=1.0, ls=(0, (4, 2)))
    ax_a.plot(ang_grid[mask], peaks_grid[mask], "o", color=orange, ms=4, zorder=3)
    ax_a.text(3, u2 + 0.015, f"2% value {u2:.3f} p.u.", color=grey, fontsize=8, va="bottom")
    ax_a.text(132, 1.46, f"{int(mask.sum())} of {mask.size} QAE cases\nabove the 2% value", color=orange_text,
              fontsize=8, va="top")
    ax_a.set(xlabel="Closing angle on the source voltage (deg)", ylabel="Load-end peak (p.u.)", xlim=(0, 360),
             ylim=(0.9, 1.56), title="Where on the wave the breaker closes sets the peak")
    ax_a.set_xticks(range(0, 361, 45))

    s = np.sort(peaks_fine)
    ax_b.plot(s, 1 - np.arange(s.size) / s.size, color=ink, lw=1.5)
    sm = np.sort(peaks_mc)
    ax_b.step(sm, 1 - np.arange(sm.size) / sm.size, where="post", color=blue, lw=1.0, ls=(0, (4, 2)))
    ax_b.axhline(0.02, color=grey, lw=0.8, ls=":")
    ax_b.text(0.96, 0.024, "2%", color=grey, fontsize=8, va="bottom")
    ax_b.text(1.0, 0.25, f"exact\n({s.size} angles)", color=ink, fontsize=8, va="top")
    ax_b.text(1.17, 0.0016, f"Monte Carlo\n({sm.size} full runs)", color=blue, fontsize=8, va="bottom")
    ax_b.set_yscale("log")
    ax_b.set(xlabel="Peak load-end voltage (p.u.)", ylabel="Probability of exceeding", ylim=(1e-4, 1.6),
             xlim=(0.95, 1.5), title="Monte Carlo matches the exact tail")

    cost = np.array([r["cost_runs"] for r in rows], dtype=float)
    e_mc = np.array([r["mc_median_abs_err"] for r in rows])
    e_qae = np.array([r["qae_median_abs_err"] for r in rows])
    ax_c.loglog(cost, e_mc, "o-", color=blue, lw=1.4, ms=3.5)
    ax_c.loglog(cost, e_qae, "s-", color=orange, lw=1.4, ms=3.5)
    ax_c.text(cost[-1] * 1.15, e_mc[-1], "Monte\nCarlo", color=blue, fontsize=8, va="center")
    ax_c.text(cost[-1] * 1.15, e_qae[-1], "QAE\n(ideal)", color=orange_text, fontsize=8, va="center")
    ax_c.set(xlabel="Simulation runs (oracle uses)", ylabel="Median error in\nP(peak > 2% value)",
             xlim=(5, 2.2e4), ylim=(3e-5, 6e-2), title="QAE error falls faster with runs")
    ax_c.text(0.97, 0.95, "\u2193 lower = better", transform=ax_c.transAxes, ha="right", va="top", color=grey,
              fontsize=8)

    for ax, letter, dx in ((ax_a, "a", -0.075), (ax_b, "b", -0.18), (ax_c, "c", -0.18)):
        ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
