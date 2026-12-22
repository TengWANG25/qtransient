"""What would a quantum oracle for statistical switching cost?

    python examples/qae_oracle_cost.py [--out DIR]

Amplitude estimation of P(peak > 2% value) needs an oracle that runs the EMT
simulation of the line energization as a reversible circuit, for a closing
angle held in superposition. This script

1. extracts the exact recurrence of qtransient's trapezoidal update for the
   line (state: history currents of the two inductors and two capacitors);
2. finds the 2% value on a fine grid of closing angles and marks the 2**8
   QAE angles whose peak exceeds it;
3. emulates the recurrence in fixed point to find the fewest fractional bits
   that keep all 256 exceedance decisions;
4. counts Toffoli gates and logical qubits per oracle call (see
   qtransient.resources for the counting rules), keeping every state or
   checkpointing every sqrt(T) steps;
5. compares the time to reach a target error by QAE, at the Toffoli rate
   implied by Gidney and Ekera (2021), with classical Monte Carlo at run times
   measured on this computer.

It writes oracle_cost.csv, time_to_accuracy.csv and qae_oracle_time.png to
benchmarks/oracle (or --out). The Monte Carlo times in the last two are measured
on the computer that runs the script.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.resources import fixed_point_peaks, oracle_cost, run_state_space, state_space

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "oracle"
DT, T, N_INDEX = 20e-6, 1000, 8
# Gidney and Ekera (2021): 0.3 n^3 + 0.0005 n^3 lg n Toffolis for n = 2048 bits, in 8 hours
TOFFOLI_RATE = (0.3 * 2048**3 + 0.0005 * 2048**3 * 11) / (8 * 3600)
CONFIDENCE = 8 / math.pi**2  # QAE's error bound holds with this probability (Brassard et al. 2002)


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
    from scipy.stats import norm

    out.mkdir(parents=True, exist_ok=True)

    u2 = qt.two_percent_value(qt.closing_angle_peaks(build, np.arange(0.0, 360.0, 0.05), DT, T * DT, ["n4"]))
    A, B, C, D, names = state_space(build(0.0), DT, ["n4"])
    t = DT * np.arange(T + 1)
    s, c = np.sin(2 * np.pi * 60 * t), np.cos(2 * np.pi * 60 * t)
    ang = 360.0 * np.arange(2**N_INDEX) / 2**N_INDEX
    phi = np.radians(ang)
    E = np.cos(phi)[:, None] * s + np.sin(phi)[:, None] * c
    peaks = np.abs(run_state_space(A, B, C, D, E)[:, :, 0]).max(axis=1)
    mask = peaks > u2
    p = float(mask.mean())

    h, vmax = np.zeros((ang.size, A.shape[0])), 1.0
    for k in range(1, T + 1):
        h = h @ A.T + E[:, k, None] * B
        vmax = max(vmax, float(np.abs(h).max()))
    int_bits = max(1, math.ceil(math.log2(vmax)) + 1)
    wrong = {}
    for f in range(8, 33):
        pk = fixed_point_peaks(A, B, C, D, s, c, ang, f)
        wrong[f] = int(np.sum((pk > np.round(u2 * 2.0**f) / 2.0**f) != mask))
    f_min = min(f for f in wrong if all(wrong[g] == 0 for g in wrong if g >= f))

    S = int(round(math.sqrt(T)))
    costs = {"keep every state": oracle_cost(A, B, C, D, s, c, f_min, int_bits, N_INDEX),
             f"checkpoint every {S} steps": oracle_cost(A, B, C, D, s, c, f_min, int_bits, N_INDEX, checkpoint=S)}
    per_call = costs[f"checkpoint every {S} steps"]["toffolis_oracle"]

    t0 = time.perf_counter()
    for a in np.random.default_rng(5).uniform(0, 360, 20):
        qt.simulate(build(a), DT, T * DT)
    t_full = (time.perf_counter() - t0) / 20
    nb = 20000
    eb = np.cos(np.radians(np.random.default_rng(6).uniform(0, 360, nb)))[:, None] * s
    t0 = time.perf_counter()
    hb, pb = np.zeros((nb, A.shape[0])), np.zeros(nb)
    for k in range(1, T + 1):
        yb = hb @ C[0] + eb[:, k] * D[0]
        hb = hb @ A.T + eb[:, k, None] * B
        np.maximum(pb, np.abs(yb), out=pb)
    t_batch = (time.perf_counter() - t0) / nb

    z = norm.ppf((1 + CONFIDENCE) / 2)
    rows = []
    for err in np.logspace(-6, -1.5, 300):
        m = next(m for m in range(1, 40) if qt.qae_error_bound(p, m) <= err)
        tof = (2**m - 1) * (per_call + N_INDEX)
        n_mc = p * (1 - p) * (z / err) ** 2
        rows.append(dict(target_error=err, qae_eval_qubits=m, qae_toffolis=tof, qae_seconds=tof / TOFFOLI_RATE,
                         mc_samples=n_mc, mc_seconds_full_runs=n_mc * t_full, mc_seconds_batched=n_mc * t_batch))

    print(f"state {names}; {int(mask.sum())} of {mask.size} angles above the 2% value {u2:.4f} p.u.")
    print(f"fixed point: {f_min} fractional bits, {int_bits} integer bits; wrong decisions at {f_min - 1} bits: {wrong[f_min - 1]}")
    for label, cst in costs.items():
        print(f"{label}: {cst['word_bits']}-bit words, {cst['toffolis_per_step']:,} Toffolis per step, "
              f"{cst['toffolis_oracle']:.3e} Toffolis per oracle call, {cst['logical_qubits']:,} logical qubits")
    print(f"classical here: {t_full * 1e3:.1f} ms per full run, {t_batch * 1e6:.1f} us per batched sample; "
          f"QAE at {TOFFOLI_RATE:.2e} Toffolis per s, {per_call / TOFFOLI_RATE:.0f} s per oracle call")
    for err in (1e-2, 1e-3, 1e-4):
        r = min(rows, key=lambda r: abs(math.log(r["target_error"] / err)))
        print(f"error {r['target_error']:.1e}: QAE {r['qae_seconds']:.2e} s, Monte Carlo {r['mc_seconds_full_runs']:.2e} s "
              f"(full runs), {r['mc_seconds_batched']:.2e} s (batched)")

    with open(out / "oracle_cost.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["strategy", "word_bits", "steps", "state_size", "additions_per_step", "toffolis_per_step",
                    "toffolis_per_oracle_call", "logical_qubits"])
        for label, cst in costs.items():
            w.writerow([label, cst["word_bits"], cst["steps"], cst["state_size"], cst["adds_per_step"],
                        cst["toffolis_per_step"], cst["toffolis_oracle"], cst["logical_qubits"]])
    with open(out / "time_to_accuracy.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows[::10]:
            w.writerow({k: (f"{v:.4e}" if isinstance(v, float) else v) for k, v in r.items()})
    try:
        plot(rows, t_full, t_batch, out / "qae_oracle_time.png")
    except ImportError:
        print("Install matplotlib to draw the figure: pip install matplotlib")
    return dict(f_min=f_min, costs=costs, rows=rows)


def plot(rows, t_full, t_batch, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    eps = np.array([r["target_error"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for sec, lab in ((3600, "1 hour"), (86400, "1 day"), (3.156e7, "1 year")):
        ax.axhline(sec, color="#6b6b6b", lw=0.6, ls=":", zorder=0)
        ax.text(1.0e-6, sec / 1.3, lab, color="#6b6b6b", fontsize=7, ha="left", va="top")
    ax.loglog(eps, [r["qae_seconds"] for r in rows], color="#f47230", lw=1.6, drawstyle="steps-mid",
              label=f"QAE, {TOFFOLI_RATE:.1e} Toffolis per s")
    ax.loglog(eps, [r["mc_seconds_full_runs"] for r in rows], color="#257de0", lw=1.4, ls=(0, (4, 2)),
              label=f"Monte Carlo, {t_full * 1e3:.0f} ms per run")
    ax.loglog(eps, [r["mc_seconds_batched"] for r in rows], color="#191919", lw=1.4,
              label=f"Monte Carlo batched, {t_batch * 1e6:.0f} us per run")
    ax.legend(loc="lower left", handlelength=2.2)
    ax.set(xlabel="Target error in P(peak > 2% value)", ylabel="Time to reach it (s)",
           xlim=(eps.min() / 1.15, eps.max() * 1.15), ylim=(1e-5, 1e11), title="Time to reach a target error")
    ax.text(0.97, 0.97, "\u2193 lower = faster", transform=ax.transAxes, ha="right", va="top", color="#6b6b6b",
            fontsize=8)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
