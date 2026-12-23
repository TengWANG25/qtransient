"""Energize a two-section lumped line and compare quantum solvers with sparse LU.

Run from the repository root:

    python examples/line_energization.py

The source closes at its voltage peak (cosine), which excites the line's
natural frequency on top of the 60 Hz waveform. Four unknown node voltages
fit into two modeled system qubits. HHL applies a cached analytic map.
VQLS uses an ideal statevector with a warm start. Both use ideal readout.
The reported logical calls and expected attempts are not hardware executions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.emt import _compile

DT = 20e-6  # s
T_END = 20e-3  # s
CLOCK_QUBITS = 5


def build_circuit() -> qt.Circuit:
    ckt = qt.Circuit("two-section line energization")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=90.0))
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    ckt.add_resistor("R2", "n2", "n3", 2.0)
    ckt.add_inductor("L2", "n3", "n4", 5e-3)
    ckt.add_capacitor("C2", "n4", "0", 20e-6)
    ckt.add_resistor("Rload", "n4", "0", 50.0)
    return ckt


def main() -> dict:
    ckt = build_circuit()
    print(ckt.summary(), "\n")

    runs = {
        "Sparse LU": qt.simulate(ckt, DT, T_END, solver="lu"),
        "Analytic HHL": qt.simulate(
            ckt, DT, T_END, solver=qt.HHLSolver(clock_qubits=CLOCK_QUBITS, mode="analytic")
        ),
        "Analytic HHL + 2 refinements": qt.simulate(
            ckt, DT, T_END, solver=qt.HHLSolver(clock_qubits=CLOCK_QUBITS, mode="analytic", refine_iters=2)
        ),
        "Ideal VQLS": qt.simulate(ckt, DT, T_END, solver=qt.VQLSSolver(seed=7)),
    }
    ref = runs["Sparse LU"]

    print(f"{len(ref.t) - 1} EMT steps, {CLOCK_QUBITS} HHL clock qubits, ideal readout.")
    print("Qubits are modeled circuit widths. Calls count logical solves including refinement.")
    print("All computations run locally on a classical computer. No hardware shots are taken.")
    print("Errors cover all nodes. Wall time includes setup, solves and the EMT loop.")
    print(
        f"\n{'Solver':<30}{'Qubits':>7}{'Calls':>8}{'Max error (V)':>16}"
        f"{'Prepare (s)':>14}{'Solves (s)':>13}{'Wall (s)':>12}"
    )
    for label, res in runs.items():
        info = res.solver
        print(
            f"{label:<30}{info.get('total_qubits', '-')!s:>7}{info.get('quantum_calls', '-')!s:>8}"
            f"{res.max_error(ref):>16.6e}{info['prepare_time_s']:>14.6f}"
            f"{info['solve_time_s']:>13.6f}{res.wall_time:>12.6f}"
        )

    print("\nExpected HHL attempts sum 1/p over calls for one accepted sample each.")
    print("This estimate excludes the cost of reconstructing the full solution vector.")
    for label, res in runs.items():
        info = res.solver
        if info["name"] == "hhl":
            print(
                f"{label:<30} kappa {info['kappa']:.3f}, mean p {info['success_probability_mean']:.6f}, "
                f"expected attempts {info['expected_postselection_attempts']:,.2f}"
            )
        elif info["name"] == "vqls":
            print(
                f"{label:<30} {info['evaluations_mean']:.3f} optimizer evaluations per step "
                f"(warm start), {info['not_converged']} calls missed tolerance"
            )

    # Model one illustrative circuit for each method outside the EMT timings.
    from qiskit import transpile

    net = _compile(ckt, DT)
    hhl = qt.HHLSolver(clock_qubits=CLOCK_QUBITS)
    hhl.prepare(net.g_uu)
    vqls = qt.VQLSSolver()
    vqls.prepare(net.g_uu)
    ans = transpile(vqls.ansatz_circuit(), basis_gates=["cx", "u"], optimization_level=1)
    print("\nModeled circuit resources after transpiling to the {cx, u} basis")
    print("HHL with state preparation for a representative dense input", hhl.resource_counts())
    print(
        "VQLS ansatz alone",
        {"qubits": ans.num_qubits, "depth": ans.depth(), "cx": ans.count_ops().get("cx", 0)},
    )

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("\nInstall matplotlib to save the figure: pip install matplotlib")
        return runs
    out = Path(__file__).with_suffix(".png")
    plot(runs, out)
    print(f"\nSaved {out}")
    return runs


def plot(runs: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colors = ["#2068b2", "#d4511b", "#008478", "#9762b4"]
    labels = list(runs)
    color = dict(zip(labels, colors))
    ref = runs[labels[0]]
    t_ms = ref.t * 1e3
    lw = 1.3  # about 2 px at the intended display size

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.edgecolor": axis,
            "axes.labelcolor": ink2,
            "xtick.color": ink2,
            "ytick.color": ink2,
            "axes.linewidth": 0.6,
        }
    )
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.12}
    )
    for ax in (ax1, ax2):
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(which="both", length=0)

    # Top: load-end voltage, reference and the unrefined HHL run
    for label in labels[:2]:
        ax1.plot(t_ms, runs[label].v("n4"), color=color[label], lw=lw, solid_capstyle="round", label=label)
    ax1.set_ylabel("Load-end voltage (V)")

    # Bottom: peak absolute error against sparse LU in 0.5 ms windows. The raw
    # error dips to zero at every crossing, which turns a log plot into noise.
    window = max(1, int(round(0.5e-3 / (ref.t[1] - ref.t[0]))))
    n_win = (len(ref.t) - 1) // window
    t_win = t_ms[1 : 1 + n_win * window].reshape(n_win, window).mean(axis=1)
    for label in labels[1:]:
        err = np.abs(runs[label].v("n4") - ref.v("n4"))[1 : 1 + n_win * window]
        peak = err.reshape(n_win, window).max(axis=1)
        ax2.plot(t_win, peak, color=color[label], lw=lw, solid_capstyle="round", solid_joinstyle="round")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-8, 1)
    ax2.set_ylabel("Peak load-end error per 0.5 ms (V)")
    ax2.set_xlabel("Time (ms)")
    ax2.set_xlim(0, t_ms[-1])

    handles = [plt.Line2D([], [], color=color[label], lw=lw) for label in labels]
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.095, 0.922),
        ncol=4,
        frameon=False,
        fontsize=8,
        labelcolor=ink,
        handlelength=1.6,
        columnspacing=1.4,
        borderaxespad=0,
    )
    fig.text(0.095, 0.96, "Two-section line energized at the voltage peak", fontsize=12, color=ink, weight="bold")
    fig.text(
        0.095,
        0.931,
        f"60 Hz source, {DT * 1e6:g} \u00b5s steps and {CLOCK_QUBITS} HHL clock qubits. "
        "Only LU and unrefined HHL appear in the upper plot.",
        fontsize=8.5,
        color=ink2,
    )
    fig.subplots_adjust(left=0.095, right=0.97, top=0.865, bottom=0.08)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
