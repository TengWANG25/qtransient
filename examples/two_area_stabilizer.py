"""Damp the swing between two areas with the stabilizers from a PSS/E file.

Run python examples/two_area_stabilizer.py from the checkout. The simulation needs only NumPy
and SciPy and takes about a minute and a half. If Matplotlib is installed, the results are also saved as
two_area_stabilizer.png. Use --out DIR to save them elsewhere.

two_area.raw and two_area.dyr hold the two-area system of P. Kundur, Power System Stability and
Control, example 12.6, in the formats of PSS/E. Its four generators have static exciters and power
system stabilizers. At 1 s a reactor of 50 Mvar is connected at bus 8 between the areas, and 0.1 s
later it opens again. One run has all data of the files, the other one leaves out the stabilizers.

The data and the event are those of L. Lima, Report on the 2-area, 4-generator system, IEEE PES Task
Force on Benchmark Systems for Stability Controls, 2014, a copy of which is at
https://cloudpss.github.io/docs/ under assets/files. docs/psse.md compares the oscillations with
those that PSS/E finds there. The loads differ: here they are impedances, there the active power
follows the voltage and not its square.
"""

from __future__ import annotations

import argparse
from math import pi
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

HERE = Path(__file__).resolve().parent
END, DT = 15.0, 100e-6  # s
CLOSE, OPEN = 1.0, 1.1  # s
VAR, KV, W, PHASES = 50e6, 230e3, 2 * pi * 60, "abc"


def build_circuit(stabilizers=True) -> qt.Circuit:
    """The circuit from both files, and the reactor behind its open breaker."""
    case = pf.load_psse_raw(HERE / "two_area.raw")
    data = pf.load_psse_dyr(HERE / "two_area.dyr", replace=None if stabilizers else {"IEEEST": None})
    net = pf.to_circuit(case, dynamics=data, waves_from_s=DT)
    for phase in PHASES:
        net.add_switch(f"breaker {phase}", f"8{phase}", f"reactor {phase}", on_ohm=1e-3, closed=False)
        net.add_inductor(f"reactor {phase}", f"reactor {phase}", "0", KV ** 2 / VAR / W)
    return net


def simulate(stabilizers=True, end=END, dt=DT):
    def opens(now):
        if now.t >= OPEN - dt / 2:
            for phase in PHASES:  # each pole waits for a current of zero
                now.trip(f"breaker {phase}")

    closes = [qt.SwitchEvent(CLOSE, f"breaker {phase}", True) for phase in PHASES]
    return qt.simulate(build_circuit(stabilizers), dt, end, start="steady", events=closes, control=opens)


def between(run):
    """Angle between the rotors of generator 1 and generator 3 in degrees."""
    return run.signals["generator 1.delta"] - run.signals["generator 3.delta"]


def modes(t, curve, start=1.5, pause=0.04, order=16, count=2):
    """The largest oscillations in a curve: their frequencies in Hz and the rates in 1/s at which they grow.

    The samples are a sum of exponentials, whose factors from one to the next are the eigenvalues of a matrix pencil.
    """
    step = round(pause / t[1])
    curve = curve[t >= start][::step]
    curve = curve - curve.mean()
    rows = np.lib.stride_tricks.sliding_window_view(curve, curve.size // 2)
    basis = np.linalg.svd(rows, full_matrices=False)[2][:order].T
    factors = np.linalg.eigvals(np.linalg.pinv(basis[:-1]) @ basis[1:])
    powers = np.vander(factors, curve.size, increasing=True).T
    sizes = abs(np.linalg.lstsq(powers, curve.astype(complex), rcond=None)[0])
    rates = np.log(factors) / (step * t[1])
    return [(rates[k].imag / 2 / pi, rates[k].real) for k in np.argsort(-sizes) if rates[k].imag > 1][:count]


def draw(runs):
    """Angle between the areas, and power of generator 1. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw=dict(hspace=0.35))
    for (label, run), color, style in zip(runs.items(), ("#2068b2", "#c2570c"), ("-", (0, (5, 1.5)))):
        axes[0].plot(run.t, between(run), color=color, lw=1.4, ls=style, label=label)
        cycle = round(2 * pi / W / run.t[1])
        smooth = np.convolve(run.signals["generator 1.p"], np.ones(cycle) / cycle, "valid") / 1e6
        axes[1].plot(run.t[cycle // 2:][:smooth.size], smooth, color=color, lw=1.4, ls=style)
    axes[0].set_title("Angle between generator 1 and generator 3", loc="left", fontsize=9)
    axes[0].set_ylabel("Angle (degrees)")
    axes[0].legend(frameon=False, loc="upper right", ncols=2, borderaxespad=0, bbox_to_anchor=(1, 1.17))
    axes[1].set_title("Active power of generator 1, mean over one cycle", loc="left", fontsize=9)
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_xlabel("Time (s)")
    for ax in axes:
        ax.set_xlim(0, END)
        ax.spines[["top", "right"]].set_visible(False)
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()

    print(pf.load_psse_dyr(HERE / "two_area.dyr"))
    runs = {"With stabilizers": simulate(), "Without stabilizers": simulate(stabilizers=False)}
    for label, run in runs.items():
        found = modes(run.t, run.signals["generator 1.p"])
        print(f"{label} the power of generator 1 oscillates at "
              + " and at ".join(f"{hertz:.3f} Hz (growth rate {rate:+.3f} 1/s)" for hertz, rate in found))
    try:
        fig = draw(runs)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "two_area_stabilizer.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
