"""A fault in the IEEE 39-bus system, from its power flow case to a run with three phases.

Run python examples/ieee39_fault.py from the checkout. It needs PYPOWER for the case
(pip install pypower) and takes about half a minute. If Matplotlib is installed, the results are also
saved as ieee39_fault.png. Use --out DIR to save them elsewhere.

qtransient.powerflow.to_circuit turns the case into a circuit with 34 lines, 12 transformers, 21
loads and ten synchronous generators, and the run begins at the operating point of the power
flow. At 100 ms all three phases of the line from bus 16 to bus 17 touch ground, right behind the
breaker at bus 16. At 180 ms the breakers at both ends get the command to open, and each pole
opens at its next current zero.

The case has no data of the machines. So all have the typical data of the package, on their own
rating. The points in the figure are the results of ANDES, which calculates with phasors, see
examples/compare_andes_ieee39.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

LINE, PHASES = "line 16-17", "abc"
FAULT, TRIP, END, DT = 0.1, 0.18, 3.0, 50e-6  # s
ANDES = Path(__file__).resolve().parents[1] / "benchmarks/ieee39_andes.csv"


def load_case() -> pf.Case:
    try:
        from pypower.api import case39
    except ImportError:
        sys.exit("This example takes the case from PYPOWER: pip install pypower")
    return pf.from_ppc(case39(), "IEEE 39-bus")


def build_circuit(case) -> qt.Circuit:
    net = pf.to_circuit(case, frequency_hz=60, machines="typical", breakers=[LINE])
    for phase in PHASES:  # on the line, behind the breaker at bus 16
        net.add_switch(f"fault {phase}", f"{LINE}.start.{phase}", "0", on_ohm=1e-3, closed=False)
    return net


def relay(now):
    """Tell every pole of both breakers to open at its next current zero."""
    if now.t >= TRIP:
        for end in ("start", "end"):
            for phase in PHASES:
                now.trip(f"breaker {LINE}.{end}.{phase}")


def simulate(case, end=END, dt=DT):
    faults = [qt.SwitchEvent(FAULT, f"fault {phase}", True) for phase in PHASES]
    return qt.simulate(build_circuit(case), dt, end, start="steady", events=faults, control=relay)


def units(case):
    """Bus numbers of the generators."""
    return case.gen[:, 0].astype(int).tolist()


def frequency(run, unit):
    return run.signals[f"generator {unit}.rpm"] / 60


def opened(run):
    """Instants at which the poles of the breakers open."""
    return {event.resistor: event.time_s for event in run.events if not event.closed}


def draw(run, case):
    """Voltages at bus 16, current of the breaker there and frequency of all generators. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.4), gridspec_kw=dict(hspace=0.5, height_ratios=(1, 1, 1.35)))
    t, blue, orange, grey = run.t, "#2068b2", "#c2570c", "#5c5c5c"
    early = (t >= 0.08) & (t <= 0.24)
    for phase, color in zip(PHASES, (blue, orange, "#8a8a8a")):
        axes[0].plot(1e3 * t[early], run.v(f"16{phase}")[early] / 1e3, color=color, lw=1.2, label=f"Phase {phase}")
        axes[1].plot(1e3 * t[early], run.i(f"breaker {LINE}.start.{phase}")[early] / 1e3, color=color, lw=1.2)
    axes[0].legend(frameon=False, loc="upper right", ncols=3, borderaxespad=0, bbox_to_anchor=(1, 1.2))
    axes[1].set_xlabel("Time (ms)")
    lead = (35, blue, "-"), (38, orange, "-"), (39, "#333333", (0, (4, 2)))
    for unit in units(case):
        axes[2].plot(t, frequency(run, unit), color="#a9a9a9", lw=0.9, zorder=1)
    for unit, color, style in lead:
        axes[2].plot(t, frequency(run, unit), color=color, lw=1.4, ls=style, label=f"Bus {unit}", zorder=3)
    axes[2].plot([], [], color="#a9a9a9", lw=0.9, label="Others")
    if ANDES.is_file():
        other = np.genfromtxt(ANDES, delimiter=",", names=True)
        for unit, *_ in lead:
            axes[2].plot(other["t_s"], other[f"hz_{unit}"], "o", ms=2.4, mfc="none", mec="black", mew=0.6, zorder=4,
                         label="ANDES" if unit == lead[0][0] else None)
    axes[2].legend(frameon=False, loc="upper right", ncols=3, borderaxespad=0)
    axes[2].set_xlabel("Time (s)")
    for ax, title, label in zip(
            axes, ("Voltages at bus 16", "Currents from bus 16 into the line", "Frequency of the generators"),
            ("Voltage (kV)", "Current (kA)", "Frequency (Hz)")):
        scale = 1 if ax is axes[2] else 1e3
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0)
        ax.spines[["top", "right"]].set_visible(False)
        for instant, name in ((FAULT, "Fault"), (TRIP, "Trip")):
            ax.axvline(scale * instant, color=grey, lw=0.8, ls=(0, (2, 2)), zorder=0.5)
            if ax is axes[0]:
                ax.annotate(name, (scale * instant, 1), (3, 0), xycoords=ax.get_xaxis_transform(), color=grey,
                            textcoords="offset points", va="top")
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    case = load_case()
    run = simulate(case)
    before = run.t < FAULT
    power = sum(run.signals[f"generator {unit}.p"][0] for unit in units(case))
    moved = max(np.ptp(frequency(run, unit)[before]) for unit in units(case))
    print(f"the generators start with {power / 1e6:.0f} MW, and until the fault their frequency moves by "
          f"{moved:.0e} Hz")
    peak = max(np.abs(run.i(f"breaker {LINE}.start.{phase}")).max() for phase in PHASES)
    first, last = (1e3 * (f(opened(run).values()) - TRIP) for f in (min, max))
    print(f"the breaker at bus 16 carries up to {peak / 1e3:.1f} kA, and the poles open {first:.1f} to {last:.1f} ms "
          "after the command")
    hz = np.array([frequency(run, unit) for unit in units(case)])
    print(f"the frequencies stay between {hz.min():.2f} and {hz.max():.2f} Hz")
    try:
        fig = draw(run, case)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "ieee39_fault.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
