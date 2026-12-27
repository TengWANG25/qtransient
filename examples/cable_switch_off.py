"""Switch off a cable with a shunt reactor, once from rest and once from the steady state.

Run python examples/cable_switch_off.py from the checkout. The simulation needs only NumPy and
SciPy. If Matplotlib is installed, the currents are also saved as cable_switch_off.png. Use
--out DIR to save them elsewhere.

A 230 kV cable of 50 km is in operation without a load. A reactor at its near end takes 80 % of its
charging current. At 50 ms a breaker switches both off, and each pole opens at its next current zero.

A run from rest energizes cable and reactor at t = 0. The current of the reactor then has a constant
part, which the resistances of reactor and grid remove with a time constant of 0.7 s. So the current
in the breaker does not cross zero for a long time. This happens in reality too, right after a cable
was energized (Gudmundsdottir and Holst, IPST 2013,
https://www.ipstconf.org/papers/Proc_IPST2013/13IPST142.pdf). But a cable that has been in operation
is switched off at once.

Inductance and capacitance of the cable are those of a three-core cable for 220 kV with 800 mm2 (ABB,
XLPE Submarine Cable Systems, rev. 5, table 49). Its resistance, the data of the zero sequence, the
losses of the reactor, 0.25 % of its power, and the grid are assumptions.
"""

from __future__ import annotations

import argparse
from math import pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

PEAK, HZ = 230e3 * sqrt(2 / 3), 60  # V, phase to ground
KM, OHM, HENRY, FARAD = 50, (0.03, 0.2), (0.40e-3, 0.30e-3), (0.17e-6, 0.17e-6)  # the last three per km
SHARE, LOSS = 0.8, 0.0025  # of the charging current, and of the power of the reactor
GRID_OHM, GRID_H = 0.5, 17.6e-3
TRIP, DT, END = 50e-3, 20e-6, 1.05  # s
PHASES = "abc"


def build_circuit() -> qt.Circuit:
    """Grid, breaker, reactor and cable, all in operation."""
    ohm = 1 / (SHARE * 2 * pi * HZ * FARAD[0] * KM)  # reactance of the reactor
    net = qt.Circuit("cable with a shunt reactor")
    for phase, angle in zip(PHASES, (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(PEAK, HZ, angle), r_series=GRID_OHM)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"bus {phase}", GRID_H)
        net.add_switch(f"breaker {phase}", f"bus {phase}", f"near {phase}")
        net.add_inductor(f"reactor {phase}", f"near {phase}", f"coil {phase}", ohm / (2 * pi * HZ))
        net.add_resistor(f"loss {phase}", f"coil {phase}", "0", LOSS * ohm)
    net.add_line("cable", [f"near {phase}" for phase in PHASES], [f"far {phase}" for phase in PHASES], length_km=KM,
                 r_ohm_per_km=OHM, l_h_per_km=HENRY, c_f_per_km=FARAD)
    return net


def trip(now):
    """Tell every pole of the breaker to open at its next current zero."""
    if now.t >= TRIP:
        for phase in PHASES:
            now.trip(f"breaker {phase}")


def simulate(start, end=END, control=trip):
    return qt.simulate(build_circuit(), DT, end, start=start, control=control)


def settling(share=0.01, end=6.0):
    """Time after which a run from rest stays within this share of the steady state, in the current of the breaker."""
    rest, steady = (simulate(start, end, None).i("breaker a") for start in ("rest", "steady"))
    return DT * np.flatnonzero(np.abs(rest - steady) > share * np.abs(steady).max())[-1]


def draw(runs):
    """Current in pole a of the breaker around the trip, and until the pole opens in both runs. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, gridspec_kw=dict(width_ratios=(1.3, 1), wspace=0.07))
    blue, grey, begin = "#2068b2", "#8a8a8a", 30e-3  # leave out the first peaks from rest, which reach 1.1 kA
    after = {start: next(event.time_s for event in run.events if event.resistor == "breaker a") - TRIP
             for start, run in runs.items()}
    for ax, end, width in zip(axes, (0.13, END), (1.4, 0.6)):
        for start, color in (("rest", grey), ("steady", blue)):
            run = runs[start]
            shown = (run.t >= begin) & (run.t <= end)
            ax.plot(run.t[shown] * 1e3, run.i("breaker a")[shown], color=color, lw=width)
        ax.axhline(0, color="black", lw=0.6, zorder=0)
        ax.axvline(TRIP * 1e3, color="black", lw=0.8, ls=(0, (4, 3)), zorder=0)
        ax.set_xlabel("Time (ms)")
        ax.set_xlim(begin * 1e3, end * 1e3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(-250, 950)
    axes[0].set_yticks(range(-200, 1000, 200))
    axes[0].set_ylabel("Current in pole a (A)")
    axes[0].set_title("Around the trip", loc="left", fontsize=9)
    axes[1].set_title("Until the pole opens in both runs", loc="left", fontsize=9)
    axes[0].text(TRIP * 1e3 + 1, 930, "Trip", va="top")
    axes[0].text(82, 660, "Start from rest", color="#5c5c5c")
    axes[0].text(1e3 * (TRIP + after["steady"]) + 2, -110,
                 f"Start in steady state: open after {1e3 * after['steady']:.0f} ms", color=blue, va="center")
    axes[1].text(1040, 640, f"Start from rest: open after {1e3 * after['rest']:.0f} ms", color="#5c5c5c", ha="right")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    runs = {start: simulate(start) for start in ("rest", "steady")}
    for start, run in runs.items():
        times = ", ".join(f"{event.resistor[-1]} after {1e3 * (event.time_s - TRIP):.1f} ms" for event in run.events)
        print(f"start={start!r}: poles open {times}")
    print(f"a run from rest is within 1 % of the steady state after {settling():.1f} s")
    try:
        fig = draw(runs)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "cable_switch_off.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
