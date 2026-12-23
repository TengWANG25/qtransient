"""A 230 kV line trips for a ground fault and recloses onto the charge that stayed on it.

Run python examples/line_reclosing.py from the checkout. The simulation needs
only NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved as
line_reclosing.png. Use --out DIR to save them elsewhere.

The far end of the 100 km line is open. Phase a touches ground there at 40 ms. A
relay at the near end sees the current and trips all three poles 20 ms later. Each
opens at its next current zero, which leaves a charge on phases b and c. The fault
goes out at 80 ms, and the breaker closes again 40 ms after the trip. Real dead
times are longer. This one is short so that everything fits into one figure.

Positive sequence data are typical for 230 kV (HYPERSIM documentation, "Typical
Electrical Parameters", https://opal-rt.atlassian.net/wiki/x/mIP1C). Those of the
zero sequence are what PSCAD 5.0.2 offers for a new 230 kV line. The source behind
3.8 ohm and 100 mH, the fault and the relay settings are our choice.
"""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path

import qtransient as qt

PEAK = 230e3 * sqrt(2 / 3)  # V, phase to ground
KM, OHM, HENRY, FARAD = 100, (0.05, 0.363), (1.2945e-3, 3.51e-3), (8.9e-9, 6.16e-9)  # the last three per km
FAULT_AT, CLEARED_AT = 40e-3, 80e-3  # s
PICKUP, DELAY, DEAD = 1000.0, 20e-3, 40e-3  # A, s and s
DT, END = 10e-6, 0.13  # s
PHASES = "abc"


def build_circuit() -> qt.Circuit:
    """Source, breaker and line. The switch named fault starts open."""
    net = qt.Circuit("230 kV line")
    for phase, angle in zip(PHASES, (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(PEAK, 60, angle), r_series=3.8)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"bus {phase}", 0.1)
        net.add_switch(f"breaker {phase}", f"bus {phase}", f"near {phase}")
    net.add_line("line", [f"near {p}" for p in PHASES], [f"far {p}" for p in PHASES], length_km=KM,
                 r_ohm_per_km=OHM, l_h_per_km=HENRY, c_f_per_km=FARAD)
    net.add_switch("fault", "far a", "0", on_ohm=1, closed=False)
    return net


def reclosing_relay(times):
    """Trip DELAY after the current of phase a exceeds PICKUP and close again after DEAD. Note both times."""
    def relay(now):
        if not times and abs(now.i("line.start.a")) > PICKUP:
            times.append(now.t)
        if len(times) == 1 and now.t > times[0] + DELAY:
            times.append(now.t)
            for phase in PHASES:
                now.trip(f"breaker {phase}")
                now.switch(f"breaker {phase}", True, at=now.t + DEAD)

    return relay


def simulate():
    """Return the run, the time at which the relay picked up and the time of the trip."""
    times = []
    run = qt.simulate(build_circuit(), DT, END, control=reclosing_relay(times),
                      events=[qt.SwitchEvent(FAULT_AT, "fault", True), qt.SwitchEvent(CLEARED_AT, "fault", False)])
    return run, *times


def highest(run, first, last):
    """Highest voltage at the far end between two times, for each phase in per unit."""
    part = (run.t >= first) & (run.t < last)
    return [float(abs(run.v(f"far {phase}")[part]).max()) / PEAK for phase in PHASES]


def draw(run, trip):
    """The far end during the whole run, and both ends right after the fault. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), gridspec_kw=dict(hspace=0.42, height_ratios=(1.5, 1)))
    ax = axes[0]
    for phase, color in zip(PHASES, ("#2068b2", "#c24712", "#007a6f")):
        ax.plot(run.t * 1e3, run.v(f"far {phase}") / PEAK, color=color, lw=0.8, label=f"Phase {phase}")
    ax.set_title("Far end: reclosing onto the trapped charge gives the highest voltage", loc="left", fontsize=9)
    ax.set_xlabel("Time (ms)")
    ax.margins(x=0, y=0.12)
    top = ax.get_ylim()[1]
    opened = max(event.time_s for event in run.events if not event.closed and event.resistor != "fault")
    for at, text in ((FAULT_AT, " Fault on phase a"), (opened, " All poles open"), (trip + DEAD, " Closed again")):
        ax.axvline(at * 1e3, 0.13, color="#8a8a8a", lw=0.8, zorder=0)  # from above the legend
        ax.text(at * 1e3, top, text, ha="left", va="top", color="#5c5c5c", fontsize=8.5)
    ax.text(88, 1.25, "Charge on phase c", ha="center", va="bottom", color="#007a6f", fontsize=8.5)
    ax.text(88, -0.75, "Charge on phase b", ha="center", va="top", color="#c24712", fontsize=8.5)
    legend = ax.legend(loc="lower left", ncols=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0, -0.02))
    for handle in legend.get_lines():
        handle.set_linewidth(2)

    ax = axes[1]
    after = (run.t - FAULT_AT) * 1e3
    part = (after >= -0.2) & (after <= 2.0)
    for end, dash in (("far", "-"), ("near", (0, (5, 1.6)))):
        ax.plot(after[part], run.v(f"{end} a")[part] / PEAK, color="#2068b2", ls=dash, lw=1.5,
                label=f"{end.capitalize()} end")
    ax.set_title("Phase a right after the fault: the near end feels it one travel time later", loc="left", fontsize=9)
    ax.set_xlabel("Time after the fault (ms)")
    ax.margins(x=0, y=0.1)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    for ax in axes:
        ax.set_ylabel("Voltage (per unit)")
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run, seen, trip = simulate()
    print(f"the relay sees the fault {1e3 * (seen - FAULT_AT):.2f} ms after it began")
    for event in run.events:
        print(f"{1e3 * event.time_s:7.3f} ms: {event.resistor} {'closes' if event.closed else 'opens'}")
    for title, first, last in (("first closing", 0, FAULT_AT), ("reclosing", trip + DEAD, END + DT)):
        print(f"highest voltage at the far end after the {title}: "
              + ", ".join(f"{value:.2f}" for value in highest(run, first, last)) + " per unit")
    try:
        fig = draw(run, trip)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "line_reclosing.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
