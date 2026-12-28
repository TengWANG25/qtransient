"""A data center leaves the grid, and a battery supplies it alone.

Run python examples/data_center_island.py from the checkout. The simulation needs only
NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved as
data_center_island.png. Use --out DIR to save them elsewhere.

Servers of 1 MW, a chiller with a motor of 500 hp and 100 kW of other loads hang on a
480 V bus. At 0.5 s a short circuit takes the voltage of the 13.8 kV grid away. A relay
sees the low voltage and opens a static switch, each phase at the next zero of its
current. From then on a battery with an inverter of 2 MVA is the only source.

The script runs this twice. In one run the inverter is grid-forming. In the other one it
is grid-following, and its set-point is the power that the loads take.

Grid, transformer and battery are those of examples/data_center_battery.py, and the motor
is that of examples/standby_generator.py. Both scripts name the sources of their data. The
servers are an active rectifier, so the model of the grid-following inverter serves with
negative power. The loads, the relay and the resistance of the short circuit are our choice.
"""

from __future__ import annotations

import argparse
from math import hypot, pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt
from data_center_battery import HIGH, LOW, PHASES, SHORT_CIRCUIT, TRANSFORMER, X_OVER_R, battery
from standby_generator import MOTOR

SERVERS, OTHERS = 1e6, 100e3  # W
INVERTER = dict(rated_va=2e6, rated_v=LOW, frequency_hz=60, dc=("plus", "0"))
FAULT, FAULT_OHM = 0.5, 0.5  # s, ohm
LOWEST, DELAY = 0.7, 4e-3  # share of the rated voltage and s, the relay opens the switch after this
DT, END = 50e-6, 1.0  # s


def build_circuit(forming: bool, p_w: float = 0.0) -> qt.Circuit:
    net = qt.Circuit("data center with a static switch")
    ohm = HIGH ** 2 / SHORT_CIRCUIT / hypot(1, X_OVER_R)
    for phase, angle in zip(PHASES, (0, -120, 120)):
        full = qt.sine(HIGH * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", lambda t, full=full: min(t / 20e-3, 1) * full(t),
                               r_series=ohm)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"high {phase}", ohm * X_OVER_R / (2 * pi * 60))
        net.add_switch(f"fault {phase}", f"high {phase}", "0", on_ohm=FAULT_OHM, closed=False)
        net.add_switch(f"switch {phase}", f"low {phase}", phase)
        net.add_resistor(f"R{phase}", phase, "0", LOW ** 2 / OTHERS)
    net.add_transformer("T1", [f"high {p}" for p in PHASES], [f"low {p}" for p in PHASES], "Dyn1", lv_neutral="0",
                        rated_va=TRANSFORMER, hv_v=HIGH, lv_v=LOW, frequency_hz=60, reactance_pu=0.0575,
                        resistance_pu=0.01)
    net.add_grid_following_inverter("IT", list(PHASES), rated_va=1.2e6, rated_v=LOW, frequency_hz=60,
                                    p_w=lambda t: -SERVERS * np.interp(t, (0.05, 0.1), (0, 1)))
    net.add_induction_motor("M1", list(PHASES), **MOTOR, load_pu=lambda t, speed: 0.8 * speed ** 2, running=True)
    battery(net)
    net.add_resistor("Rdc", "battery", "cable", 1e-3).add_inductor("Ldc", "cable", "plus", 10e-6)
    net.add_capacitor("Cdc", "plus", "0", 20e-3)
    if forming:
        return net.add_grid_forming_inverter("BESS", list(PHASES), **INVERTER, p_w=p_w)
    return net.add_grid_following_inverter("BESS", list(PHASES), **INVERTER,
                                           p_w=lambda t: p_w * np.interp(t, (0.1, 0.15), (0, 1)))


class Relay:
    """Open the static switch when the voltage of the bus stays low."""

    def __init__(self):
        self.since = None

    def __call__(self, now):
        if now.t < 0.3 or now.signal("BESS.v") > LOWEST * LOW:
            self.since = None
        elif self.since is None:
            self.since = now.t
        elif now.t - self.since > DELAY - now.dt / 2:
            for phase in PHASES:
                now.trip(f"switch {phase}")


def simulate(forming: bool, p_w: float = 0.0):
    fault = [qt.SwitchEvent(FAULT, f"fault {phase}", True) for phase in PHASES]
    return qt.simulate(build_circuit(forming, p_w), DT, END, control=Relay(), events=fault)


def taken(run):
    """Power that the loads take just before the short circuit."""
    before = round(FAULT / DT) - 1
    return -run.signals["IT.p"][before] + run.signals["M1.p"][before] + OTHERS


def alone(run):
    """Time at which the last phase of the static switch has opened."""
    return max(event.time_s for event in run.events if event.resistor.startswith("switch"))


def draw(forming, following):
    """Voltage and frequency of the bus and speed of the chiller in both runs. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True, gridspec_kw=dict(hspace=0.36))
    grey, start, end = "#5c5c5c", 0.4, 0.9
    for ax, name, title, label in zip(
            axes, ("BESS.v", "BESS.hz", "M1.rpm"),
            ("Voltage of the bus: with the grid-forming inverter it is back after 22 ms",
             "Frequency: the grid-following inverter has no grid to follow and drifts away",
             "Speed of the chiller: it needs both, the voltage and the frequency"),
            ("Voltage (V, RMS)", "Frequency (Hz)", "Speed (rpm)")):
        for run, color, style, what in ((following, "#c2570c", (0, (5, 1.6)), "Grid-following"),
                                        (forming, "#2068b2", "-", "Grid-forming")):
            shown = (run.t >= start) & (run.t <= end)
            ax.plot(run.t[shown], run.signals[name][shown], color=color, lw=1.3, ls=style, label=what)
        ax.axvspan(FAULT, alone(forming), color="#dddddd", lw=0, zorder=0)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0, y=0.1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[2].set_ylim(1000, 1850)
    axes[0].annotate("Grid fails,\nswitch opens", (FAULT, 0.06), (-5, 0), xycoords=axes[0].get_xaxis_transform(),
                     textcoords="offset points", ha="right", color=grey, fontsize=8.5)
    handles, labels = axes[2].get_legend_handles_labels()
    axes[2].legend(handles[::-1], labels[::-1], loc="lower left", frameon=False)
    axes[2].set_xlabel("Time (s)")
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    forming = simulate(True)
    following = simulate(False, taken(forming))
    print(f"the loads take {taken(forming) / 1e6:.2f} MW, and the switch is open after "
          f"{1e3 * (alone(forming) - FAULT):.0f} ms")
    for title, run in (("grid-forming", forming), ("grid-following", following)):
        volts, late = run.signals["BESS.v"] / LOW, run.t > FAULT
        low = {share: 1e3 * DT * np.count_nonzero(volts[late] < share) for share in (0.7, 0.9)}
        print(f"{title}: below 70 % of the voltage for {low[0.7]:.0f} ms, below 90 % for {low[0.9]:.0f} ms. "
              f"At the end {run.signals['BESS.v'][-1]:.0f} V, {run.signals['BESS.hz'][-1]:.2f} Hz, "
              f"battery {run.signals['BESS.p'][-1] / 1e6:.2f} MW, chiller {run.signals['M1.rpm'][-1]:.0f} rpm")
    current = np.hypot(forming.signals["BESS.id"], forming.signals["BESS.iq"]).max()
    print(f"largest current of the grid-forming inverter: "
          f"{current / (sqrt(2 / 3) * INVERTER['rated_va'] / LOW):.2f} times the rated one")
    try:
        fig = draw(forming, following)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "data_center_island.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
