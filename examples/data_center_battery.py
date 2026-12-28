"""A battery that takes up the power swings of a data center.

Run python examples/data_center_battery.py from the checkout. The simulation needs
only NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved as
data_center_battery.png. Use --out DIR to save them elsewhere.

Servers that train a large model compute and communicate in step. Their power falls
by about 80 % within milliseconds whenever they communicate, every few seconds
(https://arxiv.org/pdf/2604.15522, sections 1 and 2.2). Here a load of 1.5 MW does
so twice within two seconds. It is an active rectifier, so the model of the inverter
serves with negative power. It hangs on a 480 V bus behind a transformer of 2.5 MVA.
A battery with an inverter of 1.25 MVA is on the same bus. Its control lets the grid
deliver only the slowly changing part of the load.

The battery is made of lithium-ion cells of 0.85 Ah: 200 in series and 1600 of these
strings in parallel. Its open-circuit voltage, its resistance and its RC pairs are
those of M. Chen and G. A. Rincon-Mora, IEEE Trans. Energy Convers. 21, 504-511, 2006
(https://rincon-mora.gatech.edu/publicat/jrnls/tec05_batt_mdl.pdf, equations 2 to 7).
5.75 % is the usual impedance of transformers of 750 to 3750 kVA (SMU design
guidelines, appendix 26-C, table 2, after IEEE C57.12.34). The grid with a
short-circuit power of 25 MVA, the cable, the capacitor and the control are our choice.
"""

from __future__ import annotations

import argparse
from math import exp, hypot, pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

HIGH, LOW, TRANSFORMER = 13.8e3, 480.0, 2.5e6  # V between phases, V, VA
SHORT_CIRCUIT, X_OVER_R = 25e6, 10.0  # VA of the grid at the 13.8 kV bus
FULL, IDLE = 1.5e6, 0.3e6  # W while the servers compute and while they communicate
PAUSES, EDGE = ((0.7, 1.0), (1.5, 1.8)), 10e-3  # s
SERIES, PARALLEL = 200, 1600  # cells
SLOW = 1.0  # s, time constant with which the power of the grid follows the load
DT, END = 50e-6, 2.1  # s
PHASES = "abc"


def load(t):
    """Power of the servers."""
    share = np.interp(t, (0.05, 0.15), (0, 1))
    for start, end in PAUSES:
        share -= (1 - IDLE / FULL) * np.interp(t, (start, start + EDGE, end, end + EDGE), (0, 1, 1, 0))
    return FULL * share


def battery(net, soc=0.5):
    """Add the battery between the nodes battery and 0."""
    cell = lambda s: 3.685 - 1.031 * exp(-35 * s) + 0.2156 * s - 0.1178 * s ** 2 + 0.3201 * s ** 3
    ratio = SERIES / PARALLEL
    net.add_battery(
        "B", "battery", "0", open_circuit_v=lambda s: SERIES * cell(s), capacity_ah=0.85 * PARALLEL, soc=soc,
        r_ohm=ratio * (0.07446 + 0.1562 * exp(-24.37 * soc)),
        rc=[(ratio * (0.04669 + 0.3208 * exp(-29.14 * soc)), (703.6 - 752.9 * exp(-13.51 * soc)) / ratio),
            (ratio * (0.04984 + 6.603 * exp(-155.2 * soc)), (4475 - 6056 * exp(-27.12 * soc)) / ratio)])


def build_circuit() -> qt.Circuit:
    net = qt.Circuit("data center with a battery")
    ohm = HIGH ** 2 / SHORT_CIRCUIT / hypot(1, X_OVER_R)
    for phase, angle in zip(PHASES, (0, -120, 120)):
        full = qt.sine(HIGH * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", lambda t, full=full: min(t / 20e-3, 1) * full(t),
                               r_series=ohm)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"high {phase}", ohm * X_OVER_R / (2 * pi * 60))
    net.add_transformer("T1", [f"high {p}" for p in PHASES], list(PHASES), "Dyn1", rated_va=TRANSFORMER, hv_v=HIGH,
                        lv_v=LOW, frequency_hz=60, reactance_pu=0.0575, resistance_pu=0.01)
    net.add_grid_following_inverter("IT", list(PHASES), rated_va=1.6e6, rated_v=LOW, frequency_hz=60,
                                    p_w=lambda t: -load(t))
    battery(net)
    net.add_resistor("Rdc", "battery", "cable", 1e-3).add_inductor("Ldc", "cable", "plus", 10e-6)
    net.add_capacitor("Cdc", "plus", "0", 10e-3)
    net.add_grid_following_inverter("BESS", list(PHASES), rated_va=1.25e6, rated_v=LOW, frequency_hz=60,
                                    dc=("plus", "0"))
    return net


class Smooth:
    """Let the battery give what the load takes above or below its slow average."""

    def __init__(self):
        self.average = None

    def __call__(self, now):
        power = -now.signal("IT.p")
        if now.t < 0.3:
            return
        if self.average is None:
            self.average = power
        self.average += (power - self.average) * now.dt / SLOW
        now.set("BESS.p", power - self.average)


def simulate(*controls):
    return qt.simulate(build_circuit(), DT, END, control=list(controls))


def grid_power(run):
    """Power into the transformer from the grid, averaged over one cycle."""
    power = sum(run.v(f"high {p}") * run.i(f"L{p}") for p in PHASES)
    return average(power)


def average(x):
    """Mean over the last cycle."""
    cycle = round(1 / 60 / DT)
    total = np.cumsum(np.r_[np.zeros(cycle), x])
    return (total[cycle:] - total[:-cycle]) / cycle


def draw(plain, helped):
    """Power of the load and of the grid, the voltage with and without the battery, and the DC voltage."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.2), sharex=True,
                             gridspec_kw=dict(hspace=0.36, height_ratios=(1.4, 1, 1)))
    shown = helped.t >= 0.5
    t, blue, grey = helped.t[shown], "#2068b2", "#5c5c5c"
    dashed = (0, (5, 1.6))
    axes[0].plot(t, -average(plain.signals["IT.p"])[shown] / 1e6, color=grey, lw=1.5, ls=dashed, label="Load")
    axes[0].plot(t, grid_power(helped)[shown] / 1e6, color=blue, lw=1.5, label="Grid with the battery")
    axes[1].plot(t, average(plain.signals["IT.v"])[shown], color=grey, lw=1.5, ls=dashed, label="Without the battery")
    axes[1].plot(t, average(helped.signals["IT.v"])[shown], color=blue, lw=1.5, label="With it")
    axes[2].plot(t, helped.v("plus")[shown], color=blue, lw=1.5)
    middle = sum(PAUSES[0]) / 2, sum((PAUSES[0][1], PAUSES[1][0])) / 2
    for x, y, text in zip(middle, (0.4, 0.4), ("Battery charges", "Battery discharges")):
        axes[2].text(x, y, text, transform=axes[2].get_xaxis_transform(), ha="center", color=grey, fontsize=8.5)
    for ax, title, label in zip(axes, (
            "Power: the grid sees only the slow part of the load",
            "Voltage of the 480 V bus: steadier with the battery",
            "DC voltage: it rises while the battery takes power"),
            ("Power (MW)", "Voltage (V, RMS)", "Voltage (V)")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0, y=0.12)
        for start, end in PAUSES:
            ax.axvspan(start, end, color="#ececec", lw=0, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[0].text(middle[0], 0.32, "Servers\ncommunicate", transform=axes[0].get_xaxis_transform(), ha="center",
                 color=grey, fontsize=8.5)
    for ax in axes[:2]:
        ax.legend(loc="lower right", bbox_to_anchor=(1.01, 0.96), ncols=2, frameon=False, fontsize=8.5)
    axes[2].set_xlabel("Time (s)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    runs = {"without the battery": simulate(), "with the battery": simulate(Smooth())}
    for title, run in runs.items():
        late = run.t > 0.35
        power, volts = grid_power(run)[late], average(run.signals["IT.v"])[late]
        steepest = np.abs(np.diff(power)).max() / DT
        print(f"{title}: grid {power.min() / 1e6:.2f} to {power.max() / 1e6:.2f} MW, at most "
              f"{steepest / 1e6:.0f} MW per second, bus {volts.min():.0f} to {volts.max():.0f} V")
    p, dc = (x[late] for x in (run.signals["BESS.p"], run.v("plus")))
    print(f"  battery: {p.min() / 1e6:.2f} to {p.max() / 1e6:.2f} MW, {dc.min():.0f} to {dc.max():.0f} V, "
          f"bridge at {run.signals['BESS.m'][late].max():.0%} of its largest voltage")
    try:
        fig = draw(*runs.values())
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "data_center_battery.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
