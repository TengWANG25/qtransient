"""A solar plant during a grid fault, with and without support from its inverter.

Run python examples/solar_plant_fault.py from the checkout. The simulation needs
only NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved as
solar_plant_fault.png. Use --out DIR to save them elsewhere.

A 2.5 MVA solar inverter feeds a 13.8 kV grid through a transformer. Loads of 3 MW
are connected to the same bus. At 200 ms a three-phase fault pulls the voltage
down to less than half for nine cycles. The set-point stays at 2.25 MW, but the
inverter limits its current to 1.1 times the rated one. In the second run a control
adds reactive current: twice the part of the voltage that is missing below 90 %.
It has priority over the active current.

Inverters of this size have 550 V between the phases, for example the Sunny Central
2500-EV of SMA (https://www.filbuild.com/b2b/solaren/pdf/SMA-CENTRAL-INVERTER-SC2500-10.pdf).
Fault ride-through controls inject a reactive current in proportion to the missing
voltage beyond a dead band of 10 % (https://arxiv.org/pdf/2106.09624, equation 1).
5.75 % is the usual impedance of transformers of 750 to 3750 kVA (SMU design
guidelines, appendix 26-C, table 2, after IEEE C57.12.34). The grid with a
short-circuit power of 15 MVA, the load, the fault and the factor of two are our choice.
"""

from __future__ import annotations

import argparse
from math import hypot, pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

HIGH, LOW, RATED = 13.8e3, 550.0, 2.5e6  # V between phases, V, VA
POWER, LOAD = 2.25e6, 3e6  # W
SHORT_CIRCUIT, X_OVER_R = 15e6, 10.0  # VA of the grid at the 13.8 kV bus
FAULT_AT, TRIP_AT = 200e-3, 350e-3  # s
DT, END = 20e-6, 0.5  # s
PHASES = "abc"


def build_circuit() -> qt.Circuit:
    """Grid, load, transformer and inverter. The voltage and then the power rise slowly. The fault starts open."""
    net = qt.Circuit("solar plant")
    ohm = HIGH ** 2 / SHORT_CIRCUIT / hypot(1, X_OVER_R)
    for phase, angle in zip(PHASES, (0, -120, 120)):
        full = qt.sine(HIGH * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", lambda t, full=full: min(t / 20e-3, 1) * full(t),
                               r_series=ohm)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"bus {phase}", ohm * X_OVER_R / (2 * pi * 60))
        net.add_resistor(f"load {phase}", f"bus {phase}", "0", HIGH ** 2 / LOAD)
        net.add_switch(f"fault {phase}", f"bus {phase}", "0", on_ohm=6.0, closed=False)
    net.add_transformer("T1", [f"bus {p}" for p in PHASES], list(PHASES), "Dyn1", rated_va=RATED, hv_v=HIGH,
                        lv_v=LOW, frequency_hz=60, reactance_pu=0.0575, resistance_pu=0.01)
    net.add_grid_following_inverter("PV", list(PHASES), rated_va=RATED, rated_v=LOW, frequency_hz=60,
                                    p_w=lambda t: POWER * np.interp(t, (40e-3, 90e-3), (0, 1)))
    return net


def support(now):
    """Reactive current of twice the voltage that is missing below 90 %."""
    volts = now.signal("PV.v") / LOW
    now.set("PV.q", 2 * max(0.9 - volts, 0) * volts * RATED if now.t > 100e-3 else 0)


def clear(now):
    """End the fault in each phase at the next zero of its current."""
    if abs(now.t - TRIP_AT) < now.dt / 2:
        for phase in PHASES:
            now.trip(f"fault {phase}")


def simulate(*controls):
    return qt.simulate(build_circuit(), DT, END, control=[clear, *controls],
                       events=[qt.SwitchEvent(FAULT_AT, f"fault {phase}", True) for phase in PHASES])


def rms_voltage(run):
    """RMS value between the phases over the last cycle, from all three voltages."""
    squares = sum(run.vdiff(x, y) ** 2 for x, y in ("ab", "bc", "ca")) / 3
    cycle = round(1 / 60 / DT)
    total = np.cumsum(np.r_[np.zeros(cycle), squares])
    return np.sqrt((total[cycle:] - total[:-cycle]) / cycle)


def draw(plain, helped):
    """Voltage with and without support, then the power and the currents with it. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.2), sharex=True,
                             gridspec_kw=dict(hspace=0.36, height_ratios=(1, 1, 1.4)))
    cleared = max(event.time_s for event in helped.events)
    shown = (helped.t >= 0.17) & (helped.t <= 0.42)
    ms, blue, orange, green, grey = helped.t[shown] * 1e3, "#2068b2", "#c24712", "#007a6f", "#5c5c5c"
    axes[0].plot(ms, rms_voltage(helped)[shown], color=blue, lw=1.5, label="With support")
    axes[0].plot(ms, rms_voltage(plain)[shown], color=grey, lw=1.5, ls=(0, (5, 1.6)), label="Without")
    axes[1].plot(ms, helped.signals["PV.p"][shown] / 1e6, color=orange, lw=1.2, label="Active (MW)")
    axes[1].plot(ms, helped.signals["PV.q"][shown] / 1e6, color=green, lw=1.2, ls=(0, (5, 1.6)),
                 label="Reactive (Mvar)")
    for phase, color, dash in zip(PHASES, (blue, orange, green), ("-", (0, (5, 1.6)), (0, (1.6, 1.2)))):
        axes[2].plot(ms, helped.i(f"PV.{phase}")[shown] / 1e3, color=color, ls=dash, lw=1.2, label=f"Phase {phase}")
    limit = 1.1 * RATED / LOW * sqrt(2 / 3) / 1e3
    for level in (limit, -limit):
        axes[2].axhline(level, color=grey, lw=0.8, zorder=0.5)
    axes[2].text(ms[-1], limit + 0.2, "1.1 times the rated current", ha="right", va="bottom", color=grey, fontsize=8.5)
    for ax, title, label in zip(axes, (
            "Voltage at the inverter: higher with support",
            "Power with support: less active, more reactive",
            "Currents with support: the inverter holds its limit"),
            ("Voltage (V, RMS)", "Power", "Current (kA)")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0, y=0.08)
        ax.axvspan(FAULT_AT * 1e3, cleared * 1e3, color="#ececec", lw=0, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text((FAULT_AT + cleared) / 2 * 1e3, 0.93, "Fault", transform=axes[0].get_xaxis_transform(),
                 ha="center", va="top", color=grey, fontsize=8.5)
    axes[0].set_ylim(bottom=0)
    axes[2].set_ylim(-1.45 * limit, 1.45 * limit)
    for ax in axes:
        ax.legend(loc="lower right", bbox_to_anchor=(1.01, 0.96), ncols=3, frameon=False, fontsize=8.5)
    axes[2].set_xlabel("Time (ms)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    runs = {"without support": simulate(), "with support": simulate(support)}
    rated = RATED / LOW * sqrt(2 / 3)
    for title, run in runs.items():
        late, volts = round(TRIP_AT / DT), rms_voltage(run)
        p, q, amps = (run.signals["PV." + name] for name in ("p", "q", "id"))
        amps = np.hypot(amps, run.signals["PV.iq"]) / rated
        print(f"{title}, at the end of the fault: {volts[late]:.0f} V, {p[late] / 1e6:.2f} MW, {q[late] / 1e6:.2f} Mvar, "
              f"{amps[late]:.2f} times the rated current")
        away = (run.t > TRIP_AT) & (np.abs(p - POWER) > 0.05 * POWER)
        cleared = max(event.time_s for event in run.events)
        print(f"  the power is back within 5 % {1e3 * (run.t[away][-1] - cleared):.0f} ms after the fault. "
              f"Highest voltage then: {volts[run.t > cleared].max():.0f} V")
    try:
        fig = draw(*runs.values())
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "solar_plant_fault.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
