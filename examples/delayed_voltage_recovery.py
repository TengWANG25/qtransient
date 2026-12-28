"""Air conditioners stall after a fault, and the voltage recovers only seconds later.

Run python examples/delayed_voltage_recovery.py from the checkout. It takes about a
minute. The simulation needs only NumPy and SciPy. If Matplotlib is installed, the
waveforms are also saved as delayed_voltage_recovery.png. Use --out DIR to save them
elsewhere.

On a hot day 1,260 air conditioners run in a neighborhood, a third of them on each phase.
A fault in the transmission grid lowers its voltage for five cycles. After a sag to 70 %
the voltage recovers at once. After a sag to 60 % the motors stand still. They draw almost
five times their normal current until their thermal protection has disconnected them.

The motors are the default of GridLAB-D's single-phase motor,
https://gridlab-d.readthedocs.io/en/docs/docs/3.0%20-%20Modeling%20Reference/Modules/Powerflow/Theory/Tech_DeltaSPIM/
The thermal protection follows that of motor D in the composite load model, with the
defaults of NERC's Technical Reference Document "Dynamic Load Modeling" of 2016. The grid,
the transformers, the other load and the fault are our choice. The contactors of the air
conditioners are left out. In reality many of them open at about half the rated voltage.
"""

from __future__ import annotations

import argparse
from math import exp, hypot, pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.control import every

HIGH, MIDDLE, HOME = 115e3, 12.47e3, 240.0  # V between phases, V between phases, V to neutral
SHORT_CIRCUIT, X_OVER_R = 1500e6, 10.0  # VA of the grid at 115 kV
SUBSTATION, SERVICE = 12e6, 10e6  # VA of the substation, and of all the small transformers of the homes together
UNITS, OTHER_LOAD = 420, 1.2e6  # air conditioners and W of resistors, both per phase
FAULT_AT, CLEAR_AT = 0.5, 0.5 + 5 / 60  # s
DT, END, PERIOD = 200e-6, 16.0, 10e-3  # s, the last one for the thermal protection
W = 2 * pi * 60
PHASES = "abc"

MOTOR = dict(rated_va=3500, rated_v=HOME, frequency_hz=60, main_r_pu=0.0365, main_x_pu=0.0544, auxiliary_r_pu=0.0729,
             auxiliary_x_pu=0.0761, turns=1.22, magnetizing_x_pu=2.28, rotor_r_pu=0.0486, rotor_x_pu=0.05,
             capacitor_x_pu=2.779, inertia_s=0.04)
LOAD = 1.0448  # per unit, the torque of the compressor


class ThermalProtection:
    """Disconnects the motors of one element little by little while they heat up.

    The heat of a motor is the electric power that does not reach its shaft, in per unit
    of the rated power. The temperature follows it with the time constant ``lag_s``. The
    motors are not all alike: the first one trips at the temperature ``first``, the last one
    at ``last``.
    """

    def __init__(self, name, units, lag_s=15.0, first=0.7, last=1.9):
        self.name, self.units, self.lag_s, self.first, self.last = name, units, lag_s, first, last
        self.temperature, self.left = 0.0, 1.0

    def __call__(self, now):
        name, left = self.name, self.left
        if left > 0:
            shaft = now.signal(f"{name}.torque") * now.signal(f"{name}.rpm") * pi / 30  # W of one motor
            heat = (now.signal(f"{name}.p") / (left * self.units) - shaft) / MOTOR["rated_va"]
            self.temperature += (heat - self.temperature) * (1 - exp(-PERIOD / self.lag_s))
            # A motor that has tripped stays disconnected
            self.left = min(left, max(0.0, (self.last - self.temperature) / (self.last - self.first)))
        if self.left < left:
            now.set(f"{name}.units", self.left * self.units)
        now.record(f"{name}.temperature", self.temperature)
        now.record(f"{name}.left", self.left)


def build_circuit(depth) -> qt.Circuit:
    """Grid, substation, feeder and homes. ``depth`` is the voltage of the grid during the fault, in per unit."""
    net = qt.Circuit("neighborhood")
    grid, feeder = HIGH ** 2 / SHORT_CIRCUIT / hypot(1, X_OVER_R), 0.03 * MIDDLE ** 2 / 9e6

    def size(t):
        return 1.03 * min(t / 20e-3, 1) * (depth if FAULT_AT <= t < CLEAR_AT else 1)

    for phase, angle in zip(PHASES, (0, -120, 120)):
        full = qt.sine(HIGH * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", lambda t, full=full: size(t) * full(t),
                               r_series=grid)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"high {phase}", grid * X_OVER_R / W)
        net.add_resistor(f"feeder R{phase}", f"middle {phase}", f"line {phase}", feeder)
        net.add_inductor(f"feeder L{phase}", f"line {phase}", f"end {phase}", feeder / W)
        net.add_resistor(f"load {phase}", f"home {phase}", "0", HOME ** 2 / OTHER_LOAD)
        net.add_single_phase_motor(f"AC {phase}", [f"home {phase}", "0"], **MOTOR, load_pu=LOAD, units=UNITS,
                                   running=True)
    net.add_transformer("substation", [f"high {p}" for p in PHASES], [f"middle {p}" for p in PHASES], "Dyn1",
                        rated_va=SUBSTATION, hv_v=HIGH, lv_v=MIDDLE, frequency_hz=60, reactance_pu=0.08,
                        resistance_pu=0.005, lv_neutral="0")
    net.add_transformer("service", [f"end {p}" for p in PHASES], [f"home {p}" for p in PHASES], "YNyn0",
                        rated_va=SERVICE, hv_v=MIDDLE, lv_v=HOME * sqrt(3), frequency_hz=60, reactance_pu=0.02,
                        resistance_pu=0.01, hv_neutral="0", lv_neutral="0")
    return net


def simulate(depth, dt=DT, end=END, lag_s=15.0):
    protection = [every(PERIOD)(ThermalProtection(f"AC {phase}", UNITS, lag_s)) for phase in PHASES]
    return qt.simulate(build_circuit(depth), dt, end, control=protection)


def total(run, signal):
    """Sum of a signal over the air conditioners of the three phases."""
    return sum(run.signals[f"AC {phase}.{signal}"] for phase in PHASES)


def voltage(run):
    """Voltage of the homes over the last cycle, in per cent of its rated value. Mean of the three phases."""
    return total(run, "v") / 3 / HOME * 100


def draw(mild, deep):
    """Voltage and speed around the fault, then voltage and reactive power until the end. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), gridspec_kw=dict(width_ratios=(1, 1.6), hspace=0.42, wspace=0.24))
    blue, grey = "#2068b2", "#6b6b6b"
    for run, color, width in ((mild, grey, 1.1), (deep, blue, 1.6)):
        shown = run.t > 0.2  # the voltages have built up
        volts, speed, reactive = voltage(run), total(run, "rpm") / 3, total(run, "q") / 1e6
        for ax, wave in zip(axes.flat, (volts, volts, speed, reactive)):
            ax.plot(run.t[shown], wave[shown], color=color, lw=width)
    for ax, title, label in zip(
            axes.flat, ("Voltage of the homes: it falls for five cycles",
                        "Voltage: after the deeper sag it recovers only seconds later",
                        "Speed: after the deeper sag the motors stop",
                        "Reactive power: high while the motors stand still"),
            ("Voltage (%)", "Voltage (%)", "Speed (rpm)", "Reactive power (Mvar)")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_xlim(0.45, 0.75)
        ax.axvspan(FAULT_AT, CLEAR_AT, color="#ececec", lw=0, zorder=0)
    for ax, top in zip(axes.flat, (112, 112, 4000, 14)):
        ax.set_ylim(0, top)
    for ax in axes[:, 1]:
        ax.set_xlim(0, END)
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")

    def note(ax, text, place, color, **options):
        ax.text(*place, text, color=color, fontsize=8.5, **options)

    left = total(deep, "left") / 3
    begin, end = deep.t[left < 1][0], deep.t[left <= 0][0]
    note(axes[0, 0], "Fault", ((FAULT_AT + CLEAR_AT) / 2, 8), grey, ha="center")
    for place, y in ((axes[0, 0], (88, 62)), (axes[1, 0], (3080, 760))):
        note(place, "Sag to 70 %", (0.742, y[0]), grey, ha="right")
        note(place, "Sag to 60 %", (0.742, y[1]), blue, ha="right")
    note(axes[0, 1], "Sag to 70 %", (3, 101), grey)
    note(axes[0, 1], "Sag to 60 %", (3, 62), blue)
    note(axes[0, 1], f"{begin:.1f} s to {end:.1f} s: the thermal protection\ndisconnects the motors", (begin, 34),
         "black")
    axes[0, 1].plot([begin, begin, end, end], [58, 54, 54, 58], color="black", lw=0.8)
    note(axes[1, 1], "Sag to 60 %", (3, 11.1), blue)
    note(axes[1, 1], "Sag to 70 %", (3, 0.6), grey)
    for column in axes.T:
        fig.align_ylabels(column)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    runs = {depth: simulate(depth) for depth in (0.7, 0.6)}
    for depth, run in runs.items():
        volts, left = voltage(run), total(run, "left") / 3
        before, after = np.searchsorted(run.t, (FAULT_AT, CLEAR_AT + 0.5)) - 1
        amps = [abs(complex(total(run, "p")[k], total(run, "q")[k])) / 3 / UNITS / (volts[k] / 100 * HOME)
                for k in (before, after)]
        low = np.nonzero(volts[before:] < 90)[0][-1] + before
        print(f"sag to {100 * depth:.0f} %: {volts[before]:.0f} % before and {volts[after]:.0f} % half a second "
              f"after the fault. An air conditioner draws {amps[0]:.0f} A and then {amps[1]:.0f} A")
        print(f"    above 90 % again {run.t[low] - CLEAR_AT:.2f} s after the fault, {volts[-1]:.0f} % at the end")
        if left[-1] < 1:
            print(f"    units trip from {run.t[left < 1][0]:.1f} s to {run.t[left <= left[-1]][0]:.1f} s")
    try:
        fig = draw(*runs.values())
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "delayed_voltage_recovery.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
