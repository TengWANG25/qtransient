"""An induction motor starts and rides through a fault.

Run python examples/motor_start.py from the checkout. The simulation needs only NumPy
and SciPy. If Matplotlib is installed, the waveforms are also saved as motor_start.png.
Use --out DIR to save them elsewhere.

The motor drives a pump on a 480 V bus behind a 225 kVA transformer. It starts at 50 ms
by closing its breaker. At 1 s a fault on the 13.8 kV side pulls the voltage down for
about six cycles.

The data of the 50 hp motor are those of P. C. Krause, O. Wasynczuk and S. D. Sudhoff,
Analysis of Electric Machinery, reprinted for example in
https://researchrepository.wvu.edu/cgi/viewcontent.cgi?article=2220&context=etd.
The pump, the grid, the transformer, the other load and the fault are our choice.
"""

from __future__ import annotations

import argparse
from math import hypot, pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

HIGH, LOW, TRANSFORMER = 13.8e3, 480.0, 225e3  # V between phases, V, VA
SHORT_CIRCUIT, X_OVER_R = 50e6, 10.0  # VA of the grid at 13.8 kV
OTHER_LOAD = 50e3  # W on the 480 V bus
START_AT, FAULT_AT, CLEAR_AT = 50e-3, 1.0, 1.1  # s
DT, END = 50e-6, 1.6  # s
W = 2 * pi * 60
PHASES = "abc"

#: 50 hp, 460 V, 1705 rpm at rated load. The source gives ohms at 60 Hz, with the rotor referred to the stator.
VA, VOLTS, SYNCHRONOUS = 37.3e3, 460.0, 1800.0  # VA, V, rpm
OHM = VOLTS ** 2 / VA  # 1 per unit
MOTOR = dict(rated_va=VA, rated_v=VOLTS, frequency_hz=60, poles=4, stator_r_pu=0.087 / OHM, stator_x_pu=0.302 / OHM,
             magnetizing_x_pu=13.08 / OHM, rotor_r_pu=0.228 / OHM, rotor_x_pu=0.302 / OHM,
             inertia_s=1.662 * (SYNCHRONOUS * pi / 30) ** 2 / 2 / VA)  # from 1.662 kg m2


def pump(t, speed):
    """Torque of a pump in per unit. It grows with the square of the speed and has 198 N m at 1705 rpm."""
    return 198.0 * (SYNCHRONOUS * pi / 30) / VA * (speed * SYNCHRONOUS / 1705) ** 2


def build_circuit() -> qt.Circuit:
    """Grid, transformer, bus and motor. The voltage rises within 20 ms, while the breaker is still open."""
    net = qt.Circuit("motor start")
    ohm = HIGH ** 2 / SHORT_CIRCUIT / hypot(1, X_OVER_R)
    for phase, angle in zip(PHASES, (0, -120, 120)):
        full = qt.sine(HIGH * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", lambda t, full=full: min(t / 20e-3, 1) * full(t),
                               r_series=ohm)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"high {phase}", ohm * X_OVER_R / W)
        net.add_switch(f"fault {phase}", f"high {phase}", "0", on_ohm=2.0, closed=False)
        net.add_resistor(f"load {phase}", f"bus {phase}", "0", LOW ** 2 / OTHER_LOAD)
        net.add_switch(f"breaker {phase}", f"bus {phase}", f"motor {phase}", closed=False)
    net.add_transformer("T1", [f"high {p}" for p in PHASES], [f"bus {p}" for p in PHASES], "Dyn1",
                        rated_va=TRANSFORMER, hv_v=HIGH, lv_v=LOW, frequency_hz=60, reactance_pu=0.045,
                        resistance_pu=0.01)
    return net.add_induction_motor("M1", [f"motor {p}" for p in PHASES], **MOTOR, load_pu=pump)


def clear(now):
    """End the fault in each phase at the next zero of its current."""
    if abs(now.t - CLEAR_AT) < now.dt / 2:
        for phase in PHASES:
            now.trip(f"fault {phase}")


def simulate(dt=DT, end=END):
    events = [qt.SwitchEvent(START_AT, f"breaker {phase}", True) for phase in PHASES]
    events += [qt.SwitchEvent(FAULT_AT, f"fault {phase}", True) for phase in PHASES if FAULT_AT < end]
    return qt.simulate(build_circuit(), dt, end, control=clear, events=events)


def rms(run, waves):
    """RMS value over the last cycle, averaged over three phases."""
    squares = sum(wave ** 2 for wave in waves) / len(waves)
    cycle = round(1 / 60 / run.t[1])
    total = np.cumsum(np.r_[np.zeros(cycle), squares])
    return np.sqrt((total[cycle:] - total[:-cycle]) / cycle)


def bus_voltage(run):
    return rms(run, [run.vdiff(f"bus {x}", f"bus {y}") for x, y in ("ab", "bc", "ca")])


def motor_current(run):
    return rms(run, [run.i(f"M1.{phase}") for phase in PHASES])


def draw(run):
    """Voltage of the bus, current, speed and torque of the motor. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(4, 1, figsize=(8, 7.4), sharex=True, gridspec_kw=dict(hspace=0.42))
    t, blue, grey = run.t, "#2068b2", "#5c5c5c"
    cleared = max(event.time_s for event in run.events)
    for ax, wave, title, label in zip(
            axes, (bus_voltage(run), motor_current(run), run.signals["M1.rpm"], run.signals["M1.torque"]),
            ("Voltage of the 480 V bus: it sags during the start, and deeply during the fault",
             "Current of the motor: high until the motor is up to speed, and again after the fault",
             "Speed: the motor slows down during the fault and recovers",
             "Torque: it swings while the flux builds up"),
            ("Voltage (V, RMS)", "Current (A, RMS)", "Speed (rpm)", "Torque (N m)")):
        ax.plot(t, wave, color=blue, lw=1.3)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0, y=0.12)
        ax.axvspan(FAULT_AT, cleared, color="#ececec", lw=0, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].axhline(1800, color=grey, lw=0.8, ls=(0, (5, 1.6)), zorder=0.5)
    axes[2].annotate("Synchronous speed", (0.01, 1800), (0, 3), textcoords="offset points", color=grey, fontsize=8.5)
    axes[3].axhline(0, color=grey, lw=0.8, zorder=0.5)
    axes[1].text((FAULT_AT + cleared) / 2, 0.95, "Fault", transform=axes[1].get_xaxis_transform(),
                 ha="center", va="top", color=grey, fontsize=8.5)
    axes[1].text(START_AT + 0.05, 1.0, "Breaker closes", transform=axes[1].get_xaxis_transform(),
                 va="top", color=grey, fontsize=8.5)
    for ax in axes[:3]:
        ax.set_ylim(bottom=0)
    axes[2].set_ylim(top=2150)
    axes[3].set_xlabel("Time (s)")
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run = simulate()
    volts, amps, rpm = bus_voltage(run), motor_current(run), run.signals["M1.rpm"]
    started, before = (run.t > START_AT + 1 / 60) & (run.t < FAULT_AT), run.t < START_AT
    steady = amps[started][-1]
    ready = run.t[started][rpm[started] > 0.95 * rpm[started][-1]][0] - START_AT
    print(f"start: {volts[before][-1]:.0f} V on the bus before and {volts[started].min():.0f} V at the lowest, "
          f"up to {amps[started].max():.0f} A. After {ready:.2f} s the motor has 95 % of its speed. "
          f"Then it takes {steady:.0f} A at {rpm[started][-1]:.0f} rpm")
    faulted = run.t > FAULT_AT
    print(f"fault: down to {volts[faulted].min():.0f} V and {rpm[faulted].min():.0f} rpm, "
          f"then up to {amps[faulted].max():.0f} A")
    try:
        fig = draw(run)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "motor_start.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
