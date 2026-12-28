"""A motor drive with a diode rectifier during a voltage sag.

Run python examples/rectifier_sag.py from the checkout. The simulation needs only
NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved as
rectifier_sag.png. Use --out DIR to save them elsewhere.

A 1 MVA transformer feeds a 500 kW drive from a 13.8 kV grid. The capacitor on the
DC side of the drive is charged through a resistor first. At 200 ms a three-phase
fault on another feeder pulls the voltage down for five cycles. The drive goes on
taking 500 kW. At first the capacitor alone supplies it, then the rectifier draws
more current than before, and when the voltage comes back it recharges the
capacitor with a current peak.

The capacitor has 75 uF per kW, the lower end of the usual range (Stockman et al.,
"Voltage dip immunity test set-up for induction motor drives",
https://core.ac.uk/download/55826264.pdf, after Bollen, 2000). 5.75 % is the usual
impedance of transformers of 750 to 3750 kVA (SMU design guidelines, appendix 26-C,
table 2, after IEEE C57.12.34). The grid behind 0.1 ohm and 1.5 mH, the reactors in
front of the rectifier (3 % of the drive's impedance), the diodes and the fault are
our choice.
"""

from __future__ import annotations

import argparse
from math import pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

HIGH, LOW = 13.8e3, 480.0  # V between phases
POWER = 500e3  # W, what the drive takes
FARAD, REACTOR = 75e-6 * POWER / 1e3, 0.03 * LOW ** 2 / POWER / (2 * pi * 60)
LOAD_AT, FAULT_AT, TRIP_AT = 120e-3, 200.2e-3, 283.5e-3  # s
DT, END = 10e-6, 0.4  # s
PHASES = "abc"


def build_circuit() -> qt.Circuit:
    """Grid, transformer, rectifier and DC side. The fault and the contactor start open."""
    net = qt.Circuit("drive during a sag")
    for phase, angle in zip(PHASES, (0, -120, 120)):
        source = qt.sine(HIGH * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=0.1)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"high {phase}", 1.5e-3)
        net.add_switch(f"fault {phase}", f"high {phase}", "0", on_ohm=0.8, closed=False)
        net.add_inductor(f"X{phase}", f"low {phase}", phase, REACTOR)
    net.add_transformer("T1", [f"high {p}" for p in PHASES], [f"low {p}" for p in PHASES], "Dyn1",
                        rated_va=1e6, hv_v=HIGH, lv_v=LOW, frequency_hz=60, reactance_pu=0.0575,
                        resistance_pu=0.01)
    net.add_rectifier("R1", list(PHASES), "plus", "minus", forward_v=1.0)
    net.add_resistor("charging", "plus", "bus", 0.5)
    net.add_switch("contactor", "plus", "bus", on_ohm=1e-4, closed=False)
    net.add_capacitor("C", "bus", "minus", FARAD)
    net.add_current_source("drive", "bus", "minus", 0)
    return net


def drive(now):
    """Bridge the charging resistor above 600 V and take a constant power. Clear the fault at TRIP_AT."""
    volts = now.vdiff("bus", "minus")
    if volts > 600 and not now.closed("contactor"):
        now.switch("contactor", True)
    now.source("drive", POWER / volts if now.t > LOAD_AT else 0)
    if abs(now.t - TRIP_AT) < now.dt / 2:
        for phase in PHASES:
            now.trip(f"fault {phase}")


def simulate():
    return qt.simulate(build_circuit(), DT, END, control=drive,
                       events=[qt.SwitchEvent(FAULT_AT, f"fault {phase}", True) for phase in PHASES])


def rms(run, wave, start):
    """RMS value over the 60 Hz cycle that begins at the time start."""
    part = (run.t >= start) & (run.t < start + 1 / 60 - DT / 2)
    return float(np.sqrt(np.mean(wave[part] ** 2)))


def highest(run):
    """Largest of the three line currents at every sample."""
    return np.abs([run.i(f"R1.{phase}") for phase in PHASES]).max(axis=0)


def pause(run):
    """Begin and end of the time without line current after the fault."""
    idle = (run.t > FAULT_AT) & (highest(run) < 1)
    first = int(idle.argmax())
    return float(run.t[first]), float(run.t[first + int((~idle[first:]).argmax())])


def draw(run):
    """Voltages behind the transformer, DC voltage and line currents. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.2), sharex=True,
                             gridspec_kw=dict(hspace=0.36, height_ratios=(1, 1, 1.4)))
    cleared = max(event.time_s for event in run.events if event.resistor.startswith("fault"))
    shown = (run.t >= 0.18) & (run.t <= 0.35)
    ms = run.t[shown] * 1e3
    for phase, color, dash in zip(PHASES, ("#2068b2", "#c24712", "#007a6f"), ("-", (0, (5, 1.6)), (0, (1.6, 1.2)))):
        style = dict(color=color, ls=dash, lw=1.2, label=f"Phase {phase}")
        axes[0].plot(ms, run.v(f"low {phase}")[shown], **style)
        axes[2].plot(ms, run.i(f"R1.{phase}")[shown] / 1e3, **style)
    axes[1].plot(ms, run.vdiff("bus", "minus")[shown], color="#3a3a3a", lw=1.5)
    for ax, title, label in zip(axes, (
            "Voltages to ground behind the transformer", "DC voltage: the capacitor feeds the drive alone at first",
            "Line currents: a pause, then more than before the sag, and a peak as the voltage returns"),
            ("Voltage (V)", "Voltage (V)", "Current (kA)")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0, y=0.08)
        ax.axvspan(FAULT_AT * 1e3, cleared * 1e3, color="#ececec", lw=0, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].text((FAULT_AT + cleared) / 2 * 1e3, 0.93, "Fault on another feeder",
                 transform=axes[1].get_xaxis_transform(), ha="center", va="top", color="#5c5c5c", fontsize=8.5)
    axes[0].legend(loc="lower right", ncols=3, frameon=False, fontsize=8.5, bbox_to_anchor=(1.01, 0.96))
    axes[2].set_xlabel("Time (ms)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run = simulate()
    volts, amps, before, during = run.vdiff("bus", "minus"), highest(run), FAULT_AT - 1 / 60, TRIP_AT - 1 / 60
    for title, start in (("before the sag", before), ("during its last cycle", during)):
        print(f"{title}: {rms(run, run.vdiff('low a', 'low b'), start):.0f} V between the phases, "
              f"{rms(run, run.i('R1.a'), start):.0f} A in phase a, RMS")
    begin, end = pause(run)
    alone = sqrt(np.interp(begin, run.t, volts) ** 2 - 2 * POWER / FARAD * (end - begin))
    print(f"no line current for {1e3 * (end - begin):.1f} ms, DC voltage then {np.interp(end, run.t, volts):.1f} V "
          f"(with the capacitor alone {alone:.1f} V)")
    print(f"lowest DC voltage: {volts[run.t > LOAD_AT].min():.0f} V")
    for title, first, last in (("before the sag", before, FAULT_AT), ("after it", TRIP_AT, END)):
        print(f"highest line current {title}: {amps[(run.t >= first) & (run.t < last)].max():.0f} A")
    try:
        fig = draw(run)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "rectifier_sag.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
