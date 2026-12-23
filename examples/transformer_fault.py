"""A ground fault on the 480 V side of a delta-wye transformer.

Run python examples/transformer_fault.py from the checkout. The simulation needs
only NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved as
transformer_fault.png. Use --out DIR to save them elsewhere.

A 2.5 MVA transformer feeds a 480 V switchboard from a 13.8 kV grid. Phase a of
the switchboard touches ground at 33 ms. A relay reads the current in the
transformer's neutral and trips the breaker of all three phases after three
cycles. On the 13.8 kV side the fault looks like one between phases a and c.

5.75 % is the usual impedance of units of 750 to 3750 kVA (SMU design guidelines,
appendix 26-C, table 2, after IEEE C57.12.34). The grid behind 0.05 ohm and 1 mH,
the load and the relay settings are our choice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import qtransient as qt

HIGH, LOW = 13.8e3, 480.0  # V between phases
FAULT_AT = 33e-3  # s
PICKUP, DELAY = 1200.0, 50e-3  # A and s
DT, END = 20e-6, 0.12  # s
PHASES = "abc"


def build_circuit() -> qt.Circuit:
    """Grid, transformer, breaker and load. The switch named fault starts open."""
    net = qt.Circuit("480 V switchboard")
    for phase, angle in zip(PHASES, (0, -120, 120)):
        source = qt.sine(HIGH * (2 / 3) ** 0.5, 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=0.05)
        net.add_inductor(f"L{phase}", f"grid {phase}", f"high {phase}", 1e-3)
        net.add_switch(f"breaker {phase}", f"low {phase}", f"board {phase}", on_ohm=1e-5)
        net.add_resistor(f"load {phase}", f"board {phase}", "0", 0.15)
    net.add_transformer("T1", [f"high {p}" for p in PHASES], [f"low {p}" for p in PHASES], "Dyn1",
                        rated_va=2.5e6, hv_v=HIGH, lv_v=LOW, frequency_hz=60,
                        reactance_pu=0.0575, resistance_pu=0.006)
    net.add_switch("fault", "board a", "0", on_ohm=1e-3, closed=False)
    return net


def ground_fault_relay():
    """Trip the breaker DELAY after the neutral current first exceeds PICKUP."""
    seen = []

    def relay(now):
        if not seen and abs(now.i("T1.lv.n")) > PICKUP:
            seen.append(now.t)
        if seen and now.t >= seen[0] + DELAY:
            for phase in PHASES:
                now.trip(f"breaker {phase}")

    return relay


def simulate():
    return qt.simulate(build_circuit(), DT, END, control=ground_fault_relay(),
                       events=[qt.SwitchEvent(FAULT_AT, "fault", True)])


def rms(run, name, start):
    """RMS value over the 60 Hz cycle that begins at the time start."""
    k = round(start / DT) + np.arange(round(1 / 60 / DT))
    return float(np.sqrt(np.mean(run.i(name)[k] ** 2)))


def draw(run):
    """Line currents on both sides. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.4), sharex=True, gridspec_kw=dict(hspace=0.3))
    t = run.t * 1e3
    colors = "#2068b2", "#d4511b", "#008478"
    dashes = "-", (0, (5, 1.6)), (0, (1.4, 1.2))
    for ax, side, sign, title in zip(axes, ("lv", "hv"), (-1, 1), (  # from the grid towards the board
            "480 V side: phase a feeds the fault", "13.8 kV side: phases a and c carry it")):
        for phase, color, dash in zip(PHASES, colors, dashes):
            ax.plot(t, sign * run.i(f"T1.{side}.{phase}") / 1e3, color=color, ls=dash, lw=1.5,
                    label=f"Phase {phase}")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel("Current (kA)")
        ax.margins(x=0, y=0.1)
        ax.spines[["top", "right"]].set_visible(False)
    opened = max(event.time_s for event in run.events) * 1e3
    top = axes[0].get_ylim()[1]
    for at, text, side in ((FAULT_AT * 1e3, "Fault ", "right"), (opened, " Breaker open", "left")):
        for ax in axes:
            ax.axvline(at, color="#8a8a8a", lw=0.8, zorder=0)
        axes[0].text(at, top, text, ha=side, va="top", color="#5c5c5c", fontsize=8.5)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.94), frameon=False, fontsize=8.5)
    axes[1].set_xlabel("Time (ms)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run = simulate()
    print(f"fault current: {abs(run.i('fault')).max() / 1e3:.1f} kA peak, "
          f"{rms(run, 'fault', 66e-3) / 1e3:.1f} kA RMS in the third cycle")
    for phase in PHASES:
        name = f"T1.hv.{phase}"
        print(f"13.8 kV phase {phase}: {rms(run, name, 16e-3):4.0f} A RMS before the fault, "
              f"{rms(run, name, 66e-3):4.0f} A in its third cycle")
    for event in run.events[1:]:
        print(f"{event.resistor} opens at {event.time_s * 1e3:.2f} ms")
    try:
        fig = draw(run)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "transformer_fault.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
