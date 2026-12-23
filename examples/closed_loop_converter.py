"""Control the output voltage of a 48 V to 12 V converter through a load step.

Run python examples/closed_loop_converter.py from the checkout. The simulation
needs only NumPy and SciPy. If Matplotlib is installed, the waveforms are also
saved as closed_loop_converter.png. Use --out DIR to save them elsewhere.

A switch and a diode chop 48 V at 100 kHz. Once per period a digital controller
reads the output voltage and the inductor current. The voltage controller sets
the current target, at most 60 A, and the current controller the duty cycle.
Each pulse sits in the middle of its period, so the sample at the start of a
period meets the inductor current halfway through its fall, close to the mean.

The values are our choice. Neglecting the resistances, the current loop has its
crossover at kp * 48 V / (2 pi L) = 9.9 kHz and the voltage loop at
kp / (2 pi C) = 2.0 kHz, well below the switching frequency.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.control import PI, every

VIN, ON_OHM, FORWARD_V = 48.0, 2e-3, 0.5
HENRY, FARAD = 10e-6, 2e-3
LOAD = 0.6  # ohm, 20 A at 12 V
PERIOD = 10e-6  # s
DT, STEP, END = 0.5e-6, 2e-3, 4e-3  # s
ZOOM = 3.6e-3  # s, start of the enlarged part of the figure


def build_circuit(load: float = LOAD) -> qt.Circuit:
    """Return the converter with a second load of 0.6 ohm behind an open switch."""
    net = qt.Circuit("48 V to 12 V converter")
    net.add_voltage_source("Vin", "in", "0", VIN)
    net.add_switch("S", "in", "sw", on_ohm=ON_OHM, closed=False)
    net.add_diode("D", "0", "sw", on_ohm=ON_OHM, forward_v=FORWARD_V)
    net.add_inductor("L", "sw", "out", HENRY)
    net.add_capacitor("C", "out", "0", FARAD)
    net.add_resistor("load", "out", "0", load)
    net.add_switch("second load", "out", "0", on_ohm=LOAD, closed=False)
    return net


def pulse_law():
    """Return a function that turns the two samples into the current target and the duty cycle."""
    voltage = PI(kp=25, ki=60e3, low=0, high=60)     # sets the current in A
    current = PI(kp=0.013, ki=160, low=0, high=0.9)  # sets the duty cycle

    def law(volts, amps):
        target = voltage(12 - volts, PERIOD)
        return target, current(target - amps, PERIOD)

    return law


def controller():
    """Return a new controller. It keeps the state of its two PI parts, so use it for one run."""
    law = pulse_law()

    @every(PERIOD)
    def control(now):
        target, duty = law(now.v("out"), now.i("L"))
        on = now.t + (1 - duty) / 2 * PERIOD
        now.switch("S", True, at=on)
        now.switch("S", False, at=on + duty * PERIOD)
        now.record("current target", target)
        now.record("duty cycle", duty)

    return control


def simulate(dt: float = DT, load: float = LOAD, end: float = END, step: float = STEP):
    """Run the converter from rest and connect the second load at the time ``step``."""
    return qt.simulate(build_circuit(load), dt, end, control=controller(),
                       events=[qt.SwitchEvent(step, "second load", True)])


def plot(run, path: Path):
    """Save the figure: the whole run on the left, three switching periods on the right."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    blue, orange, grey = "#2068b2", "#d4511b", "#5c5c5c"
    t, volts, amps = run.t * 1e3, run.v("out"), run.i("L")
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.2), sharex="col", width_ratios=(2.5, 1),
                             gridspec_kw=dict(wspace=0.28, hspace=0.16))
    (output, node), (current, ripple) = axes

    output.axhline(12, color="#8a8a8a", lw=0.8, zorder=0)
    output.plot(t, volts, color=blue, lw=1.4)
    after = np.flatnonzero(run.t > STEP)
    low = after[volts[after].argmin()]
    output.annotate(f"Second load connected.\nLowest point {volts[low]:.2f} V", (t[low], volts[low] - 0.15),
                    xytext=(t[low], 5.2), ha="center", va="top", color=grey, fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color=grey, lw=0.8))
    output.set(ylabel="Output voltage (V)", ylim=(0, 14), yticks=(0, 4, 8, 12))
    current.plot(t, amps, color=blue, lw=0.5, label="Inductor")
    current.plot(t, run.i("load") + run.i("second load"), color=orange, lw=1.6, label="Loads")
    current.set(xlim=(0, t[-1]), ylim=(0, 75), xlabel="Time (ms)", ylabel="Current (A)")
    current.legend(ncol=2, loc="upper right", frameon=False, fontsize=8.5)

    first = round(ZOOM / DT)
    part = slice(first, first + round(3 * PERIOD / DT) + 1)
    late = (run.t[part] - ZOOM) * 1e6
    node.plot(late, run.v("sw")[part], color=blue, lw=1, marker="o", ms=2)
    node.set(ylabel="Switch node (V)", ylim=(-6, 54), yticks=(0, 24, 48))
    ripple.plot(late, amps[part], color=blue, lw=1, marker="o", ms=2)
    ripple.set(xlim=(0, 30), xticks=(0, 10, 20, 30), ylim=(33, 47), yticks=(35, 40, 45),
               xlabel=f"Time after {ZOOM * 1e3:g} ms (µs)", ylabel="Inductor current (A)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.align_ylabels()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run = simulate()
    volts = run.v("out")
    print(f"{len(run.t) - 1} steps of {DT * 1e6:g} µs and {len(run.events)} changes of switches and "
          f"diode in {run.wall_time:.2f} s")
    print(f"{volts[(run.t > STEP - 20 * PERIOD) & (run.t <= STEP)].mean():.2f} V before the load step")
    print(f"{volts[run.t > STEP].min():.2f} V at the lowest point after the load step")
    print(f"{volts[-round(PERIOD / DT):].mean():.2f} V at the end")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    plot(run, args.out / "closed_loop_converter.png")
    print(f"Saved {args.out / 'closed_loop_converter.png'}")


if __name__ == "__main__":
    main()
