"""A standby generator picks up the load of a data center and starts a chiller.

Run python examples/standby_generator.py from the checkout. The simulation needs only
NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved as
standby_generator.png. Use --out DIR to save them elsewhere.

The grid has failed, and a diesel generator of 2,500 kW feeds the 480 V bus. It takes
over 1,200 kW at 100 ms. At 1.5 s the motor of a chiller starts across the line. The
voltage dips until the exciter raises the field current, and the frequency falls until
the governor gives the engine more fuel.

The data of the generator and the time constant of its exciter are those of
https://powergenenterprises.com/mpattachment/file/download/id/5195, a data sheet of a
Cat 3516 set. The motor has typical data from the documentation of PSCAD, see
docs/induction_motor.md. What the data sheet does not give is our choice: the leakage
reactance, the inertia of the engine, the governor, and the gain and the limits of the
exciter. The loads are our choice as well.
"""

from __future__ import annotations

import argparse
from math import pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

VA, VOLTS, W, PHASES = 3.125e6, 480.0, 2 * pi * 60, "abc"
LOAD = VOLTS ** 2 / complex(1.2e6, -0.3e6)  # resistance and reactance that take 1,200 kW and 300 kvar
LOAD_AT, MOTOR_AT, END, DT = 0.1, 1.5, 3.0, 100e-6  # s

#: The data sheet has the short-circuit time constant 6.0 ms of the q axis. With one damper winding the
#: open-circuit one is longer by the ratio of the reactances. The resistance follows from the time constant
#: 41.4 ms of the armature and the reactance 0.1166 for the negative sequence.
GENERATOR = dict(rated_va=VA, rated_v=VOLTS, frequency_hz=60, poles=4, xd_pu=2.8673, xd1_pu=0.1804, xd2_pu=0.1194,
                 xq_pu=1.2709, xq2_pu=0.1139, xl_pu=0.07, ra_pu=0.1166 / (W * 41.4e-3), td10_s=5.393, td20_s=7.9e-3,
                 tq20_s=6.0e-3 * 1.2709 / 0.1139, inertia_s=1.0)  # the rotor of the generator alone has 0.38 s
#: The lead of 0.25 s makes up for the time constant of the exciter, 0.258 s.
EXCITER = qt.SEXS(k=100, ta_tb=5, tb_s=0.05, te_s=0.258, emin_pu=0, emax_pu=7)
#: The engine follows its fuel at once here. It gives 110 % of 2,500 kW at most.
GOVERNOR = qt.TGOV1(r_pu=0.04, t1_s=0.1, t2_s=0, t3_s=0, vmax_pu=2.75e6 / VA)

#: 500 hp
MOTOR = dict(rated_va=450e3, rated_v=VOLTS, frequency_hz=60, poles=4, stator_r_pu=0.066, stator_x_pu=0.046,
             magnetizing_x_pu=3.86, rotor_r_pu=0.298, rotor_x_pu=0.122, second_cage_pu=(0.018, 0.105),
             inertia_s=0.265)


def build_circuit() -> qt.Circuit:
    """The generator turns without a load at first. Two breakers connect the load and the motor to its bus."""
    net = qt.Circuit("standby generator")
    net.add_synchronous_generator("G1", [f"bus {p}" for p in PHASES], **GENERATOR, exciter=EXCITER, governor=GOVERNOR)
    for phase in PHASES:
        net.add_switch(f"feeder {phase}", f"bus {phase}", f"load {phase}", closed=False)
        net.add_resistor(f"R{phase}", f"load {phase}", f"mid {phase}", LOAD.real)
        net.add_inductor(f"L{phase}", f"mid {phase}", "0", LOAD.imag / W)
        net.add_switch(f"starter {phase}", f"bus {phase}", f"motor {phase}", closed=False)
    return net.add_induction_motor("M1", [f"motor {p}" for p in PHASES], **MOTOR,
                                   load_pu=lambda t, speed: 0.8 * speed ** 2)


def simulate(dt=DT, end=END):
    changes = [(at, breaker) for at, breaker in ((LOAD_AT, "feeder"), (MOTOR_AT, "starter")) if at < end]
    events = [qt.SwitchEvent(at, f"{breaker} {phase}", True) for at, breaker in changes for phase in PHASES]
    return qt.simulate(build_circuit(), dt, end, events=events)


def bus_voltage(run):
    """RMS value over the last cycle, averaged over three phases."""
    squares = sum(run.vdiff(f"bus {x}", f"bus {y}") ** 2 for x, y in ("ab", "bc", "ca")) / 3
    cycle = round(1 / 60 / run.t[1])
    total = np.cumsum(np.r_[np.zeros(cycle), squares])
    return np.sqrt((total[cycle:] - total[:-cycle]) / cycle)


def frequency(run):
    return run.signals["G1.rpm"] * GENERATOR["poles"] / 120


def draw(run):
    """Voltage and frequency of the bus, power and field. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(4, 1, figsize=(8, 7.4), sharex=True, gridspec_kw=dict(hspace=0.42))
    t, blue, orange, grey = run.t, "#2068b2", "#c2570c", "#5c5c5c"
    late = t > 1 / 60  # when there is a whole cycle
    for ax, title, label in zip(
            axes, ("Voltage of the bus: it dips until the field current has grown",
                   "Frequency: it falls until the engine delivers what the loads take",
                   "Power: first the rotating mass covers the difference",
                   "Field: the exciter forces the current up against the inductance of the winding"),
            ("Voltage (V, RMS)", "Frequency (Hz)", "Power (MW)", "Field (per unit)")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].plot(t[late], bus_voltage(run)[late], color=blue, lw=1.3)
    axes[1].plot(t, frequency(run), color=blue, lw=1.3)
    for ax, names, labels, scale in ((axes[2], ("p", "pm"), ("Generator", "Engine"), 1e-6),
                                     (axes[3], ("ifd", "efd"), ("Current", "Voltage"), 1)):
        for name, label, color, style in zip(names, labels, (blue, orange), ("-", (0, (5, 1.6)))):
            ax.plot(t, scale * run.signals[f"G1.{name}"], color=color, lw=1.3, ls=style, label=label)
        ax.legend(frameon=False, loc="upper left", ncols=2, borderaxespad=0.1, bbox_to_anchor=(0.04, 1))
    for ax in axes:
        ax.margins(x=0, y=0.12)
        for at in (LOAD_AT, MOTOR_AT):
            ax.axvline(at, color=grey, lw=0.8, ls=(0, (2, 2)), zorder=0.5)
    axes[0].set_ylim(top=520)
    axes[2].set_ylim(bottom=0, top=3)
    axes[3].set_ylim(bottom=0, top=9)
    for at, what in ((LOAD_AT, "1,200 kW"), (MOTOR_AT, "Motor starts")):
        axes[0].annotate(what, (at, 1), (4, 0), xycoords=axes[0].get_xaxis_transform(), textcoords="offset points",
                         va="top", color=grey, fontsize=8.5)
    axes[3].set_xlabel("Time (s)")
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run = simulate()
    volts, hertz, rpm = bus_voltage(run), frequency(run), run.signals["M1.rpm"]
    for what, begin, end in (("load", LOAD_AT, MOTOR_AT), ("motor", MOTOR_AT, END + DT)):
        part = (run.t > begin + 1 / 60) & (run.t < end - DT / 2)
        print(f"{what}: at least {volts[part].min():.0f} V and {hertz[part].min():.2f} Hz, "
              f"at the end {volts[part][-1]:.0f} V and {hertz[part][-1]:.2f} Hz. "
              f"Field voltage up to {run.signals['G1.efd'][part].max():.1f} per unit")
    ready = run.t[rpm > 0.95 * rpm[-1]][0] - MOTOR_AT
    print(f"the motor has 95 % of its speed after {ready:.2f} s")
    try:
        fig = draw(run)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "standby_generator.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
