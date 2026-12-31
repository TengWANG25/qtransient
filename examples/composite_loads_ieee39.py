"""The same fault in the IEEE 39-bus system with two models of its loads: impedances and composite loads.

Run python examples/composite_loads_ieee39.py from the checkout. It needs PYPOWER for the case
(pip install pypower) and takes about two and a half minutes. If Matplotlib is installed, the results
are also saved as composite_loads_ieee39.png. Use --out DIR to save them elsewhere.

The fault and the trip of the line from bus 16 to bus 17 are those of examples/ieee39_fault.py. A
power flow case tells how much power every load takes, but not what it consists of. In the first run
the loads are impedances. In the second one they are composite loads with the data that NERC
recommends as a first choice for a hot summer day: 45 % three-phase motors, 15 % air conditioners,
10 % electronic and 30 % static load. The fault makes most of the air conditioners stall. They keep
the voltage low until their thermal protection has disconnected them.

The loads at the buses 9 and 12 stay impedances in both runs, because their reactive power is larger
than the active one.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np

import qtransient as qt
from ieee39_fault import FAULT, LINE, PHASES, TRIP, frequency, load_case, relay, units
from qtransient import powerflow as pf

BUS, END, DT = 16, 12.0, 100e-6


def build_circuit(case, loads) -> qt.Circuit:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*stay impedances")  # see above
        net = pf.to_circuit(case, frequency_hz=60, machines="typical", loads=loads, breakers=[LINE], waves_from_s=DT)
    for phase in PHASES:  # on the line, behind the breaker at bus 16
        net.add_switch(f"fault {phase}", f"{LINE}.start.{phase}", "0", on_ohm=1e-3, closed=False)
    return net


def simulate(case, loads, end=END):
    faults = [qt.SwitchEvent(FAULT, f"fault {phase}", True) for phase in PHASES]
    keep = [f"{BUS}?", "generator *.rpm"] + ["load *.p", "load *.q", "load *.D.*"] * (loads is not None)
    return qt.simulate(build_circuit(case, loads), DT, end, start="steady", events=faults, control=relay, keep=keep)


def mean(values):
    """Mean over the last cycle. Before the first sample everything was in steady state."""
    cycle = round(1 / 60 / DT)
    sums = np.cumsum(np.concatenate([np.full(cycle, values[:cycle].mean()), values]))
    return (sums[cycle:] - sums[:-cycle]) / cycle


def size(run, case):
    """Time and the voltage of the bus as the RMS value over one cycle, in per unit of the rated one."""
    kv = case.bus[case.bus[:, 0] == BUS, 9].item()
    return run.t, np.sqrt(mean(sum((run.v(f"{BUS}{phase}") / (kv * 1e3)) ** 2 for phase in PHASES)))


def composite(run):
    """Names of the composite loads."""
    return sorted({name.split(".")[0] for name in run.signals if name.startswith("load")})


def total(run, signal):
    """Sum of a power over all composite loads in W or var."""
    return sum(run.signals[f"{name}.{signal}"] for name in composite(run))


def share(run, signal):
    """Mean of a share of the air conditioners, weighted with their power at the start."""
    names = composite(run)
    weights = [run.signals[f"{name}.D.p"][0] for name in names]
    return np.average([run.signals[f"{name}.D.{signal}"] for name in names], axis=0, weights=weights)


def draw(plain, real, case):
    """Voltage, air conditioners and power of the loads. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True, gridspec_kw=dict(hspace=0.32,
                                                                                   height_ratios=(1.35, 1, 1)))
    blue, orange, grey, thin = "#2068b2", "#c2570c", "#5c5c5c", slice(None, None, 20)
    for run, name, color, style in ((plain, "Impedances", grey, (0, (4, 1.5))), (real, "Composite loads", blue, "-")):
        t, volts = size(run, case)
        axes[0].plot(t[thin], volts[thin], color=color, ls=style, lw=1.5, label=name)
    axes[0].set_ylim(0, 1.15)
    stalled, on = share(real, "stalled"), share(real, "on")
    axes[1].plot(real.t[thin], 100 * stalled[thin], color=orange, lw=1.5, label="Stalled")
    axes[1].plot(real.t[thin], 100 * (1 - on[thin]), color=grey, lw=1.5, ls=(0, (4, 1.5)), label="Disconnected")
    axes[1].set_ylim(0, 104)
    axes[2].plot(real.t[thin], mean(total(real, "p"))[thin] / 1e9, color=blue, lw=1.5, label="Active (GW)")
    axes[2].plot(real.t[thin], mean(total(real, "q"))[thin] / 1e9, color=orange, lw=1.5, ls=(0, (4, 1.5)),
                 label="Reactive (Gvar)")
    axes[2].set_ylim(0, None)
    axes[2].set_xlabel("Time (s)")
    for ax, title, label in zip(
            axes, (f"Voltage at bus {BUS}", "Air conditioners in the whole grid", "Power of all composite loads"),
            ("Voltage (per unit)", "Share (%)", "Power")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0)
        ax.legend(frameon=False, loc="lower right", ncols=2, borderaxespad=0, bbox_to_anchor=(1, 1.0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    case = load_case()
    plain, real = simulate(case, None), simulate(case, qt.CMLD())
    for run, name in ((plain, "impedances"), (real, "composite loads")):
        t, volts = size(run, case)
        low = t[(volts < 0.9) & (t > FAULT)]
        after = np.interp([TRIP + 0.1, 1.0], t, volts)
        hz = [frequency(run, unit)[-1] for unit in units(case)]
        print(f"{name}: the voltage at bus {BUS} is {after[0]:.2f} per unit 0.1 s after the trip and {after[1]:.2f} at "
              f"1 s. It is below 0.9 for the last time at {low[-1]:.2f} s, and its largest value is "
              f"{volts[t > TRIP].max():.2f}. At the end the frequency is {np.mean(hz):.2f} Hz")
    power, reactive = mean(total(real, "p")) / 1e6, mean(total(real, "q")) / 1e6
    print(f"up to {100 * share(real, 'stalled').max():.0f} % of the air conditioners stall, and at the end "
          f"{100 * (1 - share(real, 'on')[-1]):.0f} % are disconnected")
    print(f"the {len(composite(real))} composite loads take {power[0]:.0f} MW and {reactive[0]:.0f} Mvar at the start, "
          f"up to {reactive[real.t > TRIP + 0.05].max():.0f} Mvar after the fault, and {power[-1]:.0f} MW at the end")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("pip install matplotlib to save the figure")
        return
    args.out.mkdir(exist_ok=True, parents=True)
    draw(plain, real, case).savefig(args.out / "composite_loads_ieee39.png", dpi=170, bbox_inches="tight")
    print(f"Saved {args.out / 'composite_loads_ieee39.png'}")


if __name__ == "__main__":
    main()
