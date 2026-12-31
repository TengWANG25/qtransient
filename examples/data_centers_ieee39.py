"""A fault in the IEEE 39-bus system that sends 1,500 MW of data centers to their batteries.

Run python examples/data_centers_ieee39.py from the checkout. It needs PYPOWER for the case
(pip install pypower) and takes about four minutes. If Matplotlib is installed, the results are also
saved as data_centers_ieee39.png. Use --out DIR to save them elsewhere.

The fault and the trip of the line from bus 16 to bus 17 are those of examples/ieee39_fault.py. In the
first run all loads are impedances. In the second one the loads at the buses 4, 16 and 20, together
1,509 MW, are data centers with the default data: the power supplies of the IT equipment change to
their batteries 20 ms after the voltage has fallen below 0.7 per unit, wait for 5 s when it is back and
then return along a ramp of 10 s. In the third run they do not return, as in data centers that only
switch back by hand.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import qtransient as qt
from ieee39_fault import FAULT, LINE, PHASES, frequency, load_case, relay, units
from qtransient import powerflow as pf

BUSES, NEAR, END, DT = (4, 16, 20), 16, 24.0, 100e-6
RUNS = {"Impedances": None, "Data centers that return": qt.DataCenter(),
        "Data centers that stay on backup": qt.DataCenter(lockout=1)}


def simulate(case, model, end=END):
    loads = model and {bus: model for bus in BUSES}
    net = pf.to_circuit(case, frequency_hz=60, machines="typical", loads=loads, breakers=[LINE], waves_from_s=DT)
    for phase in PHASES:  # on the line, behind the breaker at bus 16
        net.add_switch(f"fault {phase}", f"{LINE}.start.{phase}", "0", on_ohm=1e-3, closed=False)
    faults = [qt.SwitchEvent(FAULT, f"fault {phase}", True) for phase in PHASES]
    keep = [f"{NEAR}?", "generator *.rpm"] + ["data center *"] * (model is not None)
    return qt.simulate(net, DT, end, start="steady", events=faults, control=relay, keep=keep)


def mean(values):
    """Mean over the last cycle. Before the first sample everything was in steady state."""
    cycle = round(1 / 60 / DT)
    sums = np.cumsum(np.concatenate([np.full(cycle, values[:cycle].mean()), values]))
    return (sums[cycle:] - sums[:-cycle]) / cycle


def size(run, case):
    """RMS value over one cycle of the voltage at the bus next to the fault, in per unit."""
    volts = case.bus[case.bus[:, 0] == NEAR, 9].item() * 1e3
    return np.sqrt(mean(sum((run.v(f"{NEAR}{phase}") / volts) ** 2 for phase in PHASES)))


def total(run, signal):
    """Sum over the data centers in W."""
    return sum(run.signals[f"data center {bus}.{signal}"] for bus in BUSES)


def hertz(run, case):
    """Mean frequency of all generators."""
    return np.mean([frequency(run, unit) for unit in units(case)], axis=0)


def draw(runs, case):
    """Power of the data centers, frequency and voltage. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True,
                             gridspec_kw=dict(hspace=0.32, height_ratios=(1.15, 1.35, 1)))
    blue, orange, grey, dashed, thin = "#2068b2", "#c2570c", "#5c5c5c", (0, (4, 1.5)), slice(None, None, 20)
    t, back = next(iter(runs.values())).t[thin], runs["Data centers that return"]
    axes[0].plot(t, mean(total(back, "p"))[thin] / 1e9, color=blue, lw=1.5, label="From the grid")
    axes[0].plot(t, mean(total(back, "it.backup"))[thin] / 1e9, color=orange, lw=1.5, ls=dashed,
                 label="IT equipment on batteries")
    for (name, run), color, style in zip(runs.items(), (grey, blue, orange), (dashed, "-", "-")):
        axes[1].plot(t, hertz(run, case)[thin], color=color, lw=1.5, ls=style, label=name)
    for name, color, style in (("Impedances", grey, dashed), ("Data centers that return", blue, "-")):
        axes[2].plot(t, size(runs[name], case)[thin], color=color, lw=1.5, ls=style, label=name)
    axes[0].set_ylim(0, None)
    axes[2].set_ylim(0, 1.15)
    axes[2].set_xlabel("Time (s)")
    for ax, title, label in zip(axes, ("Three data centers that return", "Mean frequency of all generators",
                                       f"Voltage at bus {NEAR}"), ("Power (GW)", "Frequency (Hz)", "Voltage (per unit)")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="lower right", ncols=2, borderaxespad=0, bbox_to_anchor=(1, 1.0))
    axes[1].legend(loc="upper right", borderaxespad=0, bbox_to_anchor=(1, 1.02), facecolor="white", edgecolor="none",
                   framealpha=1)
    axes[2].legend(frameon=False, loc="lower right", ncols=2, borderaxespad=0.4)
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    case = load_case()
    runs = {name: simulate(case, model) for name, model in RUNS.items()}
    for name, run in runs.items():
        hz, t = hertz(run, case), run.t
        most = hz.argmax()
        print(f"{name}: the frequency reaches {hz[most]:.2f} Hz at {t[most]:.1f} s, its lowest value after that is "
              f"{hz[most:].min():.2f} Hz at {t[most + hz[most:].argmin()]:.1f} s, and at the end it is {hz[-1]:.2f} Hz")
    back = runs["Data centers that return"]
    power, backup = mean(total(back, "p")) / 1e6, mean(total(back, "it.backup")) / 1e6
    for t in (0.0, 1.0, 10.0, END):
        k = min(round(t / DT), len(power) - 1)
        print(f"at {t:4.1f} s the data centers take {power[k]:.0f} MW from the grid and "
              f"{max(backup[k], 0.0):.0f} MW from batteries")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("pip install matplotlib to save the figure")
        return
    args.out.mkdir(exist_ok=True, parents=True)
    draw(runs, case).savefig(args.out / "data_centers_ieee39.png", dpi=170, bbox_inches="tight")
    print(f"Saved {args.out / 'data_centers_ieee39.png'}")


if __name__ == "__main__":
    main()
