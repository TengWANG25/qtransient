"""Two areas oscillate against each other after a line between them trips.

Run python examples/two_area_system.py from the checkout. The simulation needs only NumPy
and SciPy and takes about 15 seconds. If Matplotlib is installed, the results are also saved as
two_area_system.png. Use --out DIR to save them elsewhere.

This is the two-area system of P. Kundur, Power System Stability and Control, example 12.6.
Each area has two generators of 900 MVA. Area 1 sends 400 MW to area 2 over 220 km. The run
begins at the operating point of the power flow, so nothing has to settle first. At 0.2 s the
breakers at both ends open one of the two circuits between buses 7 and 8.

The data are those of L. Lima, Report on the 2-area, 4-generator system, IEEE PES Task Force on
Benchmark Systems for Stability Controls, 2014, a copy of which is at https://cloudpss.github.io/docs/
under assets/files. The resistance of the stators comes from the book. Our choices are the exciters
and governors, which have the default values of the package, loads with a constant impedance, cores
without saturation, and the zero sequence of the lines. The points in the figure are the results of
ANDES, which calculates with phasors, see examples/compare_andes.py.
"""

from __future__ import annotations

import argparse
from math import pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

BASE, KV, W, PHASES = 100e6, 230e3, 2 * pi * 60, "abc"
OHM = KV ** 2 / BASE
R, X, B = 1e-4, 1e-3, 1.75e-3  # per unit per km
LINES = [(5, 6, 25, 1), (6, 7, 10, 1), (7, 8, 110, 2), (8, 9, 110, 2), (9, 10, 10, 1), (10, 11, 25, 1)]  # km, circuits
STEP_UP = {1: 5, 2: 6, 3: 11, 4: 10}  # bus of each generator, and the one behind its transformer
UNITS = {1: (700e6, 1.03, 6.5), 2: (700e6, 1.01, 6.5), 3: (719e6, 1.03, 6.175), 4: (700e6, 1.01, 6.175)}  # W, pu, s
SLACK = 3  # this generator gives what the others leave
LOADS = {7: (967e6, 100e6, 200e6), 9: (1767e6, 100e6, 350e6)}  # W, var, and var of the capacitors
MACHINE = dict(rated_va=900e6, rated_v=20e3, frequency_hz=60, poles=2, xd_pu=1.8, xq_pu=1.7, xd1_pu=0.3, xq1_pu=0.55,
               xd2_pu=0.25, xq2_pu=0.25, xl_pu=0.2, ra_pu=0.0025, td10_s=8.0, tq10_s=0.4, td20_s=0.03, tq20_s=0.05)
TRIPPED = "line 7-8 1"
TRIP, END, DT = 0.2, 5.0, 100e-6  # s
ANDES = Path(__file__).resolve().parents[1] / "benchmarks/two_area_andes.csv"


def power_flow() -> pf.PowerFlowResult:
    """The operating point, from Newton's method for phasors. Loads take constant powers here."""
    bus = []
    for k in range(1, 12):
        load = np.array(LOADS.get(k, (0, 0, 0))) / 1e6
        kind = 3 if k == SLACK else 2 if k in UNITS else 1
        bus.append([k, kind, load[0], load[1], 0, load[2], 1, 1, 0, 20 if k in UNITS else 230, 1, 1.1, 0.9])
    gen = [[k, p_w / 1e6, 0, 999, -999, v_pu, 900, 1, 999, 0] for k, (p_w, v_pu, _) in UNITS.items()]
    rows = [(a, c, R * km, X * km, B * km) for a, c, km, circuits in LINES for _ in range(circuits)]
    rows += [(a, c, 0, 0.15 / 9, 0) for a, c in STEP_UP.items()]
    branch = [[*row, 0, 0, 0, 0, 0, 1, -360, 360] for row in rows]
    parts = {key: np.array(value, dtype=float) for key, value in dict(bus=bus, gen=gen, branch=branch).items()}
    return pf.newton_power_flow(pf.from_ppc(dict(version="2", baseMVA=BASE / 1e6, **parts), "two areas"), tol=1e-10)


def ends(bus):
    return [f"{bus}{phase}" for phase in PHASES]


def add_line(net, name, start, end, km, waves):
    """A line with travelling waves, or a pi section."""
    if waves:
        net.add_line(name, start, end, length_km=km, r_ohm_per_km=(R * OHM, 10 * R * OHM),
                     l_h_per_km=(X * OHM / W, 3 * X * OHM / W), c_f_per_km=(B / OHM / W, 0.6 * B / OHM / W))
        return
    for phase, a, c in zip(PHASES, start, end):
        net.add_resistor(f"{name}.R{phase}", a, f"{name} {phase}", R * km * OHM)
        net.add_inductor(f"{name}.L{phase}", f"{name} {phase}", c, X * km * OHM / W)
        for side, node in (("start", a), ("end", c)):
            net.add_capacitor(f"{name}.C{phase} {side}", node, "0", B * km / 2 / OHM / W)


def build_circuit(waves=True, **controls) -> qt.Circuit:
    """All 11 buses with three phases. The breakers of the circuit that trips are closed.

    Without ``waves`` the long lines are pi sections, too. ``controls`` replace the exciters and governors.
    """
    volts = dict(zip(range(1, 12), power_flow().vm))
    controls = {"exciter": qt.SEXS(), "governor": qt.TGOV1(), **controls}
    net = qt.Circuit("two areas")
    for a, c, km, circuits in LINES:
        for k in range(circuits):
            name, start, end = f"line {a}-{c}" + f" {k + 1}" * (circuits > 1), ends(a), ends(c)
            if name == TRIPPED:
                for phase, near, far in zip(PHASES, start, end):
                    net.add_switch(f"near {phase}", near, f"near {phase}", on_ohm=1e-6)
                    net.add_switch(f"far {phase}", far, f"far {phase}", on_ohm=1e-6)
                start, end = ends("near "), ends("far ")
            add_line(net, name, start, end, km, waves and km > 50)  # waves need 88 us for 25 km, less than a step
    for bus, (p_w, q_var, shunt) in LOADS.items():
        ohm = (volts[bus] * KV) ** 2 / complex(p_w, -q_var)
        for phase in PHASES:
            node = f"{bus}{phase}"
            net.add_resistor(f"load {bus} R{phase}", node, f"load {node}", ohm.real)
            net.add_inductor(f"load {bus} L{phase}", f"load {node}", "0", ohm.imag / W)
            net.add_capacitor(f"shunt {bus} {phase}", node, "0", shunt / KV ** 2 / W)
    for unit, (p_w, v_pu, inertia_s) in UNITS.items():
        net.add_transformer(f"T{unit}", ends(STEP_UP[unit]), ends(unit), "YNd1", rated_va=900e6, hv_v=KV, lv_v=20e3,
                            frequency_hz=60, reactance_pu=0.15, magnetizing_pu=1e-7)
        net.add_synchronous_generator(f"G{unit}", ends(unit), **MACHINE, inertia_s=inertia_s, v_pu=v_pu,
                                      p_w=None if unit == SLACK else p_w, **controls)
    return net


def trip(now):
    """Tell every pole of both breakers to open at its next current zero."""
    if now.t >= TRIP:
        for phase in PHASES:
            now.trip(f"near {phase}")
            now.trip(f"far {phase}")


def simulate(end=END, dt=DT, control=trip):
    return qt.simulate(build_circuit(), dt, end, start="steady", control=control)


def tie_power(run):
    """Power that leaves bus 7 for bus 8 on both circuits, in W."""
    return sum(run.v(f"7{p}") * (run.i(f"near {p}") + run.i(f"line 7-8 2.start.{p}")) for p in PHASES)


def frequency(run, unit):
    return run.signals[f"G{unit}.rpm"] / 60


def draw(run):
    """Currents of the circuit that trips, power of the tie line and frequency. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), gridspec_kw=dict(hspace=0.5))
    t, blue, orange, grey = run.t, "#2068b2", "#c2570c", "#5c5c5c"
    early = t <= 0.25
    for phase, color in zip(PHASES, (blue, orange, "#8a8a8a")):
        axes[0].plot(1e3 * t[early], run.i(f"near {phase}")[early] / 1e3, color=color, lw=1.2, label=f"Phase {phase}")
    axes[0].legend(frameon=False, loc="upper right", ncols=3, borderaxespad=0, bbox_to_anchor=(1, 1.2))
    axes[0].set_xlabel("Time (ms)")
    cycle = round(1 / 60 / t[1])
    smooth = np.convolve(tie_power(run), np.ones(cycle) / cycle, "valid") / 1e6  # mean over a cycle
    axes[1].plot(t[cycle // 2:][:smooth.size], smooth, color=blue, lw=1.3, label="qtransient")
    for unit, color, style in ((1, blue, "-"), (2, blue, (0, (4, 2))), (3, orange, "-"), (4, orange, (0, (4, 2)))):
        axes[2].plot(t, frequency(run, unit), color=color, lw=1.2, ls=style, label=f"G{unit}")
    if ANDES.is_file():
        other = np.genfromtxt(ANDES, delimiter=",", names=True)
        axes[1].plot(other["t_s"], other["tie_mw"], "o", ms=2.6, mfc="none", mec="black", mew=0.7, label="ANDES")
        for unit in UNITS:
            axes[2].plot(other["t_s"], other[f"hz_{unit}"], "o", ms=2.2, mfc="none", mec="black", mew=0.5,
                         label="ANDES" if unit == 1 else None)
    axes[1].legend(frameon=False, loc="lower right", ncols=2, borderaxespad=0.2)
    axes[1].set_xlim(0, END)
    axes[2].legend(frameon=False, loc="upper right", ncols=5, borderaxespad=0, bbox_to_anchor=(1, 1.2))
    axes[2].set_xlabel("Time (s)")
    for ax, title, label in zip(
            axes, ("Current of the circuit that trips", "Power from bus 7 to bus 8", "Frequency of the generators"),
            ("Current (kA)", "Power (MW)", "Frequency (Hz)")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(label)
        ax.margins(x=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(1e3 * TRIP if ax is axes[0] else TRIP, color=grey, lw=0.8, ls=(0, (2, 2)), zorder=0.5)
    axes[0].annotate("Trip", (1e3 * TRIP, 1), (3, 0), xycoords=axes[0].get_xaxis_transform(), color=grey,
                     textcoords="offset points", va="top")
    fig.align_ylabels(axes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run = simulate()
    for unit in UNITS:
        p, q, v = (run.signals[f"G{unit}.{name}"][0] for name in "pqv")
        print(f"G{unit} starts with {p / 1e6:.1f} MW, {q / 1e6:.1f} Mvar and {v / 20e3:.3f} per unit")
    before = run.t < TRIP
    moved = max(np.ptp(run.signals[f"G{unit}.p"][before]) for unit in UNITS)
    print(f"until the trip the power of a generator changes by at most {moved:.0f} W")
    last = max(event.time_s for event in run.events)
    print(f"the last pole opens {1e3 * (last - TRIP):.1f} ms after the trip")
    try:
        fig = draw(run)
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "two_area_system.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
