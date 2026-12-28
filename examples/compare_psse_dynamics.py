"""Compare runs with dynamic data from PSS/E files with results of PSS/E itself.

PowerSimulationsDynamics.jl, a simulator of NREL, keeps RAW and DYR files of small systems together
with what PSS/E calculated from them. This script reads those files, runs the same events and
compares the curves, which takes about 15 minutes:

    git clone https://github.com/NREL-Sienna/PowerSimulationsDynamics.jl
    python examples/compare_psse_dynamics.py PowerSimulationsDynamics.jl --out benchmark-run

PSS/E calculates with phasors. It leaves out the transients of the stator and the lines, and what a
speed other than the rated one does to voltages and reactances. To tell this apart from errors of
the models, the script also puts the same data and controls into a phasor simulation of its own that
makes these simplifications. docs/psse.md shows the results.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import qtransient as qt
from qtransient import powerflow as pf

HERE = Path(__file__).resolve().parent
FILES = "test/benchmarks/psse"
END, DT, TRIP = 20.0, 100e-6, 1.0
W = 2 * math.pi * 60
AROUND = 0.02  # PSS/E gives two values at the instant of an event, so samples this close (s) do not count


@dataclass
class Case:
    """Files of one system, the line that trips, and what the columns of the results of PSS/E are."""

    folder: str
    raw: str
    dyr: str
    results: str
    columns: dict  # number of a column -> (quantity, bus)
    line: tuple = (101, 102)
    lost: tuple = None  # instead of the line: bus and ID of a generator that trips
    machine: tuple = (102, "1")


ANGLE, SPEED, EFD = ("rotor angle", 102), ("speed", 102), ("field voltage", 102)
VOLTS = "voltage", 102
RAW = "ThreeBusMulti.raw"
CASES = {
    "GENROU": Case("GENROU", RAW, "ThreeBus_GENROU.dyr", "TEST_GENROU.csv", {1: ANGLE}),
    "GENROU without saturation": Case("GENROU", RAW, "ThreeBus_GENROU_NO_SAT.dyr", "TEST_GENROU_NO_SAT.csv",
                                      {1: ANGLE}),
    "GENROU, much saturation": Case("GENROU", RAW, "ThreeBus_GENROU_HIGH_SAT.dyr", "TEST_GENROU_HIGH_SAT.csv",
                                    {1: ANGLE}),
    "GENROE": Case("GENROE", RAW, "ThreeBus_GENROE.dyr", "TEST_GENROE.csv", {1: ANGLE}),
    "GENROE, much saturation": Case("GENROE", RAW, "ThreeBus_GENROE_HIGH_SAT.dyr", "TEST_GENROE_HIGH_SAT.csv",
                                    {1: ANGLE}),
    "GENSAL": Case("GENSAL", RAW, "ThreeBus_GENSAL.dyr", "TEST_GENSAL.csv", {1: ANGLE}),
    "GENSAE": Case("GENSAE", RAW, "ThreeBus_GENSAE.dyr", "TEST_GENSAE.csv", {1: ANGLE}),
    "GENROU, SEXS": Case("SEXS", RAW, "ThreeBus_SEXS.dyr", "SEXS_RESULTS.csv", {1: VOLTS, 6: EFD}),
    "GENROU, ESAC1A": Case("AC1A", RAW, "ThreeBus_ESAC1A_SAT.dyr", "TEST_ESAC1A_SAT.csv", {1: ANGLE, 2: VOLTS}),
    "GENSAL, EXST1, HYGOV": Case("EXST1", "TVC_System_32.raw", "TVC_System.dyr", "results_PSSe.csv",
                                 {2: ("voltage", 2), 5: ("speed", 2), 6: ("field voltage", 2)}, (1, 4),
                                 machine=(2, "1")),
    "GENROU, ESAC1A, TGOV1": Case("TGOV1", RAW, "ThreeBus_TGOV1.dyr", "TEST_TGOV1.csv", {1: ANGLE, 2: EFD}),
    "GENROU, ESAC1A, GAST": Case("GAST", RAW, "ThreeBus_GAST.dyr", "GAST_TEST.csv", {1: ANGLE, 2: EFD}),
    "GENROU, SEXS, HYGOV": Case("HYGOV", RAW, "ThreeBus_HYGOV.dyr", "HYGOV_RESULTS.csv",
                                {1: VOLTS, 2: ANGLE, 3: SPEED}),
    "GENROU, SEXS, IEEEST": Case("IEEEST", RAW, "ThreeBus_IEEEST_with_filter.dyr", "IEEEST_SEXS_RESULTS_FILT.csv",
                                 {1: EFD, 2: VOLTS}),
    "nine generators at two buses": Case("MultiGen", "FourBusMulti.raw", "FourBus_multigen.dyr", "gen_trip_results.csv",
                                         {9: ("speed", 102), 48: ("voltage", 102), 52: ("voltage", 104)},
                                         lost=(102, "SW"), machine=(102, "EG")),
}
UNITS = {"rotor angle": "degree", "speed": "per unit", "field voltage": "per unit", "voltage": "per unit"}


def read(case, root):
    """The power flow case, the dynamic data, and the times and columns of PSS/E."""
    folder = root / FILES / case.folder
    table = np.genfromtxt(folder / case.results, delimiter=",")
    times = np.round(table[:, 0], 4)
    keep = np.r_[True, np.diff(times) > 1e-6] & (times <= END)
    return (pf.load_psse_raw(folder / case.raw), pf.load_psse_dyr(folder / case.dyr), times[keep],
            {key: table[keep, k] for k, key in case.columns.items()})


# ---------------------------------------------------------------------------------- the package
def simulate(case, grid, dynamics, times, dt=DT):
    """The quantities of a case from a run of the package."""
    line = "line {}-{}".format(*case.line)
    if (grid.branch[:, :2] == case.line).all(axis=1).sum() > 1:
        line += " 1"
    net = pf.to_circuit(grid, dynamics=dynamics, breakers=() if case.lost else [line])
    units = [(bus, name.strip()) for bus, name in grid.units()]

    def name(unit):
        same = [other for other in units if other[0] == unit[0]]
        return f"generator {unit[0]}" + (f" {same.index(unit) + 1}" if len(same) > 1 else "")

    def event(now):
        if now.t < TRIP - dt / 2:
            return
        if case.lost:
            for power in "pq":
                now.set(f"{name(case.lost)}.{power}", 0.0)
        else:
            for end in ("start", "end"):
                for phase in "abc":
                    now.trip(f"breaker {line}.{end}.{phase}")

    run, kv, found = qt.simulate(net, dt, times[-1], start="steady", control=event), dict(grid.bus[:, [0, 9]]), {}
    own = {"rotor angle": lambda: run.signals[f"{name(case.machine)}.delta"],
           "speed": lambda: run.signals[f"{name(case.machine)}.rpm"] / 3600 - 1,
           "field voltage": lambda: run.signals[f"{name(case.machine)}.efd"]}
    for quantity, bus in case.columns.values():
        if quantity == "voltage":
            a, b, c = (run.v(f"{bus}{phase}") for phase in "abc")
            curve = np.abs((2 * a - b - c) / 3 + 1j * (b - c) / math.sqrt(3)) / (kv[bus] * 1e3 * math.sqrt(2 / 3))
        else:
            curve = own[quantity]()
        found[quantity, bus] = np.interp(times, run.t, curve)
    return found


# ------------------------------------------------------- the same controls in a phasor simulation
class Machine:
    """A generator in the usual form of GENROU and GENSAL, without the transients of the stator."""

    def __init__(self, data, z):
        self.data, self.z = data, complex(z.real, data["xd2_pu"])
        self.exciter, self.governor, self.stabilizer = (
            data.get(kind) for kind in ("exciter", "governor", "stabilizer"))
        self.kind, self.round = data["saturation"], "xq1_pu" in data
        s10, s12 = data["s10"], data["s12"]
        self.bend = lambda u: 0.0
        if s10 > 0 and s12 > 0:
            if self.kind in ("GENROE", "GENSAE"):
                self.bend = lambda u: s10 * u ** (math.log(s12 / s10) / math.log(1.2))
            else:
                start = 1.2 - 0.2 / (1 - math.sqrt(s10 / (1.2 * s12)))
                self.bend = lambda u: s12 * 1.2 / (1.2 - start) ** 2 * max(u - start, 0.0) ** 2 / u
        self.share = (data["xq_pu"] - data["xl_pu"]) / (data["xd_pu"] - data["xl_pu"])
        self.count = 6 + sum(len(c._states) for c in (self.exciter, self.governor, self.stabilizer) if c)

    def fluxes(self, y):
        d, (_, _, e_q, psi_1, e_d, psi_2) = self.data, y[:6]
        xl, x1, x2 = d["xl_pu"], d["xd1_pu"], d["xd2_pu"]
        across = d["xq1_pu"] if self.round else x2
        psi_q = (e_d * (x2 - xl) + psi_2 * (across - x2)) / (across - xl)
        return (e_q * (x2 - xl) + psi_1 * (x1 - x2)) / (x1 - xl), psi_q

    def behind(self, y):
        """Voltage behind the subtransient reactance."""
        psi_d, psi_q = self.fluxes(y)
        return complex(psi_d, -psi_q) * np.exp(1j * y[0])

    def start(self, v, s):
        """States with which it delivers the power s at the voltage v."""
        d, i = self.data, (s / v).conjugate()
        inside = v + self.z * i
        both = 0.0 if self.kind == "GENSAL" else self.bend(abs(inside))
        xq = d["xd2_pu"] + (d["xq_pu"] - d["xd2_pu"]) / (1 + self.share * both)
        delta = np.angle(v + complex(self.z.real, xq) * i)
        i, inside = i * np.exp(-1j * delta), inside * np.exp(-1j * delta)
        i_d, i_q, psi_d, psi_q = -i.imag, i.real, inside.real, -inside.imag
        e_q = psi_d + (d["xd1_pu"] - d["xd2_pu"]) * i_d
        across = d["xq1_pu"] if self.round else d["xd2_pu"]
        e_d = psi_q - (across - d["xd2_pu"]) * i_q
        y = [delta, 0.0, e_q, e_q - (d["xd1_pu"] - d["xl_pu"]) * i_d, e_d, e_d + (across - d["xl_pu"]) * i_q]
        self.efd = (e_q * (1 + self.bend(e_q)) + (d["xd_pu"] - d["xd1_pu"]) * i_d if self.kind == "GENSAL"
                    else psi_d * (1 + both) + (d["xd_pu"] - d["xd2_pu"]) * i_d)
        self.pm = s.real + self.z.real * abs(i) ** 2
        if self.exciter:
            self.aim, own = self.exciter._at_rest(abs(v), self.efd)
            y += own
        if self.governor:
            self.wanted, own = self.governor._at_rest(0.0, self.pm)
            y += own
        return y + (self.stabilizer._at_rest(self.hears(0.0, v, s.real, self.pm)) if self.stabilizer else [])

    def hears(self, faster, v, power, pm):
        """Input of the stabilizer."""
        return {"speed": faster, "power": power, "accelerating power": pm - power,
                "voltage": abs(v)}[self.stabilizer.signal]

    def slopes(self, y, v):
        """Derivatives of the states, and the field voltage."""
        d, (delta, faster, e_q, psi_1, e_d, psi_2) = self.data, y[:6]
        (psi_d, psi_q), i = self.fluxes(y), (self.behind(y) - v) / self.z * np.exp(-1j * delta)
        i_d, i_q, volts = -i.imag, i.real, abs(v)
        xl, xd, x1, x2 = (d[key] for key in ("xl_pu", "xd_pu", "xd1_pu", "xd2_pu"))
        both = 0.0 if self.kind == "GENSAL" else self.bend(math.hypot(psi_d, psi_q))
        lost = self.bend(e_q) * e_q if self.kind == "GENSAL" else both * psi_d
        damper = e_q - psi_1 - (x1 - xl) * i_d
        ifd = e_q + (xd - x1) * i_d + (x1 - x2) * (xd - x1) / (x1 - xl) ** 2 * damper + lost
        places, k = {}, 6
        for control in (self.exciter, self.governor, self.stabilizer):
            if control:
                places[id(control)], k = y[k:k + len(control._states)], k + len(control._states)
        pm = self.governor._power(faster, places[id(self.governor)]) if self.governor else self.pm
        efd = self.exciter._field(volts, ifd, places[id(self.exciter)]) if self.exciter else self.efd
        torque = psi_d * i_q + psi_q * i_d
        out = [W * faster, ((pm - d["damping_pu"] * faster) / (1 + faster) - torque) / (2 * d["inertia_s"]),
               (efd - ifd) / d["td10_s"], damper / d["td20_s"]]
        if self.round:
            xq1 = d["xq1_pu"]
            other = e_d - psi_2 + (xq1 - xl) * i_q
            out += [(-e_d + (d["xq_pu"] - xq1) * i_q - self.share * both * psi_q
                     - (xq1 - x2) * (d["xq_pu"] - xq1) / (xq1 - xl) ** 2 * other) / d["tq10_s"], other / d["tq20_s"]]
        else:
            out += [(-psi_q + (d["xq_pu"] - x2) * i_q - self.share * both * psi_q) / d["tq20_s"], 0.0]
        more = 0.0
        if self.stabilizer:
            own, power = places[id(self.stabilizer)], (v * np.exp(-1j * delta) * i.conjugate()).real
            heard = self.hears(faster, v, power, pm)
            more, last = self.stabilizer._signal(heard, volts, own), self.stabilizer._drives(heard, own)
        for control, drives, limits in (
                (self.exciter, lambda c, x: c._drives(self.aim + more, volts, ifd, x), lambda c: c._limits_at(volts)),
                (self.governor, lambda c, x: c._drives(self.wanted, faster, x), lambda c: c._limits)):
            if control:
                x, (low, high), k = places[id(control)], limits(control), control._limited
                slopes = control._slopes(drives(control, x), 0)
                if k is not None:  # it comes to rest just behind its limit, without a jump
                    beyond = x[k] - high if slopes[k] > 0 else low - x[k]
                    slopes[k] *= min(max(1 - beyond / 1e-4, 0.0), 1.0)
                out += slopes
        return out + (self.stabilizer._slopes(last, 0) if self.stabilizer else []), efd


def phasors(case, grid, dynamics, times):
    """The quantities of a case from a phasor simulation. Inverters keep their power, loads are impedances."""
    flow = pf.newton_power_flow(grid)
    v, base = flow.vm * np.exp(1j * np.radians(flow.va)), grid.base_mva
    place = {int(bus): k for k, bus in enumerate(grid.bus[:, 0])}
    loads = (grid.bus[:, 2] - 1j * grid.bus[:, 3]) / base / np.abs(v) ** 2
    matrix = pf.make_ybus(grid).toarray() + np.diag(loads)
    given = v * (matrix @ v).conj() * base
    machines, steady, inverters, y = [], np.zeros(len(v), complex), [], []
    units = [(bus, name.strip().upper()) for bus, name in grid.units()]
    for k in range(len(v)):
        rows = [row for row, unit in enumerate(units) if place[unit[0]] == k]
        s = grid.gen[rows, 1] + 1j * grid.gen[rows, 2]
        for row, power in zip(rows, s + (given[k] - s.sum()) * (np.arange(len(rows)) == 0)):
            unit, mva, z = units[row], grid.gen[row, 6], grid.gen_z_pu[row]
            if unit in dynamics.machines:
                machine = Machine(dynamics.machines[unit], z)
                machines.append((unit, machine, k, mva / base, len(y)))
                y += machine.start(v[k], power / mva)
                matrix[k, k] += mva / base / machine.z
            elif unit in dynamics.sources:
                steady[k] += v[k] * mva / base / z + (power / base / v[k]).conjugate()
                matrix[k, k] += mva / base / z
            else:
                inverters.append((unit, k, power / base))
    after, left = matrix, [own for own in inverters if own[0] != case.lost]
    if not case.lost:  # the admittance matrix without the line
        gone = np.flatnonzero((grid.branch[:, :2] == case.line).all(axis=1))[0]
        less = pf.Case(grid.name, base, grid.bus, grid.gen, np.delete(grid.branch, gone, 0))
        after = matrix + (pf.make_ybus(less) - pf.make_ybus(grid)).toarray()

    def voltages(y, inverse, inverters):
        amps = steady.copy()
        for _, machine, k, share, first in machines:
            amps[k] += machine.behind(y[first:]) * share / machine.z
        volts = inverse @ amps
        for _ in range(100 if inverters else 0):
            more = amps.copy()
            for _, k, power in inverters:
                more[k] += (power / volts[k]).conjugate()
            volts, before = inverse @ more, volts
            if np.abs(volts - before).max() < 1e-12:
                break
        return volts

    found = {key: [] for key in case.columns.values()}
    own = next(m for m in machines if m[0] == case.machine)
    first = own[4]
    for begin, end, matrix, inverters in ((0.0, TRIP, matrix, inverters), (TRIP, times[-1], after, left)):
        inverse = np.linalg.inv(matrix)

        def slopes(t, y):
            volts, out = voltages(y, inverse, inverters), []
            for _, machine, k, _, at in machines:
                out += machine.slopes(y[at:at + machine.count], volts[k])[0]
            return out

        inside = times[(times >= begin) & ((times < end) | (end == times[-1]))]
        s = solve_ivp(slopes, (begin, end), y, method="LSODA", rtol=1e-8, atol=1e-8, max_step=0.05, dense_output=True)
        y = s.y[:, -1]
        for t in inside:
            now = s.sol(t)
            volts = voltages(now, inverse, inverters)
            for quantity, bus in found:
                value = {"rotor angle": math.degrees(now[first]), "speed": now[first + 1],
                         "voltage": abs(volts[place[bus]])}.get(quantity)
                if value is None:
                    value = own[1].slopes(now[first:first + own[1].count], volts[own[2]])[1]
                found[quantity, bus].append(value)
    return {key: np.array(values) for key, values in found.items()}


# ---------------------------------------------------------------------------------- the comparison
def study(root, names=None, dt=DT):
    """Rows of the table, and the curves of every case."""
    table, curves = [], {}
    for name in names or CASES:
        case = CASES[name]
        grid, dynamics, times, theirs = read(case, root)
        ours, simple = simulate(case, grid, dynamics, times, dt), phasors(case, grid, dynamics, times)
        curves[name] = times, theirs, ours, simple
        counts = np.abs(times - TRIP) > AROUND
        for (quantity, bus), curve in theirs.items():
            errors = [float(np.abs(found[quantity, bus] - curve)[counts].max()) for found in (ours, simple)]
            table.append(dict(case=name, files=f"{case.folder}/{case.dyr}", quantity=f"{quantity} at bus {bus}",
                              unit=UNITS[quantity], swing=float(np.ptp(curve)), difference=errors[0],
                              phasor_difference=errors[1]))
            print("{case:30s} {quantity:24s} swing {swing:9.4g}, difference {difference:9.3g}, in a phasor simulation "
                  "{phasor_difference:9.3g} {unit}".format(**table[-1]), flush=True)
    return table, curves


def draw(curves):
    """Four of the cases. Return the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.8), gridspec_kw=dict(hspace=0.48, wspace=0.24))
    blue, orange, green, grey = "#2068b2", "#c2570c", "#2f7d4f", "#5c5c5c"

    def show(ax, name, key, color, label=None, scale=1.0, end=10.0, step=0.25):
        times, theirs, ours, _ = curves[name]
        shown, at = times <= end, np.searchsorted(times, np.arange(0, end, step))
        ax.plot(times[shown], scale * ours[key][shown], color=color, lw=1.5, label=label)
        ax.plot(times[at], scale * theirs[key][at], "o", ms=3.4, mfc="white", mec=color, mew=0.9)

    angle, efd = ("rotor angle", 102), ("field voltage", 2)
    for name, color, text in (("GENROU without saturation", blue, "no saturation"),
                              ("GENROU", orange, "S(1.0) = 0.1, S(1.2) = 0.8"),
                              ("GENROU, much saturation", green, "S(1.0) = 0.5, S(1.2) = 1.3")):
        show(axes[0, 0], name, angle, color)
        axes[0, 0].annotate(text, (10, curves[name][2][angle][curves[name][0] <= 10][-1]), (0, 6), color=color,
                            textcoords="offset points", ha="right", va="bottom", fontsize=8.5)
    axes[0, 0].set(title="Rotor angle, GENROU", ylabel="Angle (degrees)", ylim=(45, 66))
    show(axes[0, 1], "GENSAL, EXST1, HYGOV", efd, blue, end=5.0, step=0.1)
    axes[0, 1].set(title="Field voltage, GENSAL with EXST1", ylabel="Voltage (per unit)")
    show(axes[1, 0], "GENROU, SEXS, HYGOV", ("speed", 102), blue, scale=60e3)
    axes[1, 0].set(title="Frequency, GENROU with HYGOV", ylabel="Deviation (mHz)")
    name = "nine generators at two buses"
    show(axes[1, 1], name, ("speed", 102), blue, scale=60.0, end=20.0, step=0.5)
    axes[1, 1].plot(curves[name][0], 60 * curves[name][3]["speed", 102], color=orange, lw=1.2, ls=(0, (4, 2)))
    axes[1, 1].annotate("Dashed: the same data\nin a phasor simulation", (20, -0.6), color=orange, ha="right",
                        fontsize=8.5)
    axes[1, 1].set(title="Frequency, nine generators lose 664 MW", ylabel="Deviation (Hz)")
    for ax in axes.flat:
        ax.set_title(ax.get_title(), loc="left", fontsize=9)
        ax.set_title("")
        ax.set_xlabel("Time (s)")
        ax.margins(x=0.02)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.0, "Lines: qtransient with a step of 100 µs. Circles: PSS/E", ha="center", fontsize=9, color=grey)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clone", type=Path, help="folder with a clone of PowerSimulationsDynamics.jl")
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    if not (args.clone / FILES).is_dir():
        sys.exit(f"{args.clone} has no folder {FILES}. Give the folder of a clone of PowerSimulationsDynamics.jl")
    args.out.mkdir(exist_ok=True, parents=True)
    table, curves = study(args.clone)
    with (args.out / "psse_dynamics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in row.items()} for row in table)
    draw(curves).savefig(args.out / "psse_dynamics.png", dpi=200, bbox_inches="tight")
    print(f"Saved {args.out / 'psse_dynamics.csv'} and {args.out / 'psse_dynamics.png'}")


if __name__ == "__main__":
    main()
