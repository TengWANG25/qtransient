"""Check that the circuits from power flow cases behave as the data of the cases say.

Run python examples/validate_case_to_circuit.py --out benchmark-run from the checkout. It needs
PYPOWER for the cases of the IEEE networks. There are three checks:

* Voltages of all buses at t = 0 against the power flow, for seven networks with 9 to 300 buses.
  The generators are voltage sources, machines, or machines and inverters in turn.
* Fault currents at all 39 buses of the New England system against symmetrical components. This
  script calculates them from the arrays of the case and shares no code with the conversion. So
  they check the data of both sequences and the connections of the transformers.
* How far the voltages and the frequency move within half a second, without any disturbance.

docs/case_to_circuit.md explains the results.
"""
from __future__ import annotations

import argparse
import csv
from math import pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
W, PHASES, TURN = 2 * pi * 60, "abc", np.exp(2j * pi / 3)
BUSES = (9, 14, 30, 39, 57, 118, 300)


def ieee(number):
    from pypower import api

    return pf.from_ppc(getattr(api, f"case{number}")(), f"IEEE {number}-bus")


def options(case):
    """The cases with 14 and 57 buses have no base voltages."""
    return dict(frequency_hz=60, base_kv=None if case.bus[:, 9].all() else 138.0)


def kinds(case):
    """Options for each kind of generators. Together with inverters, every second one is an inverter."""
    others = case.gen[~np.isin(case.gen[:, 0], case.bus[case.bus[:, 1] == 3, 0]), 0]  # not at the reference bus
    machines, half = dict(machines="typical"), dict(machines="typical", inverters=others[::2])
    return {"voltage sources": {},
            "generators": machines, "generators, pi sections": {**machines, "waves_from_s": None},
            "generators and inverters": half, "generators and inverters, pi sections": {**half, "waves_from_s": None}}


def turned(run, bus, volts, sample=0):
    """Voltage of a bus as a phasor in per unit, whose angle counts from a sine."""
    a, b, c = (run.v(f"{bus}{phase}")[sample] for phase in PHASES)
    return 2j / 3 * (a + b * TURN + c / TURN) / (volts * sqrt(2 / 3))


def flow_rows(numbers=BUSES, steps=STEPS):
    """Largest differences of all bus voltages at t = 0 from those of the power flow."""
    for number in numbers:
        case = ieee(number)
        flow = pf.newton_power_flow(case, tol=1e-11)
        exact = flow.vm * np.exp(1j * np.radians(flow.va))
        for kind, choice in kinds(case).items():
            net = pf.to_circuit(case, flow=flow, **{**options(case), **choice})
            for dt in steps:
                run = qt.simulate(net, dt, dt, start="steady")
                found = [turned(run, int(row[0]), 1e3 * (row[9] or 138.0)) for row in case.bus]
                ratio = np.array(found) / exact
                for quantity, unit, value in (("voltage", "per unit", np.abs(np.abs(ratio) - 1).max()),
                                              ("angle", "degrees", np.abs(np.degrees(np.angle(ratio))).max())):
                    yield dict(case=f"{case.name}, {kind}", reference="power flow", quantity=quantity, unit=unit,
                               dt_s=dt, max_error=value, peak=1.0 if quantity == "voltage" else np.ptp(flow.va))


# ------------------------------------------------------------------ against symmetrical components
SOURCE = 0.01 + 0.25j  # per unit of the rating
ZERO = 3.0, 3.0, 0.6  # R, L and C of a line in the zero sequence, over those in the positive sequence


def section(z, y):
    """Series impedance and admittance at each end of a line, from its totals. Its data are spread evenly."""
    turn, surge = np.sqrt(z * y), np.sqrt(z / y)
    return surge * np.sinh(turn), np.tanh(turn / 2) / surge


def sequences(case, v, delta):
    """Admittance matrices of the positive and the zero sequence in per unit, at the voltages ``v``.

    The transformers of the generators have a delta winding on their side if ``delta`` is true.
    """
    place, n = {int(bus): k for k, bus in enumerate(case.bus[:, 0])}, case.n_bus
    one, zero = np.zeros((n, n), complex), np.zeros((n, n), complex)

    def stamp(matrix, f, t, z, y, ratio=1.0):
        matrix[f, f] += (1 / z + y) / ratio ** 2
        matrix[t, t] += 1 / z + y
        matrix[f, t] -= 1 / z / ratio
        matrix[t, f] -= 1 / z / ratio

    plants = set(case.gen[:, 0])
    for f, t, r, x, b, *_, ratio in case.branch[:, :9]:
        ends, z = (place[f], place[t]), complex(r, x)
        stamp(one, *ends, z, 0.5j * b, ratio or 1.0)
        if not ratio:  # find the line that has these data at 60 Hz, then change them
            half = np.arcsinh(np.sqrt(z * 1j * b) / 2)
            surge = z / np.sinh(2 * half)
            total, shunt = 2 * half * surge, 2 * half / surge
            stamp(zero, *ends, *section(complex(ZERO[0] * total.real, ZERO[1] * total.imag), ZERO[2] * shunt))
        elif delta and t in plants:
            zero[ends[0], ends[0]] += 1 / z / ratio ** 2  # the delta winding is a short circuit for it
        else:
            stamp(zero, *ends, z, 0, ratio)
    given = v * (one @ v).conj() + (case.bus[:, 2] + 1j * case.bus[:, 3]) / case.base_mva  # by the generators
    loads = (case.bus[:, 2] - 1j * case.bus[:, 3]) / np.abs(v) ** 2 + case.bus[:, 4] + 1j * case.bus[:, 5]
    for matrix in (one, zero):
        matrix[np.diag_indices(n)] += loads / case.base_mva
        for bus, *_, base, _, most in case.gen[:, [0, 6, 7, 8]]:
            rated = max(base, most, case.base_mva * abs(given[place[bus]]))
            matrix[place[bus], place[bus]] += rated / case.base_mva / SOURCE
    return one, zero


def short_circuits(steps=STEPS, buses=None):
    """Largest relative differences of the fault currents at all buses, in steady state with the fault.

    With each step all lines on which a wave needs at least this time have travelling waves.
    """
    case = ieee(39)
    flow = pf.newton_power_flow(case, tol=1e-11)
    v = flow.vm * np.exp(1j * np.radians(flow.va))
    volts = 1e3 * case.bus[:, 9]
    plants = {f"transformer {f:.0f}-{t:.0f}": "YNd1" for f, t, ratio in case.branch[:, [0, 1, 8]]
              if ratio and t in case.gen[:, 0]}
    for name, groups in (("YNyn0", {}), ("YNd1", plants)):
        one, zero = (np.diag(np.linalg.inv(matrix)) for matrix in sequences(case, v, bool(groups)))
        exact = {"abc": np.abs(v / one), "a": np.abs(3 * v / (2 * one + zero))}
        exact = {phases: values * case.base_mva * 1e6 / volts / sqrt(3) for phases, values in exact.items()}
        for dt in steps:
            for phases, kind in (("abc", "three phases"), ("a", "one phase")):
                net = pf.to_circuit(case, frequency_hz=60, groups=groups, source_z_pu=SOURCE, flow=flow,
                                    waves_from_s=dt, zero_sequence=ZERO)
                worst = 0.0, 0.0
                for k in range(case.n_bus) if buses is None else buses:
                    faulty = pf.to_circuit(case, frequency_hz=60, groups=groups, source_z_pu=SOURCE, flow=flow,
                                           waves_from_s=dt, zero_sequence=ZERO) if k else net
                    for phase in phases:
                        faulty.add_switch(f"fault {phase}", f"{case.bus[k, 0]:.0f}{phase}", "0", on_ohm=1e-6)
                    run = qt.simulate(faulty, dt, 1e-3, start="steady")
                    waves = np.column_stack([np.cos(W * run.t), np.sin(W * run.t)])
                    size = np.hypot(*np.linalg.lstsq(waves, run.i("fault a"), rcond=None)[0]) / sqrt(2)
                    worst = max(worst, (abs(size / exact[phases][k] - 1), exact[phases][k]))
                yield dict(case=f"IEEE 39-bus, {name}, fault of {kind}", reference="symmetrical components",
                           quantity="fault current", unit="A", dt_s=dt, max_error=worst[0] * worst[1], peak=worst[1])


# ---------------------------------------------------------------------------- without a disturbance
def still_rows(numbers=(9, 14, 39), dt=50e-6, end=0.5):
    """How far the voltages and the frequencies move from their first values."""
    for number in numbers:
        case = ieee(number)
        run = qt.simulate(pf.to_circuit(case, machines="typical", **options(case)), dt, end, start="steady")
        volts = [abs(turned(run, int(row[0]), 1e3 * (row[9] or 138.0), slice(None))) for row in case.bus]
        speeds = [run.signals[f"generator {bus:.0f}.rpm"] / 60 for bus in case.gen[:, 0]]
        for quantity, unit, values in (("voltage", "per unit", volts), ("frequency", "Hz", speeds)):
            values = np.array(values)
            yield dict(case=f"{case.name}, generators", reference="first sample", quantity=quantity, unit=unit,
                       dt_s=dt, max_error=np.abs(values - values[:, [0]]).max(), peak=values.max())


def study():
    """All rows. Raise an error if a result does not approach its reference."""
    flows, faults = list(flow_rows()), list(short_circuits())
    for row in (*flows, *faults):
        close = "pi sections" in row["case"]  # lines with travelling waves have a tiny conductance in addition
        limit = {"voltage": 2e-6 if close else 1e-4, "angle": 1e-3 if close else 0.5,
                 "fault current": 1e-5 * row["peak"]}[row["quantity"]]
        if row["dt_s"] == min(STEPS) and row["max_error"] > limit:
            raise ArithmeticError(f"{row['case']}: the {row['quantity']} is wrong by {row['max_error']:.3g} "
                                  f"{row['unit']}")
    return [*flows, *faults, *still_rows()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = study()
    with (args.out / "case_to_circuit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:51s} {r['reference']:22s} {r['quantity']:14s} dt {r['dt_s'] * 1e6:3g} us  "
              f"{r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")


if __name__ == "__main__":
    main()
