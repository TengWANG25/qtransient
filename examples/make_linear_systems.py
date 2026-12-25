"""Take the linear systems of qtransient.linear_systems out of EMT and power flow runs.

Run python examples/make_linear_systems.py --out DIR from the checkout. It needs PYPOWER
for the data of the networks and writes one JSON file per system. Without --out it
writes to src/qtransient/data, where the published files are. docs/linear_systems.md
explains the choices.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import qtransient as qt
from line_energization import build_circuit as two_sections
from qtransient import powerflow as pf

ROOT = Path(__file__).resolve().parents[1]
VOLTAGE_ERROR = 1e-3  # of the peak voltage of the sources, for every node and time step of an EMT run
MISMATCH_MW = 0.1  # for every bus of a power flow


class Recorder(qt.LUSolver):
    """Sparse LU that keeps every system it solves."""

    def __init__(self):
        super().__init__()
        self.solved = []

    def prepare(self, A):
        self.A = sp.csr_matrix(A)
        super().prepare(A)

    def solve(self, b):
        x = super().solve(b)
        self.solved.append((self.A, np.array(b), np.array(x)))
        return x


def rlc():
    net = qt.Circuit("series RLC")
    net.add_voltage_source("V", "s", "0", qt.step(1.0))
    net.add_resistor("R", "s", "a", 1.0)
    net.add_inductor("L", "a", "b", 1e-3)
    net.add_capacitor("C", "b", "0", 100e-6)
    return net


def line_230kv(peak):
    """One phase of the 100 km line on the front page, in ten sections, with an open end."""
    net = qt.Circuit("230 kV line")
    net.add_voltage_source("V", "s", "0", qt.sine(peak, 60, 90), r_series=3.8)
    net.add_inductor("Ls", "s", "n0", 0.1)
    for k in range(10):
        net.add_resistor(f"R{k}", f"n{k}", f"m{k}", 0.5)
        net.add_inductor(f"L{k}", f"m{k}", f"n{k + 1}", 12.945e-3)
        net.add_capacitor(f"C{k}s", f"n{k}", "0", 89e-9 / 2)
        net.add_capacitor(f"C{k}r", f"n{k + 1}", "0", 89e-9 / 2)
    return net


def network(ppc):
    """One phase of a power flow case as an EMT model, and the voltages that it settles to.

    Every branch is a pi section with its transformer tap at 1. Buses with a generator
    hold the voltage of the power flow. The loads are constant impedances. All
    quantities refer to the rated voltage of the first bus.
    """
    ppc = {**ppc, "bus": ppc["bus"].copy(), "branch": ppc["branch"].copy()}
    ppc["branch"][:, 8:10] = 0
    flow = pf.newton_power_flow(pf.from_ppc(ppc, "case"), tol=1e-10)
    volts = dict(zip(flow.bus.tolist(), flow.vm * np.exp(1j * np.radians(flow.va))))
    omega, kv = 2 * np.pi * 60, ppc["bus"][0, 9]
    ohm, peak = kv**2 / ppc["baseMVA"], kv * 1e3 * np.sqrt(2 / 3)
    held = {int(row[0]) for row in ppc["bus"] if row[1] in (2, 3)}
    net = qt.Circuit("network")
    for row in ppc["bus"]:
        bus, v = int(row[0]), volts[int(row[0])]
        if bus in held:
            net.add_voltage_source(f"V{bus}", str(bus), "0", qt.sine(peak * abs(v), 60, np.degrees(np.angle(v)) + 90))
            continue
        p, q, g, b = row[2:6] / ppc["baseMVA"]  # load and shunt in per unit
        g, b = p / abs(v) ** 2 + g, b - q / abs(v) ** 2
        if g > 0:
            net.add_resistor(f"R{bus}", str(bus), "0", ohm / g)
        if b > 0:
            net.add_capacitor(f"C{bus}", str(bus), "0", b / ohm / omega)
        if b < 0:
            net.add_inductor(f"L{bus}", str(bus), "0", -ohm / b / omega)
    for k, row in enumerate(ppc["branch"]):
        start, end = int(row[0]), int(row[1])
        r, x, b = row[2:5]
        if start in held and end in held:
            continue  # both voltages are given
        middle = str(start)
        if r > 0:
            middle = f"m{k}"
            net.add_resistor(f"r{k}", str(start), middle, r * ohm)
        net.add_inductor(f"l{k}", middle, str(end), x * ohm / omega)
        if b > 0:
            for side, bus in (("s", start), ("r", end)):
                if bus not in held:
                    net.add_capacitor(f"c{k}{side}", str(bus), "0", b / 2 / ohm / omega)
    return net, peak, {str(bus): v for bus, v in volts.items() if bus not in held}


def time_step(net, dt, t_end, peak):
    """The time step whose right-hand side has the median size.

    x is the change of the node voltages in this step. So the solver starts from the
    last time step, as an iterative solver would.
    """
    lu = Recorder()
    run = qt.simulate(net, dt, t_end, lu)
    A = lu.solved[0][0]
    x = np.array([x for _, _, x in lu.solved])
    b = np.array([b for _, b, _ in lu.solved]) - (A @ np.vstack([np.zeros(x.shape[1]), x[:-1]]).T).T
    middle = np.argsort(np.linalg.norm(b, axis=1))[len(b) // 2]
    # A solver that leaves at most this imbalance in every step keeps every voltage within the error (docs/accuracy.md).
    free = [node for node in run.nodes if _is_free(net, node)]
    ohm = max(qt.voltage_gain(net, dt, t_end, node).peak_ohm for node in free)
    return A, b[middle], VOLTAGE_ERROR * peak / ohm, "A", len(b)


def _is_free(net, node):
    return node not in {el.n1 for el in net.elements if el.kind == "V" and not el.r_series}


def dc_flow(ppc):
    lu = Recorder()
    pf.dc_power_flow(pf.from_ppc(ppc, "case"), lu)
    (A, b, _), = lu.solved
    return A * ppc["baseMVA"], b * ppc["baseMVA"], MISMATCH_MW, "MW", 1


def last_newton_step(ppc):
    """The step of Newton's method from a flat start that brings every mismatch below the limit."""
    lu, base = Recorder(), ppc["baseMVA"]
    flow = pf.newton_power_flow(pf.from_ppc(ppc, "case"), solver=lu, flat_start=True, tol=MISMATCH_MW / base)
    assert flow.converged
    A, b, _ = lu.solved[-1]
    return A * base, b * base, MISMATCH_MW, "MW", len(lu.solved)


def build():
    """Yield the name, the title and the data of every system."""
    from pypower import api as pp

    peak = 230e3 * np.sqrt(2 / 3)
    yield "emt-rlc", "Series RLC circuit, 10 µs step", *time_step(rlc(), 10e-6, 5e-3, 1.0)
    yield "emt-line", "Line in two sections, 10 µs step", *time_step(two_sections(), 10e-6, 20e-3, 1.0)
    yield "emt-230kv", "230 kV line in ten sections, 10 µs step", *time_step(line_230kv(peak), 10e-6, 50e-3, peak)
    title = lambda number: {9: "", 30: "", 39: "New England "}.get(number, "IEEE ") + f"{number}-bus network"
    for number in (9, 39, 118):
        net, peak, _ = network(getattr(pp, f"case{number}")())
        yield f"emt-{number}bus", f"{title(number)}, 50 µs step", *time_step(net, 50e-6, 0.1, peak)
    for number in (14, 30, 57, 118, 300):
        yield f"dc-{number}bus", f"{title(number)}, DC power flow", *dc_flow(getattr(pp, f"case{number}")())
    for number in (14, 30, 118):
        ppc = getattr(pp, f"case{number}")()
        yield f"ac-{number}bus", f"{title(number)}, last Newton step", *last_newton_step(ppc)


def gmres_products(A, b, limit) -> int:
    """Products with A that GMRES needs, with or without diagonal scaling, whichever is better.

    qt.score combines all answers of a solver, so it turns these two into GMRES.
    """
    system = qt.LinearSystem("", "", A, b, limit)
    return min(qt.score(solver, [system]).rows[0]["calls"] for solver in (lambda A, b: b, lambda A, b: b / np.diag(A)))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, title, A, b, limit, unit, solves in build():
        products = gmres_products(A.toarray(), b, limit)
        A = sp.coo_matrix(A)
        A.sum_duplicates()
        keep = A.data != 0
        digits = lambda values, n: [float(f"{v:.{n}g}") for v in values]  # rounding errors of the platform end here
        data = dict(title=title, unit=unit, limit=float(f"{limit:.6g}"), solves=solves, gmres=products,
                    rows=A.row[keep].tolist(), columns=A.col[keep].tolist(), values=digits(A.data[keep], 12),
                    b=digits(b, 10))
        text = ",\n".join(f" {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}" for key, value in data.items())
        (out / f"{name}.json").write_text("{\n" + text + "\n}\n", encoding="utf-8")
        print(f"{name:10s} {len(b):4d} unknowns, at most {limit:.3g} {unit}, {limit / np.linalg.norm(b):.1e} of b, "
              f"{products} products with GMRES")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "src/qtransient/data")
    main(parser.parse_args().out)
