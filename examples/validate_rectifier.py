"""Check the diode rectifier against textbook formulas and against exact solutions.

Run python examples/validate_rectifier.py --out benchmark-run from the checkout.
The first case feeds a constant DC current, for which the line currents have a
closed form. In the other cases the reference carries inductor currents and
capacitor voltages from one switching instant to the next with matrix
exponentials and finds the instants as roots. It has no time step and shares no
code with the time loop of the package. docs/rectifier.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from math import acos, cos, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

import qtransient as qt

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
GRID = 100e-6  # the exact solution is sampled at instants that all steps share
HZ, W, RISE = 60.0, 2 * pi * 60.0, 5e-3  # frequency, and time in which the sources rise to their full voltage
ANGLES = (0.0, -120.0, 120.0)
VOLTS = 480 * sqrt(2 / 3)  # peak from phase to neutral


class Rising:
    """A sine that grows from zero within RISE, so that nothing jumps at t = 0."""

    def __init__(self, peak, angle):
        self.peak, self.angle = peak, radians(angle)
        #: Weights of sin(W t) and cos(W t).
        self.weights = np.array([peak * cos(self.angle), peak * sin(self.angle)])

    def __call__(self, t):
        return self.peak * min(t / RISE, 1.0) * sin(W * t + self.angle)


# ------------------------------------------------------------- the exact solution
class Exact:
    """Exact solution of a circuit with resistors, coils, capacitors, switches, diodes and rising sources.

    Between two changes the circuit is linear, dx/dt = A x. The state x holds the
    inductor currents, the capacitor voltages and five states that drive the
    sources: sin(W t), cos(W t), t sin(W t), t cos(W t) and 1. The voltages of the
    nodes follow from x by Kirchhoff's current law. A diode turns at a zero of its
    voltage above forward_v. ``trips`` holds pairs of a time and the name of a
    switch that opens at the next zero of its current.
    """

    SCAN = 1e-6  # s, spacing at which voltages and currents are looked at to bracket their zeros
    AHEAD = 64  # number of these points per look

    def __init__(self, circuit, events=(), trips=()):
        by = {kind: [el for el in circuit.elements if el.kind == kind] for kind in "RLCDV"}
        assert sum(map(len, by.values())) == len(circuit.elements), "an element that this solution cannot handle"
        self.nodes = circuit.nodes
        place = {node: i for i, node in enumerate(self.nodes)}

        def incidence(elements):
            a = np.zeros((len(elements), len(place)))
            for row, el in zip(a, elements):
                for node, sign in ((el.n1, 1), (el.n2, -1)):
                    if node in place:
                        row[place[node]] = sign
            return a

        self.coils, self.caps, self.diodes = by["L"], by["C"], by["D"]
        self.switches = by["R"]
        series = [el for el in by["V"] if el.r_series is not None]
        ideal = [el for el in by["V"] if el.r_series is None]
        self.a_l, self.a_c, self.a_d = (incidence(els) for els in (self.coils, self.caps, self.diodes))
        self.a_r = np.vstack([incidence(self.switches), incidence(series), self.a_d])
        henry = np.diag([el.value for el in self.coils])
        order = {el.name: i for i, el in enumerate(self.coils)}
        for (one, two), mutual in circuit._mutual.items():
            henry[order[one], order[two]] = henry[order[two], order[one]] = mutual
        self.to_slope = np.linalg.inv(henry)
        self.farad = np.array([el.value for el in self.caps])

        self.n_l, self.n_c = len(self.coils), len(self.caps)
        self.size = self.n_l + self.n_c + 5
        self.drive = np.zeros((5, 5))
        self.drive[:4, :4] = [[0, W, 0, 0], [-W, 0, 0, 0], [1, 0, 0, W], [0, 1, -W, 0]]
        self.x0 = np.zeros(self.size)
        self.x0[-5:] = [0, 1, 0, 0, 1]
        self.known = [place[el.n1] for el in ideal]
        self.unknown = [i for i in range(len(place)) if i not in self.known]
        self.ideal, self.series, self.risen = ideal, series, False
        self.g_series = np.array([1 / el.r_series for el in series])
        self.forward = np.array([el.forward_v for el in self.diodes])
        self.g_on, self.g_off = (np.array([1 / getattr(el, what) for el in self.diodes])
                                 for what in ("value", "off_ohm"))
        self.closed = {el.name: el.name not in circuit._open for el in self.switches}
        self.changes = [(event.time_s, event.resistor, event.closed) for event in events]
        self.changes += [(at, name, None) for at, name in trips]
        self.tripping, self.kept, self.pieces, self.turns = [], {}, [], []

    def volts(self, sources):
        """Voltages of these sources from x: before RISE they grow with t."""
        rows = np.zeros((len(sources), self.size))
        for row, el in zip(rows, sources):
            if self.risen:
                row[-5:-3] = el.waveform.weights
            else:
                row[-3:-1] = el.waveform.weights / RISE
        return rows

    def system(self, on):
        """dx/dt = A x, node voltages N x and diode voltages above forward_v S x for these diode states."""
        key = tuple(on), tuple(self.closed.values()), self.risen
        if key in self.kept:
            return self.kept[key]
        v_known = self.volts(self.ideal)
        on = np.array(on, bool)
        g = np.r_[[self.closed[el.name] / el.value for el in self.switches], self.g_series,
                  np.where(on, self.g_on, 0) + self.g_off]
        k = np.zeros((len(g), self.size))  # currents of the resistive branches at zero voltage
        n_s, n_d = len(self.g_series), len(self.diodes)
        k[len(g) - n_d - n_s:len(g) - n_d] = -self.g_series[:, None] * self.volts(self.series)
        k[len(g) - n_d:, -1] = -np.where(on, self.g_on * self.forward, 0)
        u, x = self.unknown, np.eye(self.size)
        i_l, v_c = x[:self.n_l], x[self.n_l:self.n_l + self.n_c]
        a_u, c_u = self.a_r[:, u], self.a_c[:, u]
        matrix = np.block([[a_u.T @ (g[:, None] * a_u), c_u.T], [c_u, np.zeros((self.n_c, self.n_c))]])
        right = np.vstack([
            -a_u.T @ (g[:, None] * (self.a_r[:, self.known] @ v_known) + k) - self.a_l[:, u].T @ i_l,
            v_c - self.a_c[:, self.known] @ v_known])
        # Only coils may tie a group of nodes to the rest, as with a DC side that is not grounded. Their
        # currents then add up to zero, and the potential of the group keeps them there.
        group = self.floating()[:, u]
        matrix[:len(u), :len(u)] += group.T @ group
        solved = np.linalg.solve(matrix, right)
        nodes = np.zeros((len(self.nodes), self.size))
        nodes[u], nodes[self.known] = solved[:len(u)], v_known
        if len(group):
            change = group @ self.a_l[:, u].T @ self.to_slope @ self.a_l
            nodes[u] -= group.T @ np.linalg.solve(change[:, u] @ group.T, change @ nodes)
        a = np.zeros((self.size, self.size))
        a[:self.n_l] = self.to_slope @ self.a_l @ nodes
        a[self.n_l:self.n_l + self.n_c] = solved[len(u):] / self.farad[:, None]
        a[-5:, -5:] = self.drive
        slack = self.a_d @ nodes
        slack[:, -1] -= self.forward
        ahead = np.empty((self.AHEAD, self.size, self.size))
        ahead[0] = expm(a * self.SCAN)
        for j in range(1, self.AHEAD):
            ahead[j] = ahead[j - 1] @ ahead[0]
        self.kept[key] = a, nodes, slack, ahead
        return self.kept[key]

    def floating(self):
        """Groups of nodes that no resistor, diode, capacitor or source ties to ground, one row of ones each."""
        joined = [row for row, el in zip(self.a_r, self.switches) if self.closed[el.name]]
        joined = np.array([*joined, *self.a_r[len(self.switches):], *self.a_c])
        left, rows = set(self.unknown), []
        while left:
            members, grown = {left.pop()}, True
            grounded = False
            while grown:
                grown = False
                for row in joined:
                    ends = set(np.flatnonzero(row))
                    if ends & members:
                        grounded |= len(ends) == 1 or bool(ends & set(self.known))
                        new = ends - members - set(self.known)
                        members |= new
                        grown |= bool(new)
            left -= members
            if not grounded:
                rows.append([float(i in members) for i in range(len(self.nodes))])
        return np.array(rows).reshape(-1, len(self.nodes))

    @staticmethod
    def wrong(on, slack):
        """Diodes whose voltage contradicts their state. A microampere or a tenth of a microvolt does not count."""
        return np.where(on, slack < -1e-9, slack > 1e-7)

    def settle(self, x, on):
        """Diode states that agree with all voltages at one instant. Turn the last wrong one until none is left."""
        on = np.array(on, bool)
        for _ in range(2 ** min(len(on), 12) + 1):
            wrong = np.flatnonzero(self.wrong(on, self.system(on)[2] @ x))
            if not wrong.size:
                return on
            on[wrong[-1]] ^= True
        raise ArithmeticError("no consistent diode states")

    def run_to(self, end, t, x, on):
        """Carry the state x and the diode states from t to ``end``, over all zeros on the way."""
        while end - t > 1e-15:
            a, nodes, slack, ahead = self.system(on)
            spots = np.minimum(self.SCAN * np.arange(1, self.AHEAD + 1), end - t)
            spots = spots[:np.searchsorted(spots, end - t - 1e-15) + 1]
            xs = ahead[:len(spots)] @ x
            xs[-1] = expm(a * spots[-1]) @ x
            # What can change: a diode, by its number, or a tripped switch, by its name
            watched = list(zip(self.wrong(on, xs @ slack.T).T, slack, range(len(on))))
            for name in self.tripping:
                across = self.a_r[list(self.closed).index(name)] @ nodes
                watched.append((np.diff(np.sign(np.r_[across @ x, xs @ across])) != 0, across, name))
            late = min((late.argmax() for late, *_ in watched if late.any()), default=None)
            width, turning = spots[-1], None
            if late is not None:
                low, high = spots[late - 1] if late else 0.0, spots[late]
                width = np.inf
                for flags, row, item in watched:
                    if flags[late]:
                        value = lambda s: row @ expm(a * s) @ x
                        zero = brentq(value, low, high, xtol=1e-17) if value(low) * value(high) < 0 else low
                        if zero < width:
                            width, turning = zero, item
                xs[-1] = expm(a * width) @ x
            if width > 0:
                self.pieces.append((t, a, nodes, x))
                t, x = t + width, xs[-1]
            if isinstance(turning, str):
                self.tripping.remove(turning)
                self.closed[turning] = False
                self.turns.append((t, turning, False))
                on = self.settle(x, on)
            elif turning is not None:
                on = on.copy()
                on[turning] ^= True
                self.turns.append((t, self.diodes[turning].name, bool(on[turning])))
        return t, x, on

    def run(self, end):
        """Solve from rest to ``end``."""
        t, x, on = 0.0, self.x0, self.settle(self.x0, np.zeros(len(self.diodes), bool))
        for at, name, closed in sorted([*self.changes, (RISE, "", True), (end, "", False)], key=lambda c: c[0]):
            t, x, on = self.run_to(at, t, x, on)
            if name and closed is None:
                self.tripping.append(name)
            elif name:
                self.closed[name] = closed
            elif closed:
                self.risen = True
            on = self.settle(x, on)
        return self

    def sample(self, times):
        """Inductor currents, capacitor voltages and node voltages at sorted times, one dictionary for each."""
        times = np.asarray(times)
        states, volts = np.zeros((len(times), self.size)), np.zeros((len(times), len(self.nodes)))
        which = np.searchsorted([piece[0] for piece in self.pieces], times + 1e-13, side="right") - 1
        for k in np.unique(which):
            start, a, nodes, x = self.pieces[k]
            now = which == k
            states[now] = expm((times[now] - start)[:, None, None] * a) @ x
            volts[now] = states[now] @ nodes.T
        return ({el.name: states[:, i] for i, el in enumerate(self.coils)},
                {el.name: states[:, self.n_l + i] for i, el in enumerate(self.caps)},
                {node: volts[:, i] for i, node in enumerate(self.nodes)})


# ------------------------------------------------------ a constant DC current, closed form
DC_AMPS, HENRY = 400.0, 100e-6


def constant_current_circuit():
    """Sources behind coils, nearly ideal diodes, and a DC current that rises with the sources."""
    net = qt.Circuit("constant DC current")
    for phase, angle in zip("abc", ANGLES):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", Rising(VOLTS, angle))
        net.add_inductor(f"L{phase}", f"s{phase}", phase, HENRY)
    net.add_rectifier("R1", ["a", "b", "c"], "plus", "minus", on_ohm=1e-7, off_ohm=1e9)
    net.add_current_source("load", "plus", "minus", lambda t: DC_AMPS * min(t / RISE, 1.0))
    return net


def overlap():
    """Angle in rad during which one phase takes over the current from another."""
    return acos(1 - 2 * W * HENRY * DC_AMPS / (sqrt(3) * VOLTS))


def line_current(t, angle):
    """Current of a phase in the steady state.

    The voltage between two phases is sqrt(3) VOLTS sin(x), with x = 0 where it
    changes its sign. It drives the current from one phase to the other through both
    coils, which gives (1 - cos(x)) sqrt(3) VOLTS / (2 W HENRY) until all of the DC
    current has moved. The phase conducts for a third of the period in each direction.
    """
    mu, x = overlap(), np.mod(W * t + radians(angle) - pi / 6, 2 * pi)
    taken = lambda y: DC_AMPS * (1 - np.cos(np.clip(y, 0, mu))) / (1 - cos(mu))
    return taken(x) - taken(x - 2 * pi / 3) - taken(x - pi) + taken(x - 5 * pi / 3)


def constant_current_case(dt, start=10e-3, end=50e-3):
    run = qt.simulate(constant_current_circuit(), dt, end)
    late = run.t > start
    error = max(np.abs(run.i("L" + phase) - line_current(run.t, angle))[late].max()
                for phase, angle in zip("abc", ANGLES))
    taking = [e.time_s for e in run.events if e.resistor == "R1.a+" and e.closed and e.time_s > start]
    taken = [min(e.time_s for e in run.events if e.resistor == "R1.c+" and not e.closed and e.time_s > t)
             for t in taking]
    angle = np.degrees(W * (np.array(taken) - taking))
    return [row("constant DC current", "closed form", "line current", "A", run, error, DC_AMPS),
            row("constant DC current", "closed form", "overlap", "degree", run,
                np.abs(angle - np.degrees(overlap())).max(), np.degrees(overlap()))]


# ------------------------------------------- a sag of the supply, matrix exponentials
FAULT, TRIP, END = 20.0137e-3, 35e-3, 60e-3


def sag_circuit():
    """A rectifier with a choke, a capacitor and a load, on a 480 V bus that a fault pulls down."""
    net = qt.Circuit("rectifier during a sag")
    for phase, angle in zip("abc", ANGLES):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", Rising(VOLTS, angle), r_series=2e-3)
        net.add_inductor(f"L{phase}", f"s{phase}", f"bus {phase}", 35e-6)
        net.add_resistor(f"other load {phase}", f"bus {phase}", "0", 1.0)
        net.add_switch(f"fault {phase}", f"bus {phase}", "0", on_ohm=10e-3, closed=False)
        net.add_inductor(f"X{phase}", f"bus {phase}", phase, 75e-6)
    net.add_rectifier("R1", ["a", "b", "c"], "plus", "minus", forward_v=1.0)
    net.add_inductor("choke", "plus", "dc", 100e-6)
    net.add_capacitor("C", "dc", "minus", 10e-3)
    net.add_resistor("load", "dc", "minus", 1.7)
    return net


SAG = [qt.SwitchEvent(FAULT, f"fault {phase}", True) for phase in "abc"]


def clear(now):
    """From TRIP on the fault ends in each phase at the next zero of its current."""
    if abs(now.t - TRIP) < now.dt / 2:
        for phase in "abc":
            now.trip(f"fault {phase}")


def sag_cases():
    times = GRID * np.arange(1, round(END / GRID) + 1)
    amps, volts, _ = Exact(sag_circuit(), SAG, [(TRIP, f"fault {phase}") for phase in "abc"]).run(END).sample(times)
    exact = np.array([amps[f"X{phase}"] for phase in "abc"])
    rows = []
    for dt in STEPS:
        run = qt.simulate(sag_circuit(), dt, END, control=clear, events=SAG)
        k = np.rint(times / dt).astype(int)
        ours = np.array([run.i(f"R1.{phase}") for phase in "abc"])[:, k]
        rows.append(row("sag", "matrix exponential", "line current", "A", run, np.abs(ours - exact).max(),
                        np.abs(exact).max()))
        rows.append(row("sag", "matrix exponential", "DC voltage", "V", run,
                        np.abs(run.vdiff("dc", "minus")[k] - volts["C"]).max(), volts["C"].max()))
    return rows


def row(case, reference, quantity, unit, run, error, peak):
    return dict(case=case, reference=reference, quantity=quantity, unit=unit, dt_s=float(run.t[1] - run.t[0]),
                max_error=float(error), peak=float(peak), changes=len(run.events), solves=run.solver["solves"],
                factorizations=run.solver["factorizations"])


def limit(r):
    """Largest error that a row may have, as a share of the peak value. It falls with the square of the time step."""
    factor = {("constant DC current", "line current"): 0.1, ("constant DC current", "overlap"): 2,
              ("sag", "line current"): 5, ("sag", "DC voltage"): 1}[r["case"], r["quantity"]]
    return factor * (W * r["dt_s"]) ** 2


def study():
    """One row per case, quantity and time step."""
    rows = [r for dt in STEPS for r in constant_current_case(dt)] + sag_cases()
    for r in rows:
        if r["max_error"] > limit(r) * r["peak"]:
            raise ArithmeticError(f"{r['case']}, {r['quantity']}: error {r['max_error']:.3g} at {r['dt_s']:g} s is "
                                  f"above {limit(r) * r['peak']:.3g}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = study()
    path = args.out / "rectifier.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for r in rows:
        print(f"{r['case']:20s} {r['quantity']:13s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
