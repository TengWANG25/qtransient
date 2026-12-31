"""Turn a power flow case into a three-phase circuit.

:func:`to_circuit` builds all lines, transformers, loads, shunts and generators of a case that
are in service. A run of the circuit with ``start="steady"`` begins at the operating point of
the power flow.

A power flow knows only the positive sequence at one frequency, so some data have to come from
elsewhere: the zero sequence of the lines, the connections of the transformers and the data of
the machines and loads. They are arguments with usual values as their defaults.

docs/case_to_circuit.md has the use, the models, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math
import warnings
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from .._operating import SHARE
from ..circuit import Assembly, Circuit, Element
from ..composite_load import CMLD
from ..data_center import DataCenter
from ..line import LIGHT
from ..regulators import BESIDE, SEXS, TGOV1
from ..sources import sine
from ..transformer import connections
from .case import (
    BASE_KV,
    BR_B,
    BR_R,
    BR_X,
    BS,
    BUS_I,
    BUS_TYPE,
    F_BUS,
    GEN_BUS,
    GEN_STATUS,
    GS,
    MBASE,
    NONE,
    PD,
    PG,
    PMAX,
    QD,
    QG,
    SHIFT,
    T_BUS,
    TAP,
    Case,
)
from .dynamics import Dynamics, _unit
from .network import _classify_buses, _in_service, make_ybus
from .newton import newton_power_flow

PHASES = "abc"
SIDES = "start", "end"
#: Data of a turbo-generator, see :meth:`qtransient.Circuit.add_synchronous_generator`. They are those of the
#: two-area system in the book of Kundur, example 12.6, on the rating of the machine.
TYPICAL = dict(poles=2, xd_pu=1.8, xq_pu=1.7, xd1_pu=0.3, xq1_pu=0.55, xd2_pu=0.25, xq2_pu=0.25, xl_pu=0.2,
               ra_pu=0.0025, td10_s=8.0, tq10_s=0.4, td20_s=0.03, tq20_s=0.05, inertia_s=6.5, neutral="0")
#: Largest power of a turbine in per unit. It has to cover the losses of the stator, too.
TURBINE = 1.1
#: What a dynamic data file does not tell about a generator. Its number of poles only changes the speed in rpm.
UNTOLD = dict(poles=2, neutral="0")
#: The reactive powers of the generators in a case count if they add up to that of the power flow within this share
#: of the ratings.
SOLVED = 0.01
#: Impedance of a voltage source in per unit of the rating, if neither the case nor the caller gives one.
SOURCE_Z = 0.002 + 0.2j
#: Data that a load can have instead of being an impedance.
LOADS = CMLD, DataCenter
#: Magnetizing current of a transformer in per unit. A power flow has none, but coupled coils need a little.
MAGNETIZING = 1e-7
#: Smallest reactance of a transformer and resistance of a closed breaker, in per unit of the case.
LEAST_X, CLOSED = 1e-4, 1e-6
#: Resistance to ground of a line without capacitance behind its open breakers, in per unit of the case.
LEAK = 1e7
#: Speed of waves in km/s. It only turns the travel time into a length, which a case does not have.
SPEED = 0.98 * LIGHT
#: From this value on, a largest power in MW only says that there is no limit.
UNLIMITED = 9999.0
#: Why a branch cannot be built. Some cases have such branches in the place of a larger network.
NEGATIVE = "cannot take part in a run over time, because of a negative resistance or reactance."


def _travelling(r, x, b, w):
    """Resistance, inductance and capacitance of a line with travelling waves that is a pi section at one frequency.

    ``r``, ``x`` and ``b`` are the data of the pi section in ohms and siemens at the angular frequency ``w``. A line
    of :mod:`qtransient.line` has its resistance at the ends and in the middle. For equal voltages at both ends its
    admittance is ``alike``, for opposite ones ``apart``. The loop corrects its data until the pi section that they
    give has the values wanted. Only a tiny conductance to ground remains. The result is None if there is no such line.
    """
    wanted = np.array([r, x, b])
    data, enough = wanted.copy(), 1e-13 * np.array([x, x, b])
    for _ in range(100):
        r, x, b = data
        if not (x > 0 and b > 0 and x * b < 4):
            return None
        surge, turn = math.sqrt(x / b), cmath.exp(-1j * math.sqrt(x * b))
        z, h = surge + r / 4, (surge - r / 4) / (surge + r / 4)
        alike, apart = (1 - turn) / (1 + h * turn) / z, (1 + h * turn) / (1 - h * h * turn) / z
        series = 2 / (apart - alike)
        change = wanted - (series.real, series.imag, 2 * alike.imag)
        data = data + change
        if (np.abs(change) <= enough).all():  # rounding can make the resistance of a lossless line negative
            return max(data[0], 0.0), data[1] / w, data[2] / w
    return None


def _rotation(degrees):
    """Matrix that turns the positive sequence of three phases ahead by an angle and leaves the zero sequence."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees)) / math.sqrt(3)
    return c * np.eye(3) + s * np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) + (1 - c) / 3


def _numbered(names):
    """Give those that occur more than once a number at their end."""
    total, seen = Counter(names), Counter()
    for name in names:
        seen[name] += 1
        yield name if total[name] == 1 else f"{name} {seen[name]}"


class _Branch:
    """A line or a transformer in service: name, places of both ends and data in per unit."""

    __slots__ = ("name", "ends", "r", "x", "b", "ratio", "shift", "transformer")

    def __init__(self, name, ends, row, transformer):
        self.name, self.ends, self.transformer = name, ends, transformer
        self.r, self.x, self.b, self.ratio, self.shift = row[[BR_R, BR_X, BR_B, TAP, SHIFT]].tolist()
        self.ratio = self.ratio or 1.0


class _Converter:
    """The circuit while it grows."""

    def __init__(self, case, flow, hertz, base_kv, options):
        self.case, self.hertz, self.w, self.va = case, hertz, 2 * math.pi * hertz, case.base_mva * 1e6
        self.options, self.met = options, set()  # names that the caller uses, and those of them that exist
        self.refused = {}  # why some elements of the case cannot be built
        self.numbers = [int(bus) for bus in case.bus[:, BUS_I]]
        self.place = {bus: k for k, bus in enumerate(self.numbers)}
        self.live = case.bus[:, BUS_TYPE] != NONE
        kv = case.bus[:, BASE_KV].copy()
        if base_kv is not None:
            kv[~(kv > 0)] = base_kv
        missing = [bus for bus, volts, live in zip(self.numbers, kv, self.live) if live and not 0 < volts < math.inf]
        if missing:
            raise ValueError(f"{case.name}: {len(missing)} buses have no base voltage, the first one is bus "
                             f"{missing[0]}. Give it with base_kv")
        self.volts, self.ohms = kv * 1e3, kv ** 2 * 1e6 / self.va
        self.vm, self.angle = flow.vm, flow.va.copy()
        v = flow.vm * np.exp(1j * np.radians(flow.va))
        self.given = v * (make_ybus(case) @ v).conj() * self.va  # W and var that every bus gives to the branches
        self.branches = self._branches()
        self.net = Circuit(case.name)
        self.composite = defaultdict(list)  # names of the composite loads and data centers at a bus

    def _branches(self):
        """Lines and transformers in service."""
        rows, on = self.case.branch, _in_service(self.case.bus, self.case.branch)
        ends = [(self.place[int(f)], self.place[int(t)]) for f, t in rows[:, [F_BUS, T_BUS]]]
        kinds = [row[TAP] not in (0, 1) or row[SHIFT] != 0 or self.volts[f] != self.volts[t]
                 or (row[TAP] == 1 and row[BR_B] == 0) for row, (f, t) in zip(rows, ends)]
        names = _numbered([f"{'transformer' if kind else 'line'} {self.numbers[f]}-{self.numbers[t]}"
                           for kind, (f, t) in zip(kinds, ends)])
        return [_Branch(*data) for *data, live in zip(names, ends, rows, kinds, on) if live]

    def refuse(self, name, reason):
        self.refused.setdefault(reason, []).append(name)

    def named(self, option, name):
        """Whether the caller has named this element in an option."""
        if name in self.options[option]:
            self.met.add((option, name))
        return name in self.options[option]

    def check_names(self):
        for option, kind in dict(groups="transformer", breakers="line or transformer", leave_out="element").items():
            for name in self.options[option]:
                if (option, name) not in self.met:
                    raise ValueError(f"{option}: there is no {kind} {name!r} in service. Names are such as 'line "
                                     "16-17', 'transformer 2-30', 'load 16', 'shunt 9' and 'generator 30', with the "
                                     "buses of a branch in the order of the case")
        for reason, names in self.refused.items():
            raise ValueError(f"{self.case.name}: {', '.join(names[:5])}{', ...' if len(names) > 5 else ''} {reason} "
                             "Correct the case, or name them in leave_out")

    def turn(self):
        """Turn the angles of the power flow by what vector groups add to the phase shifts of the case."""
        groups, ways = self.options["groups"], defaultdict(list)
        if not groups:
            return
        for branch in self.branches:
            (f, t), more = branch.ends, 0.0
            if branch.transformer and self.named("groups", branch.name):
                connections(groups[branch.name])  # checks the group
                lag = 30 * int(groups[branch.name].lstrip("DYNdyn"))  # of the lower voltage
                more = (lag if self.steps_down(branch) else -lag) - branch.shift
            ways[f].append((t, -more, branch.name))
            ways[t].append((f, more, branch.name))
        turned = {}
        for first in np.flatnonzero(self.live).tolist():
            if first in turned:
                continue
            island, turned[first] = [first], 0.0
            for here in island:
                for there, more, name in ways[here]:
                    angle = turned[here] + more
                    if there not in turned:
                        turned[there] = angle
                        island.append(there)
                    elif abs((turned[there] - angle + 180) % 360 - 180) > 1e-6:
                        raise ValueError(f"groups: the voltages do not fit together around a loop with {name!r}. "
                                         "All ways between two buses have to turn them by the same angle")
            usual = Counter(round(turned[k] % 360, 6) for k in island).most_common(1)[0][0]
            for k in island:  # most buses keep the angle of the power flow
                self.angle[k] += turned[k] - usual

    def expect(self):
        """Tell the circuit the voltages, because inverters and machines can have several operating points."""
        for k in np.flatnonzero(self.live):
            peak = math.sqrt(2 / 3) * self.vm[k] * self.volts[k]
            phasors = {phase: cmath.rect(peak, math.radians(self.angle[k] + turn - 90))
                       for phase, turn in zip(PHASES, (0, -120, 120))}  # an angle counts from a sine
            self.net._expected.update(zip(self.nodes(k), phasors.values()))
            for name in self.composite[k]:  # its own nodes end with the letter of their phase
                for node, ratio in self.net._controlled[name].inner.items():
                    self.net._expected[node] = ratio * phasors[node[-1]]

    # ----------------------------------------------------------------------- building blocks
    def nodes(self, k):
        return [f"{self.numbers[k]}{phase}" for phase in PHASES]

    def end(self, branch, side):
        """Nodes of the start (0) or the end (1) of a branch, behind its breaker if it has one."""
        k = branch.ends[side]
        nodes, name = self.nodes(k), f"{branch.name}.{SIDES[side]}"
        if not self.named("breakers", branch.name):
            return nodes
        behind = [f"{name}.{phase}" for phase in PHASES]
        for phase, near, far in zip(PHASES, nodes, behind):
            self.net.add_switch(f"breaker {name}.{phase}", near, far, on_ohm=CLOSED * self.ohms[k])
        return behind

    def add(self, name, kind, n1, n2, value):
        self.net._add(Element(name, kind, n1, n2, value=float(value)))
        return name

    def assemble(self, name, label, currents, parts=()):
        """Let elements count as one. Each of its currents is a sum of theirs, with signs."""
        parts = frozenset(parts).union(part for own in currents.values() for part, _ in own)
        self.net._names |= {name, *currents}
        self.net._models[name] = Assembly(label, parts, parts, currents)

    def shunt(self, name, nodes, g, b):
        """Conductance and susceptance in siemens from three nodes to ground. Return the elements of each phase."""
        phases = []
        for phase, node in zip(PHASES, nodes):
            own = []
            if g:
                own.append((self.add(f"{name}:R {phase}", "R", node, "0", 1 / g), 1))
            if b > 0:
                own.append((self.add(f"{name}:C {phase}", "C", node, "0", b / self.w), 1))
            elif b < 0:
                own.append((self.add(f"{name}:L {phase}", "L", node, "0", -1 / (b * self.w)), 1))
            phases.append(own)
        return phases

    # ------------------------------------------------------------------ lines and transformers
    def line(self, branch, zero, shortest):
        """A line with travelling waves if they need long enough, otherwise a pi section."""
        name, ohm, (kr, kl, kc) = branch.name, self.ohms[branch.ends[1]], zero
        if self.named("leave_out", name):
            return
        r, x, b = branch.r * ohm, branch.x * ohm, branch.b / ohm
        if r < 0:
            return self.refuse(name, NEGATIVE)
        start, end = self.end(branch, 0), self.end(branch, 1)
        if name in self.options["breakers"] and not b:
            for phase, node in zip(PHASES, start):
                self.net.add_resistor(f"{name}:leak {phase}", node, "0", LEAK * ohm)
        fastest = min(1.0, math.sqrt(kl * kc))  # share of the travel time that the zero sequence needs
        long = shortest is not None and x > 0 and b > 0 and fastest * math.sqrt(x * b) >= self.w * shortest
        found = _travelling(r, x, b, self.w) if long else None
        if found:
            r1, l1, c1 = found
            surge = math.sqrt(l1 / c1)
            if r1 < surge and kr * r1 < surge * math.sqrt(kl / kc):  # what the model of the line can take
                km = SPEED * fastest * math.sqrt(l1 * c1)
                self.net.add_line(name, start, end, length_km=km, r_ohm_per_km=(r1 / km, kr * r1 / km),
                                  l_h_per_km=(l1 / km, kl * l1 / km), c_f_per_km=(c1 / km, kc * c1 / km))
                return
        currents, coils = {f"{name}.{side}.{phase}": [] for side in SIDES for phase in PHASES}, []
        for phase, near, far in zip(PHASES, start, end):
            through = []
            if r or not x:
                middle = f"{name}:{phase}" if x else far
                through.append(self.add(f"{name}:R {phase}", "R", near, middle, r or CLOSED * ohm))
                near = middle
            if x > 0:
                coils.append(self.add(f"{name}:L {phase}", "L", near, far, (2 + kl) / 3 * x / self.w))
                through.append(coils[-1])
            elif x < 0:
                through.append(self.add(f"{name}:X {phase}", "C", near, far, -1 / (x * self.w)))
            currents[f"{name}.start.{phase}"].append((through[0], 1))
            currents[f"{name}.end.{phase}"].append((through[-1], -1))
        if kl != 1:
            for k, first in enumerate(coils):
                for second in coils[k + 1:]:
                    self.net.add_mutual_inductance(first, second, (kl - 1) / 3 * x / self.w)
        for side, nodes in zip(SIDES, (start, end)):
            for phase, own in zip(PHASES, self.shunt(f"{name}:{side}", nodes, 0.0, (kc if b > 0 else 1) * b / 2)):
                currents[f"{name}.{side}.{phase}"] += own
            for k in range(3) if b > 0 and kc < 1 else ():  # the rest of the capacitance lies between the phases
                one, other = PHASES[k], PHASES[(k + 1) % 3]
                between = self.add(f"{name}:{side} {one}{other}", "C", nodes[k], nodes[(k + 1) % 3],
                                   (1 - kc) / 3 * b / 2 / self.w)
                currents[f"{name}.{side}.{one}"].append((between, 1))
                currents[f"{name}.{side}.{other}"].append((between, -1))
        self.assemble(name, f"P {name:<8} {','.join(start)} -> {','.join(end)}  pi section, {r:.4g} + {x:.4g}j ohm, "
                      f"{1e6 * b:.4g} uS", currents)

    def steps_down(self, branch):
        """Whether a transformer has its higher voltage at the start."""
        return branch.ratio * self.volts[branch.ends[0]] >= self.volts[branch.ends[1]]

    def transformer(self, branch):
        """A transformer whose ratio acts at its start. Its impedance belongs to the base voltage of its end."""
        name, down, x = branch.name, self.steps_down(branch), max(branch.x, LEAST_X)
        if self.named("leave_out", name):
            return
        if branch.r < 0 or branch.x < 0:
            return self.refuse(name, NEGATIVE)
        nodes = self.end(branch, 0), self.end(branch, 1)
        rated = branch.ratio * self.volts[branch.ends[0]], self.volts[branch.ends[1]]
        hv, lv = (0, 1) if down else (1, 0)
        if branch.shift and name not in self.options["groups"]:
            self.windings(name, [(nodes[k], rated[k], branch.shift * (k == 0), side)
                                 for k, side in ((hv, "hv"), (lv, "lv"))], [complex(branch.r, x) / 2] * 2,
                          f"shifts the phase by {branch.shift:g} degrees")
        else:
            self.net.add_transformer(name, nodes[hv], nodes[lv], self.options["groups"].get(name, "YNyn0"),
                                     rated_va=self.va, hv_v=rated[hv], lv_v=rated[lv], frequency_hz=self.hertz,
                                     reactance_pu=x, resistance_pu=branch.r, magnetizing_pu=MAGNETIZING)

    def windings(self, name, sides, impedances, label):
        """Grounded wyes on common cores, for a phase shift or for more than two windings.

        ``sides`` has the nodes, the rated voltage, the angle and the name of every winding, and ``impedances`` its
        own impedance in per unit. The voltage of a winding is ahead of that of the cores by its angle.
        """
        main, coils, currents = 1 / MAGNETIZING, [], {}
        for (nodes, volts, angle, side), z in zip(sides, impedances):
            base, own = volts ** 2 / self.va, []
            for phase, node in zip(PHASES, nodes):
                winding = f"{name}.{side}.{phase}"
                currents[winding] = [(f"{winding}:R" if z.real else f"{winding}:L", 1)]
                if z.real:
                    self.add(f"{winding}:R", "R", node, winding, z.real * base)
                    node = winding
                own.append(self.add(f"{winding}:L", "L", node, "0", (main + z.imag) * base / self.w))
            coils.append((own, volts, _rotation(angle)))
        for k, (first, v1, m1) in enumerate(coils):
            for second, v2, m2 in coils[k + 1:]:
                shares = m1 @ m2.T
                for i, j in zip(*np.nonzero(np.abs(shares) > 1e-12)):
                    self.net.add_mutual_inductance(first[i], second[j],
                                                   main * shares[i, j] * v1 * v2 / self.va / self.w)
        self.assemble(name, f"T {name:<8} {' -> '.join(','.join(nodes) for nodes, *_ in sides)}  "
                      f"{' to '.join(f'{volts / 1e3:g}' for _, volts, *_ in sides)} kV, {label}", currents,
                      [coil for own, *_ in coils for coil in own])

    def star_points(self):
        """Build the transformers of which the case has only the star equivalent, where it matters.

        The windings of a transformer with three can be branches that meet at a bus of their own. One of them can
        have a negative impedance. No coil has that alone, but together they are coils on common cores.
        """
        case, at = self.case, defaultdict(list)
        for branch in self.branches:
            for k in branch.ends:
                at[k].append(branch)
        busy = {self.place[int(one[GEN_BUS])] for one in case.gen if one[GEN_STATUS] > 0}
        for star, legs in at.items():
            if (star in busy or case.bus[star, [PD, QD, GS, BS]].any() or len(legs) < 2
                    or not all(leg.transformer and not leg.b for leg in legs)
                    or not any(leg.x <= 0 or leg.r < 0 for leg in legs)):
                continue
            name, sides, r, x = f"transformer {self.numbers[star]}", [], [], []
            for leg in legs:
                if leg.name in self.options["groups"]:
                    raise ValueError(f"groups: {leg.name!r} is a winding of {name!r}. All of its windings are grounded "
                                     "wyes")
                inward = leg.ends[1] == star  # the ratio acts at the start, the impedance belongs to the end
                side, scale = 0 if inward else 1, 1.0 if inward else leg.ratio ** 2
                volts = self.volts[leg.ends[side]] * (leg.ratio if inward else 1 / leg.ratio)
                sides.append((leg, side, volts, leg.shift if inward else -leg.shift))
                r.append(leg.r * scale)
                x.append(leg.x * scale)
            for k, own in enumerate(r):
                if own < 0:  # leave the losses between this winding and each of the others as they are
                    r = [0.0 if j == k else other + own for j, other in enumerate(r)]
            amps = np.vstack([np.eye(len(legs) - 1), -np.ones(len(legs) - 1)])  # those of all windings add up to zero
            if not self.named("leave_out", name):
                if min(r) < 0 or np.linalg.eigvalsh(amps.T @ np.diag(x) @ amps)[0] < 1e-6:  # their energy is x i^2 / 2
                    self.refuse(name, NEGATIVE)
                else:
                    outer = _numbered([str(self.numbers[leg.ends[side]]) for leg, side, *_ in sides])
                    self.windings(name, [(self.end(leg, side), volts, angle, bus)
                                         for (leg, side, volts, angle), bus in zip(sides, outer)],
                                  list(map(complex, r, x)), "windings that meet at a bus of the case")
            self.branches = [branch for branch in self.branches if branch not in legs]
            self.live[star] = False

    # -------------------------------------------------------------------- loads and generators
    def loads(self, given, dynamics):
        """Loads and shunts as impedances, composite loads or data centers. What feeds power in is an inverter.

        ``given`` is data for all loads, or data by bus number or by bus number and ID. ``dynamics`` can have some for
        the others.
        """
        charging, odd = np.zeros(len(self.numbers)), []  # the first one of transformers, in per unit
        for branch in self.branches:
            if branch.transformer and branch.name not in self.options["leave_out"]:
                charging[branch.ends[0]] += branch.b / 2 / branch.ratio ** 2
                charging[branch.ends[1]] += branch.b / 2
        for k in np.flatnonzero(self.live):
            bus, nodes, volts, vm = self.numbers[k], self.nodes(k), self.volts[k], self.vm[k]
            p, q, g, b = self.case.bus[k, [PD, QD, GS, BS]] * 1e6
            p, g, b = p + min(g, 0.0) * vm ** 2, max(g, 0.0), b + charging[k] * self.va
            groups, meant = self.alike(k, p, q, given, dynamics)
            names = _numbered([f"{'data center' if isinstance(data, DataCenter) else 'load'} {bus}"
                               for data in groups])
            for name, watts, var, at, data in (*((name, *powers, vm, data) for name, (data, powers) in zip(
                    names, groups.items())), (f"shunt {bus}", g, -b, 1.0, None)):
                if not (watts or var) or self.named("leave_out", name):
                    continue
                if data is not None and watts > 0 and data not in meant and abs(var) > watts:
                    odd.append(name)
                elif data is not None and watts > 0:
                    add = self.net.add_data_center if isinstance(data, DataCenter) else self.net.add_composite_load
                    add(name, nodes, p_w=watts, q_var=var, rated_v=volts, v_pu=float(at), frequency_hz=self.hertz,
                        model=data)
                    self.composite[k].append(name)
                    continue
                if watts < 0:
                    self.net.add_grid_following_inverter(name, nodes, rated_va=self.converter(k, watts, var),
                                                         rated_v=volts, frequency_hz=self.hertz, p_w=-watts,
                                                         q_var=-var)
                    continue
                parts = self.shunt(name, nodes, *(np.array([watts, -var]) / (at * volts) ** 2))
                self.assemble(name, f"Z {name:<8} {','.join(nodes)}  {watts / 1e6:.4g} MW and {var / 1e6:.4g} Mvar at "
                              f"{at * volts / 1e3:.4g} kV", {f"{name}.{phase}": own
                                                             for phase, own in zip(PHASES, parts)})
        if odd:
            warnings.warn(f"{self.case.name}: {', '.join(odd[:5])}{', ...' if len(odd) > 5 else ''} "
                          f"{'stays an impedance' if len(odd) == 1 else 'stay impedances'}, because the reactive "
                          "power is larger than the active one. A composite load cannot represent that", stacklevel=3)

    def alike(self, k, p, q, given, dynamics):
        """Active and reactive power of the loads at a bus, those with the same data together.

        Data are a CMLD or a DataCenter, or None for an impedance. The second result has those that the user has
        given for this bus.
        """
        bus = self.numbers[k]
        if isinstance(given, LOADS):
            return {given: (p, q)}, ()
        own = {key[1]: data for key, data in given.items() if key != bus and isinstance(key, tuple) and key[0] == bus}
        if bus in given and not own:
            if given[bus] is not None and not p > 0:
                raise ValueError(f"loads: there is no load at bus {bus} that takes active power")
            return {given[bus]: (p, q)}, (given[bus],)
        if not own and (dynamics is None or not dynamics.loads):
            return {None: (p, q)}, ()
        groups, rest, single = {}, p - self.case.bus[k, PD] * 1e6, self.case.loads_at(k)
        if rest:  # a negative conductance, which belongs to no load
            groups[None] = rest, 0.0
        for ident, data in own.items():
            if data is not None and not any(load.ident == ident and load.p_mw > 0 for load in single):
                raise ValueError(f"loads: there is no load {ident!r} at bus {bus} that takes active power")
        for load in single:
            if load.ident in own or bus in given:
                data = own.get(load.ident, given.get(bus))
            else:
                data = dynamics and dynamics.load(bus, load.ident, load.area, load.zone, load.owner)
            watts, var = groups.get(data, (0.0, 0.0))
            groups[data] = watts + load.p_mw * 1e6, var + load.q_mvar * 1e6
        return groups, (*own.values(), given.get(bus))

    def generators(self, machines, inverters, source_z, dynamics):
        """Voltage sources, synchronous generators and inverters with the powers and voltages of the power flow."""
        case, units, moved = self.case, defaultdict(list), []
        names = _numbered([f"generator {int(bus)}" for bus in case.gen[:, GEN_BUS]])
        for row, name in enumerate(names):
            k = self.place[int(case.gen[row, GEN_BUS])]
            if case.gen[row, GEN_STATUS] > 0 and self.live[k]:
                units[k].append((row, name, self.named("leave_out", name)))
        for option, given in (("machines", machines), ("inverters", inverters)):
            for bus in given:
                if self.place.get(bus) not in units:
                    raise ValueError(f"{option}: no generator is in service at bus {bus}")
        for bus in machines.keys() & inverters.keys():
            raise ValueError(f"bus {bus} is in machines and in inverters")
        kinds = self._kinds(units, machines, inverters, dynamics)
        leads = self._leaders(units, kinds)

        for k, own in units.items():
            bus, rows = self.numbers[k], [row for row, *_ in own]
            total = self.given[k] + complex(*case.bus[k, [PD, QD]]) * 1e6
            power = case.gen[rows, PG] * 1e6
            power[0] += total.real - power.sum()  # at a reference bus the first one gives the rest
            most = case.gen[rows, PMAX] * 1e6
            size = np.max([self.base(rows), np.where(most < UNLIMITED * 1e6, most, 0), np.abs(power)], 0)
            reactive = total.imag * size / size.sum()
            size = size * max(1.0, (np.abs(power + 1j * reactive) / size).max())  # all alike, so that the shares stay
            if dynamics is not None:
                solved = case.gen[rows, QG] * 1e6
                if abs(total.imag - solved.sum()) <= SOLVED * size.sum():
                    reactive = solved + (total.imag - solved.sum()) * size / size.sum()
            for (row, name, absent), p, q, va in zip(own, power, reactive, size):
                if absent:
                    continue
                kind, given, known = kinds[row]
                data = dict(rated_va=self.base([row])[0] if known else va, rated_v=self.volts[k],
                            frequency_hz=self.hertz)
                if kind == "inverter":
                    data |= dict(p_w=p, q_var=q) if known else dict(rated_va=max(va, self.converter(k, p, q)), p_w=p,
                                                                    q_var=q)
                    self.net.add_grid_following_inverter(name, self.nodes(k), **{**data, **given})
                    moved += self.enough(name, k, complex(p, q)) if known else []
                elif kind == "machine":
                    data |= dict(p_w=None if name in leads else p, v_pu=self.vm[k], angle_deg=self.angle[k])
                    if known:  # those at one bus share their reactive power by what each adds to its voltage here
                        data |= {**UNTOLD, **self.inside(row, given), "v_pu": self.vm[k] + SHARE * q / data["rated_va"]}
                    else:
                        data = {**TYPICAL, **data, "exciter": SEXS(),
                                "governor": TGOV1(vmax_pu=TURBINE) if p > 0 else None}
                    self.net.add_synchronous_generator(name, self.nodes(k), **{**data, **given})
                    if known:
                        machine = self.net._controlled[name].model
                        volts = float(self.vm[k])
                        amps = complex(p, -q) / float(machine._va * volts)
                        moved += [f"{name}: {what}" for what in machine.make_room(volts, amps)]
                else:
                    self.source(name, k, complex(p, q), self.behind(row, va, source_z, known) * self.volts[k] ** 2)
        if moved:
            warnings.warn(f"{case.name}: the power flow lies outside some limits in the dynamic data, so they were "
                          f"moved. {'; '.join(moved)}", stacklevel=3)

    def _kinds(self, units, machines, inverters, dynamics):
        """What each generator becomes, its data, and whether they come from a file, by its row in the case."""
        kinds, missing, names = {}, [], self.case.units()
        for k, own in units.items():
            for row, _, absent in own:
                bus, unit = self.numbers[k], _unit(*names[row])
                machine, inverter, source = (None, None, False) if dynamics is None else (
                    dynamics.machines.get(unit), dynamics.inverters.get(unit), unit in dynamics.sources)
                if bus in inverters:
                    kinds[row] = "inverter", {**(inverter or {}), **inverters[bus]}, inverter is not None
                elif bus in machines and (machine is not None or inverter is None and not source or machines[bus]):
                    kinds[row] = "machine", {**(machine or {}), **machines[bus]}, machine is not None
                elif machine is not None:
                    kinds[row] = "machine", machine, True
                elif inverter is not None:
                    kinds[row] = "inverter", inverter, True
                else:
                    kinds[row] = "source", {}, source
                    if not (dynamics is None or source or absent):
                        missing.append(f"{unit[1]!r} at bus {bus}")
        if missing:
            raise ValueError(f"dynamics: there are no data for {len(missing)} generators in service: unit "
                             f"{', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''}. With machines='typical' "
                             "they get typical data, and at buses named in inverters they keep their powers")
        return kinds

    def inside(self, row, given):
        """What the data of a machine leave to the case: its resistance, and the reactances of a classical one."""
        z = None if self.case.gen_z_pu is None else self.case.gen_z_pu[row]
        if "xd_pu" in given:
            return dict(ra_pu=0.0 if z is None else z.real)
        if z is None or z.imag <= 0:
            bus, name = self.case.units()[row]
            raise ValueError(f"dynamics: unit {name!r} at bus {bus} is a GENCLS, so the case has to tell its reactance "
                             "(ZX in a RAW file)")
        x = z.imag  # a field winding whose flux stays constant, and no dampers
        return dict(ra_pu=z.real, xd_pu=2 * x, xq_pu=x, xd1_pu=x, xd2_pu=x, xq2_pu=x, xl_pu=x / 2, td10_s=math.inf,
                    td20_s=1.0, tq20_s=1.0)

    def enough(self, name, k, power):
        """Raise the current limit of an inverter if it is in the way of the power flow. Return what has changed."""
        data, volts = self.net._controlled[name], self.vm[k] * math.sqrt(2 / 3) * self.volts[k]
        amps = (1 + BESIDE) * abs(2 / 3 * power.conjugate() / volts + data.shunt * volts)
        if amps <= data.limit:
            return []
        self.net._controlled[name] = replace(data, limit=amps)
        return [f"{name}: current limit from {data.limit / data.amps:.4g} to {amps / data.amps:.4g}"]

    def _leaders(self, units, kinds):
        """In every island without a voltage source, the machine that gives what the others leave."""
        anchor, first = _classify_buses(self.case)[3], {}
        for k, own in units.items():
            reference = anchor[k] == k
            for order, (row, name, absent) in enumerate(own):
                if absent:
                    rank = 0 if reference else None  # something of the user sets the frequency in its place
                else:
                    rank = dict(inverter=None, source=0, machine=1 if reference else 2)[kinds[row][0]]
                here = first.setdefault(anchor[k], [])
                if rank is not None:
                    here.append((rank, k, order, name))
        for k, found in first.items():
            if not found:
                raise ValueError("inverters: only grid-following inverters feed the part of the network with bus "
                                 f"{self.numbers[k]}. One generator there has to be a voltage source or a machine")
        return {min(found)[3] for found in first.values()}

    def base(self, rows):
        """Base power of generators in VA. As in MATPOWER, zero stands for the base of the case."""
        own = self.case.gen[rows, MBASE] * 1e6
        return np.where(own > 0, own, self.va)

    def converter(self, k, p, q):
        """Rating with which an inverter can deliver this power. At a low voltage that takes a larger current."""
        return abs(complex(p, q)) / min(self.vm[k], 1.0)

    def behind(self, row, va, source_z, meant=False):
        """Impedance of a voltage source in per unit, over the power to which it refers.

        PSS/E fills in j if a file has none. ``meant`` tells that dynamic data make the generator a source behind it.
        """
        if source_z is not None:
            return source_z / va
        known = self.case.gen_z_pu
        if known is not None and known[row].imag > 0 and (meant or known[row] != 1j):
            return known[row] / self.base(row)
        return SOURCE_Z / va

    def source(self, name, k, power, z):
        """A voltage source behind an impedance that delivers this power at the voltage of the power flow."""
        v = self.vm[k] * self.volts[k] / math.sqrt(3) * cmath.exp(1j * math.radians(self.angle[k]))
        emf, currents, nodes = v + z * (power / 3 / v).conjugate(), {}, self.nodes(k)
        for phase, node, turn in zip(PHASES, nodes, (0, -120, 120)):
            wave = sine(math.sqrt(2) * abs(emf), self.hertz, math.degrees(cmath.phase(emf)) + turn)
            self.net.add_voltage_source(f"{name}:emf {phase}", f"{name}:{phase}", "0", wave, r_series=z.real or None)
            coil = self.add(f"{name}:L {phase}", "L", f"{name}:{phase}", node, z.imag / self.w)
            currents[f"{name}.{phase}"] = [(coil, 1)]
        self.assemble(name, f"V {name:<8} {','.join(nodes)}  {math.sqrt(3) * abs(emf) / 1e3:.4g} kV behind "
                      f"{z.real:.4g} + {z.imag:.4g}j ohm", currents, [f"{name}:emf {phase}" for phase in PHASES])


def _by_bus(option, given, typical=()):
    """Data of generators by bus number, from a mapping or from bus numbers alone.

    ``typical`` has the buses for which the word of this name stands.
    """
    if isinstance(given, str):
        if given != "typical" or option != "machines":
            raise ValueError(f"{option}: expected bus numbers" + " or 'typical'" * (option == "machines")
                             + f", not {given!r}")
        given = typical
    pairs = given.items() if isinstance(given, Mapping) else ((bus, {}) for bus in (() if given is None else given))
    return {int(bus): dict(data) for bus, data in pairs}


def _names(given):
    return {given} if isinstance(given, str) else set(given)


def to_circuit(case: Case, *, frequency_hz=None, dynamics=None, machines=None, inverters=None, loads=None,
               groups=None, breakers=(), leave_out=(), base_kv=None, waves_from_s=50e-6,
               zero_sequence=(3.0, 3.0, 0.6), source_z_pu=None, flow=None) -> Circuit:
    """Build a three-phase circuit from a power flow case.

    The nodes of bus 16 are ``"16a"``, ``"16b"`` and ``"16c"``. Elements have names such as
    ``"line 16-17"``, ``"transformer 2-30"``, ``"load 16"``, ``"shunt 9"`` and ``"generator 30"``.
    If a name would occur more than once, as with parallel lines, each has a number at its end, such
    as ``"line 7-8 2"``. A run with ``start="steady"`` begins at the operating point of the power
    flow.

    Parameters
    ----------
    frequency_hz : float, optional
        Rated frequency. A case from a PSS/E file has it, others need it here.
    dynamics : Dynamics, optional
        Data of the generators and loads from a DYR file, see :func:`load_psse_dyr`. Every generator in
        service needs some, unless ``machines`` or ``inverters`` has its bus. If the power flow lies outside
        a limit of a control, the limit moves there, and a warning tells it. A load without data stays an
        impedance.
    machines : "typical", or data by bus number, optional
        By default every generator is a voltage source behind an impedance. With ``"typical"`` all
        are synchronous generators with typical data of a steam turbine, an exciter SEXS and a
        governor TGOV1, except those in ``inverters``. A dictionary such as
        ``{30: {"inertia_s": 4.2}, 31: {}}`` does this for some buses. It gives data of
        :meth:`qtransient.Circuit.add_synchronous_generator` that replace typical ones, or those of
        ``dynamics``.
    inverters : data by bus number, or bus numbers, optional
        Generators that are grid-following inverters instead. They keep the active and reactive
        power of the power flow. A dictionary gives data of
        :meth:`qtransient.Circuit.add_grid_following_inverter`.
    loads : CMLD or DataCenter, or data by bus number, optional
        By default loads are impedances. With ``qt.CMLD()`` each load that takes active power becomes a
        composite load with these data, see :meth:`qtransient.Circuit.add_composite_load`. Only those whose
        reactive power is larger than the active one stay impedances, and a warning names them. A dictionary
        such as ``{16: qt.CMLD(), 20: qt.DataCenter()}`` gives data to some buses, and None stands for an
        impedance. The key ``(16, "DC")`` is the load with this ID, see :meth:`Case.with_load`. A
        ``qt.DataCenter()`` gets a name such as ``"data center 20"``, see
        :meth:`qtransient.Circuit.add_data_center`. The dictionary comes before ``dynamics``.
    groups : dict, optional
        Vector groups of transformers, such as ``{"transformer 2-30": "YNd1"}``. By default both
        sides are grounded wyes, which also pass the zero sequence.
    breakers : names, optional
        Lines and transformers that get closed switches at both ends. Those of ``"line 16-17"`` are
        ``"breaker line 16-17.start.a"`` to ``"breaker line 16-17.end.c"``.
    leave_out : names, optional
        Elements that the circuit does not get, so that you can add your own ones there. The power
        flow still contains them.
    base_kv : float, optional
        Voltage between phases of the buses for which the case has none.
    waves_from_s : float or None
        A line on which a wave needs at least this time from one end to the other becomes a line
        with travelling waves. The time step of a run must not be longer. Shorter lines are pi
        sections. None makes all lines pi sections.
    zero_sequence : three floats
        Resistance, inductance and capacitance of a line in the zero sequence, as multiples of
        those in the positive sequence.
    source_z_pu : complex, optional
        Impedance of the voltage sources in per unit of the rating of the generator. By default
        that of a PSS/E file, or 0.002 + 0.2j.
    flow : PowerFlowResult, optional
        Solution of the power flow. By default :func:`newton_power_flow` finds it.

    The function changes nothing in the case. docs/case_to_circuit.md has the models, the checks
    and the limits.
    """
    hertz = case.frequency_hz if frequency_hz is None else float(frequency_hz)
    if hertz is None or not 0 < hertz < math.inf:
        raise ValueError(f"{case.name}: give the rated frequency with frequency_hz, for example 60")
    zero = tuple(float(value) for value in zero_sequence)
    if len(zero) != 3 or not all(0 < value < math.inf for value in zero) or zero[2] > 1:
        raise ValueError("zero_sequence needs three positive numbers, for resistance, inductance and capacitance. The "
                         "last one is at most 1")
    if waves_from_s is not None and not 0 < waves_from_s < math.inf:
        raise ValueError("waves_from_s must be a positive time in seconds, or None")
    if not isinstance(dynamics, (Dynamics, type(None))):
        raise TypeError(f"dynamics: expected what load_psse_dyr gives, not {dynamics!r}")
    if source_z_pu is not None:
        source_z_pu = complex(source_z_pu)
        if not (source_z_pu.real >= 0 and source_z_pu.imag > 0 and cmath.isfinite(source_z_pu)):
            raise ValueError("source_z_pu needs a positive reactance and no negative resistance")
    inverters = _by_bus("inverters", inverters)
    others = {*case.bus[case.bus[:, BUS_TYPE] == NONE, BUS_I], *inverters}
    machines = _by_bus("machines", machines, set(case.gen[case.gen[:, GEN_STATUS] > 0, GEN_BUS]) - others)
    if not isinstance(loads, LOADS):
        if not isinstance(loads, (Mapping, type(None))) or not all(
                isinstance(data, (*LOADS, type(None))) for data in (loads or {}).values()):
            raise TypeError("loads: expected a qtransient.CMLD, a qtransient.DataCenter or a dictionary with one by "
                            f"bus number, not {loads!r}")
        loads = {(int(key[0]), str(key[1]).strip()) if isinstance(key, tuple) else int(key): data
                 for key, data in (loads or {}).items()}
        for bus in {key[0] if isinstance(key, tuple) else key for key in loads} - set(
                case.bus[case.bus[:, BUS_TYPE] != NONE, BUS_I]):
            raise ValueError(f"loads: there is no bus {bus} in service")
    if flow is None:
        flow = newton_power_flow(case)
        if not flow.converged:
            flow = newton_power_flow(case, flat_start=True)
    if not np.array_equal(flow.bus, case.bus[:, BUS_I]):
        raise ValueError("flow must be the solution of this case")
    if not flow.converged:
        raise ValueError(f"{case.name}: the power flow does not converge, so there is no operating point")

    made = _Converter(case, flow, hertz, base_kv, dict(groups=dict(groups or {}), breakers=_names(breakers),
                                                       leave_out=_names(leave_out)))
    made.turn()
    made.star_points()
    for branch in made.branches:
        if branch.transformer:
            made.transformer(branch)
        else:
            made.line(branch, zero, waves_from_s)
    made.loads(loads, dynamics)
    made.generators(machines, inverters, source_z_pu, dynamics)
    made.check_names()
    made.expect()
    return made.net
