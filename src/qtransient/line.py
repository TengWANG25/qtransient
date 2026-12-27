"""Transmission lines with travelling waves, from their data per kilometre.

A wave that leaves one end of a line reaches the other end one travel time later.
At each end the line therefore looks like a resistor to ground in parallel with a
current source whose value was fixed one travel time ago (Dommel, 1969):

    i(t) = v(t) / z + j(t)

A quarter of the resistance r sits at each end and half of it in the middle. With
the surge impedance zc and the travel time tau this gives

    z = zc + r / 4,   h = (zc - r / 4) / z
    w(t) = v(t) / z + h i(t)                                      at both ends
    j(t) = -(1 + h) / 2 w'(t - tau) - (1 - h) / 2 w(t - tau)      w' at the other end

Three conductors are taken as fully transposed. Then the mean of the three phases
travels with the data of the zero sequence and the rest with those of the positive
sequence, independently of each other.

:class:`Lines` holds all lines of a circuit, :class:`Waves` what travels on them
during one run. docs/line.md has the use, the checks and the limits.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ._sparse import csr, on_diagonal, stack

#: Speed of light in km/s, the upper limit for a wave on a line.
LIGHT = 299792.458


@dataclass(frozen=True)
class Line:
    """One line of a circuit. The last three have a value for the positive and one for the zero sequence."""

    label: str  # one line for Circuit.summary
    conductors: tuple  # names of its elements
    currents: tuple  # names of the reported currents, first those at the start, then those at the end
    travel_s: tuple
    surge_ohm: tuple
    resistance_ohm: tuple


def _values(name, label, given, conductors, positive):
    """One number for a single conductor, two for three phases."""
    values = [float(value) for value in np.atleast_1d(given)]
    needed = 1 if conductors == 1 else 2
    if values == [0.0]:
        values *= needed
    if len(values) != needed:
        raise ValueError(f"{name}: {label} needs " + ("one number" if needed == 1 else
                         "two numbers, one for the positive and one for the zero sequence"))
    if not all(math.isfinite(value) and (value > 0 or (value == 0 and not positive)) for value in values):
        raise ValueError(f"{name}: {label} must be finite and {'positive' if positive else 'not negative'}")
    return values


def add(circuit, name, start, end, *, length_km, r_ohm_per_km, l_h_per_km, c_f_per_km) -> None:
    """Add a line. See Circuit.add_line."""
    from .circuit import Element, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    first, last = ((given,) if isinstance(given, str) else tuple(given) for given in (start, end))
    n = len(first)
    if n not in (1, 3) or len(last) != n or not all(isinstance(node, str) and node for node in first + last):
        raise ValueError(f"{name}: start and end need one node name each, or three for phases a, b and c")
    if any(a == b or (is_ground(a) and is_ground(b)) for a, b in zip(first, last)):
        raise ValueError(f"{name}: both ends of a conductor are on the same node")
    km, = _values(name, "length_km", length_km, 1, True)

    travel, surge, ohms = [], [], []
    data = (_values(name, "r_ohm_per_km", r_ohm_per_km, n, False), _values(name, "l_h_per_km", l_h_per_km, n, True),
            _values(name, "c_f_per_km", c_f_per_km, n, True))
    for which, r, l, c in zip(("",) if n == 1 else (" of the positive sequence", " of the zero sequence"), *data):
        speed = 1 / math.sqrt(l) / math.sqrt(c)
        travel.append(km / speed)
        surge.append(math.sqrt(l) / math.sqrt(c))
        ohms.append(km * r)
        hint = "Check that l_h_per_km is in H and c_f_per_km in F, both per kilometre"
        if speed > 1.001 * LIGHT:
            raise ValueError(f"{name}: waves{which} would travel at {speed:.3g} km/s, faster than light. {hint}")
        if speed < 0.01 * LIGHT:
            warnings.warn(f"{name}: waves{which} travel at only {speed:.3g} km/s. {hint}",
                          RuntimeWarning, stacklevel=3)
        if ohms[-1] > surge[-1]:
            raise ValueError(f"{name}: the resistance{which} is {ohms[-1]:.4g} ohm, more than the surge impedance of "
                             f"{surge[-1]:.4g} ohm. Split the line into shorter ones in series")

    phases = ("",) if n == 1 else (".a", ".b", ".c")
    conductors = tuple(name + phase for phase in phases)
    currents = tuple(f"{name}.{side}{phase}" for side in ("start", "end") for phase in phases)
    taken = circuit._names & {name, *conductors, *currents}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")
    for conductor, a, b in zip(conductors, first, last):
        circuit._add(Element(conductor, "W", a, b))
    circuit._names |= {name, *currents}
    circuit._lines[name] = Line(
        f"{name:<8} {','.join(first)} -> {','.join(last)}  {km:g} km, "
        f"{' and '.join(f'{1e3 * t:.4g}' for t in travel)} ms, {' and '.join(f'{z:.4g}' for z in surge)} ohm",
        conductors, currents, *(tuple(values * (3 - len(values))) for values in (travel, surge, ohms)))


class Lines:
    """All lines of a circuit, by terminal: one for each conductor at each end.

    Waves come as one vector: the positive sequence at all terminals, then the
    zero sequence. A single conductor has only a mean, so only its second half
    counts.
    """

    def __init__(self, circuit, index, ground):
        ends = {el.name: (el.n1, el.n2) for el in circuit.elements if el.kind == "W"}
        self.names, self.currents = list(circuit._lines), []
        nodes, other, group, data = [], [], [], []
        for k, line in enumerate(circuit._lines.values()):
            n, first = len(line.conductors), len(nodes)
            for side in (0, 1):
                nodes += [index(ends[conductor][side]) for conductor in line.conductors]
                other += [first + (1 - side) * n + phase for phase in range(n)]
                group += [2 * k + side] * n
            self.currents += line.currents
            data += [(line.travel_s, line.surge_ohm, line.resistance_ohm)] * (2 * n)
        self.nodes, self.other, self.group = (np.array(x, dtype=int) for x in (nodes, other, group))
        self.travel, self.surge, ohms = np.array(data).transpose(1, 2, 0)
        surge, z = self.surge, self.surge + ohms / 4
        self.h = (surge - ohms / 4) / z

        size = len(nodes)
        ones, order = np.ones(size), np.arange(size)
        members = np.bincount(self.group)
        member = csr(ones, order, self.group, (size, members.size))
        mean = member @ on_diagonal(1 / members) @ member.T
        split = on_diagonal(ones) - mean, mean
        through = [on_diagonal(1 / z[s]) @ split[s] for s in (0, 1)]
        #: Terminal voltages from all node voltages, ground last.
        self.at = csr(ones, order, self.nodes, (size, ground + 1))
        #: Currents v / z into the terminals from their voltages, and the same at the nodes without ground.
        self.y = _matrix(through[0] + through[1])
        self.conductance = (self.at.T @ (through[0] + through[1]) @ self.at).tocsr()[:-1, :-1]
        #: Waves that leave the terminals, from their voltages and currents.
        self.from_v = _matrix(stack([part] for part in through))
        self.from_i = _matrix(stack([on_diagonal(self.h[s]) @ split[s]] for s in (0, 1)))

    def into_nodes(self, i):
        """Sum of the terminal currents at every node, ground last."""
        return np.bincount(self.nodes, i, minlength=self.at.shape[1])

    def between(self, alike, apart):
        """Matrix from the voltages at the terminals to currents into them.

        ``alike`` and ``apart`` are the currents, as shares of v / z, for equal and for
        opposite voltages at both ends of a line. They have the shape of ``travel``.
        """
        total, size = 0, self.travel.shape[1]
        for s, (own, other) in enumerate(zip((alike + apart) / 2, (alike - apart) / 2)):
            through = sp.csr_array(self.from_v)[s * size:(s + 1) * size]  # v / z of this sequence
            total = total + on_diagonal(own) @ through + on_diagonal(other) @ through[self.other]
        return total.tocsr()

    def constant(self):
        """The lines at constant voltages: conductances between their ends, capacitances of their ends to ground, and
        the inductance of the conductors without resistance, by terminal and zero for all others. The conductances
        leave these conductors out."""
        perfect = (self.h == 1).all(axis=0)
        loss = np.where(perfect, np.inf, np.maximum(1 - self.h, 1e-9))  # r / (2 z)
        half = self.travel / (1 + self.h)  # half of the capacitance, times z
        return (self.between(np.zeros(loss.shape), 1 / loss), self.between(half, half),
                np.where(perfect, self.travel[0] * self.surge[0], 0.0))


def _matrix(m):
    """Small matrices multiply faster if they are dense."""
    return m.toarray() if m.shape[1] <= 60 else m.tocsr()


class Waves:
    """What travels on the lines during one run.

    A ring keeps the samples of w, see the top of this module, for the longest
    travel time. Between two samples w is taken as linear. Before t = 0 it is zero.
    """

    def __init__(self, lines, dt, steps):
        self.lines = lines
        delay = lines.travel / dt
        if (delay < 1 - 1e-9).any():
            short = lines.names[lines.group[delay.min(axis=0).argmin()] // 2]
            raise ValueError(f"a wave crosses line {short!r} in {lines.travel.min():.4g} s, which is less than the "
                             f"time step of {dt:.4g} s. Use a shorter time step, or model a short line with "
                             "inductors and capacitors")
        self.delay = np.clip(delay, 1.0, steps + 1.0)  # later waves do not arrive during this run
        self.length, self.size = math.ceil(self.delay.max()) + 2, self.delay.size
        self.kept = np.zeros((2 * self.length, self.size))  # every sample twice, so that no index wraps around
        self.last = 0
        self.full_step = self._recipe(1.0)

    def _recipe(self, ahead):
        """Where j finds its four parts w for a time this many steps after the last sample, and their weights."""
        lines, place = self.lines, np.arange(self.size).reshape(2, -1)
        at = np.minimum(ahead - self.delay, 0.0)
        after = np.ceil(at)
        share = after - at  # of the sample before
        row = (self.length + after.astype(int)) * self.size + place
        far, near = -(1 + lines.h) / 2, -(1 - lines.h) / 2
        other = lines.other
        return (np.concatenate((row[:, other], row[:, other] - self.size, row, row - self.size)),
                np.concatenate((far * (1 - share[:, other]), far * share[:, other], near * (1 - share), near * share)))

    def arriving(self, x):
        """Current sources j at the terminals at the time x dt, up to one step after the last sample."""
        ahead = x - self.last
        place, weight = self.full_step if abs(ahead - 1) < 1e-9 else self._recipe(ahead)
        return (weight * self.kept.take(place + self.last % self.length * self.size)).sum(axis=0)

    def leaving(self, v, i):
        """The waves w that leave the terminals, from their voltages and currents."""
        return self.lines.from_v @ v + self.lines.from_i @ i

    def steady(self, turn):
        """Matrix from the voltages at the terminals to the currents into them, if all turn by this angle per step."""
        h, whole = self.lines.h, np.floor(self.delay)
        late = np.exp(-1j * turn * whole) * (1 - (self.delay - whole) * (1 - np.exp(-1j * turn)))  # as in _recipe
        return self.lines.between((1 - late) / (1 + late * h), (1 + late * h) / (1 - late * h * h))

    def precede(self, turn, v, i):
        """Add the waves of a steady state to the samples up to t = 0, from node voltages and terminal currents."""
        steps = np.arange(1 - self.length, 1)
        w = self.leaving(self.lines.at @ v, i)
        past = (np.exp(1j * turn * steps)[:, None] * w).real
        self.kept[steps % self.length] += past
        self.kept[steps % self.length + self.length] += past

    def record(self, step, w):
        """Keep the waves of a new sample."""
        self.last = step
        self.kept[step % self.length::self.length] = w

    def correct(self, step, w):
        """Add to a sample that is kept."""
        self.kept[step % self.length::self.length] += w
