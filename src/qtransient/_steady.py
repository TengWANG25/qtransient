"""Steady state in which a run can begin, for ``simulate(..., start="steady")``.

Every source is taken as it was before t = 0: a sine, a constant or a sum of both, for
ever. The network is linear, so every frequency has a solution of its own, and these add
up. Below a complex number z stands for the quantity Re(z exp(j w t)).

The samples of a run obey the trapezoidal rule instead of the differential equations. At
samples that are h apart this rule turns a derivative into a product with

    j (2 / h) tan(w h / 2)    instead of    j w.

The solution here uses this factor for inductors and capacitors, and for lines the same
interpolation between samples as a run. So the run goes on from it without any transient,
and a run from rest approaches the same samples.

For constant sources inductors are short circuits and capacitors open ones. Their currents
and voltages then follow from charge and energy, see :func:`_constant`.

Motors, generators and inverters are not linear. :mod:`qtransient._operating` finds the
point at which they work.

docs/steady_start.md has the use, the checks and the limits.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ._sparse import csr, on_diagonal
from .sources import as_waveform

#: Largest share by which a source may differ at t = 0 from what it was before.
AGREE = 1e-6
#: Shares of the largest voltage and of all currents that count as rounding errors.
ROUNDED = 1e-9


def _before(name, waveform) -> dict:
    """Frequencies in Hz and phasors of a source before t = 0."""
    known = getattr(waveform, "_phasors", None)
    if known is not None:
        return known
    earlier, phasors = getattr(waveform, "before_start", ()), {}
    for part in earlier if isinstance(earlier, (list, tuple)) else [earlier]:
        for hertz, phasor in getattr(as_waveform(part), "_phasors", {None: 0}).items():
            phasors[hertz] = phasors.get(hertz, 0) + phasor
    if not phasors or None in phasors:
        raise ValueError(
            f"{name}: start='steady' has to know this source before t = 0. Make it with qtransient.sine, constant or "
            "step. If it is a function of your own, give the function an attribute that tells what it was before, "
            "for example source.before_start = qtransient.sine(325, 50)")
    now, was = float(waveform(0.0)), sum(phasor.real for phasor in phasors.values())
    if not abs(now - was) <= AGREE * sum(map(abs, phasors.values())):
        raise ValueError(f"{name}: the source is {now:.6g} at t = 0, but before_start gives {was:.6g} there. Let it "
                         "change after t = 0")
    return phasors


class Sources:
    """All sources as they were before t = 0.

    ``ideal``, ``series`` and ``currents`` are the waveforms of the ideal voltage sources, of
    those with a series resistance and of the current sources, in the order of ``net``.
    """

    def __init__(self, net, ideal, series, currents):
        self.net = net
        self.kinds = [[_before(name, wf) for (name, *_), wf in zip(rows, waveforms)]
                      for rows, waveforms in ((net.ideal_v, ideal), (net.norton, series), (net.isrc, currents))]
        self.hertz = sorted({hertz for kind in self.kinds for source in kind
                             for hertz, phasor in source.items() if phasor})

    def at(self, hertz):
        """Values of the three kinds at one frequency: complex phasors, or real numbers at zero."""
        return [np.array([source.get(hertz, 0) for source in kind], dtype=complex if hertz else float)
                for kind in self.kinds]

    def into_nodes(self, given):
        """Currents of these sources into every node, ground last."""
        _, emf, amps = given
        drive = np.zeros(len(self.net.nodes) + 1, dtype=emf.dtype)
        for (_, plus, minus, _, ohm, _), value in zip(self.net.norton, emf):
            drive[plus] += value / ohm
            drive[minus] -= value / ohm
        for (_, plus, minus, _), value in zip(self.net.isrc, amps):
            drive[minus] += value
            drive[plus] -= value
        return drive


def steady_sample(net, dt, y_r, waves, sources, devices=()):
    """Voltages and currents at t = 0 in steady state.

    ``y_r`` has the conductances of resistors, switches and diodes and is zero for all other
    branches. ``waves`` gets the waves that travel on the lines at t = 0, if there are lines.
    ``devices`` are the motors, generators and inverters at work, see :mod:`qtransient._operating`.

    Return the node voltages with ground last, the branch currents without what sources in the
    branches add, the values of the three kinds of sources and the currents into the lines.
    """
    n = len(net.nodes)
    v, ib, iw = np.zeros(n + 1), np.zeros(len(net.br_names)), np.zeros(0 if waves is None else len(net.lines.nodes))
    for hertz in sources.hertz:
        if 2 * math.pi * hertz * dt >= math.pi:
            raise ValueError(f"the time step of {dt:.4g} s is too long for a source of {hertz:g} Hz")
    parts, drained = [], np.zeros(n + 1)  # voltages that turn alike, and constant currents that devices take
    if devices:
        from ._operating import find

        try:
            parts, drained = find(net, dt, y_r, waves, sources, devices)
        except (RuntimeError, ArithmeticError):
            raise _resonance("the frequency of the machines and inverters") from None
    done = {hertz for hertz, *_ in parts}
    values = [np.zeros(len(kind)) for kind in sources.kinds]
    for hertz in sources.hertz:
        given = sources.at(hertz)
        values = [total + part.real for total, part in zip(values, given)]
        if hertz and hertz not in done:
            try:
                network = Phasors(net, 2 * math.pi * hertz * dt, y_r, waves)
                parts.append((hertz, network, network.volts(given[0], sources.into_nodes(given))))
            except (RuntimeError, ArithmeticError):
                raise _resonance(f"the {hertz:g} Hz of a source") from None
    found = [(network.turn, volts, *network.currents(volts)) for _, network, volts in parts]
    given = sources.at(0.0)
    drive = sources.into_nodes(given) - drained
    if given[0].any() or drive.any():
        found.append((0.0, *_constant(net, dt, y_r, waves, given[0], drive)))
    for turn, *part in found:
        v, ib, iw = (total + new.real for total, new in zip((v, ib, iw), part))
        if waves is not None:
            waves.precede(turn, part[0], part[2])
    return v, ib, values, iw


def _resonance(where):
    """The error for a singular matrix, or for a solution that is not finite."""
    return ValueError(f"there is no steady state: inductors and capacitors without losses resonate at {where}")


def _incidence(net):
    """Matrix from the node voltages, ground last, to the voltages of the branches."""
    count = len(net.br_names)
    ones, order = np.ones(count), np.arange(count)
    return csr(np.r_[ones, -ones], np.r_[order, order], np.r_[net.br_a, net.br_c], (count, len(net.nodes) + 1))


def _solve(matrix, rhs, factors=None):
    """Solution of a sparse system, corrected once."""
    if not rhs.size:
        return rhs
    factors = splu(matrix.tocsc()) if factors is None else factors
    x = factors.solve(rhs)
    x = x + factors.solve(rhs - matrix @ x)
    if not np.isfinite(x).all():
        raise ArithmeticError("no finite solution")
    return x


class Phasors:
    """The network for voltages and currents that turn by the same angle in every step.

    ``shunt`` is a matrix from the node voltages to further currents out of the nodes, ground last.
    """

    def __init__(self, net, turn, y_r, waves, shunt=None):
        self.net, self.turn = net, turn
        rate = 1j * math.tan(turn / 2)
        y = y_r + rate * np.where(net.is_c, net.br_g, 0.0)
        if net.br_matrix is None:
            self.branches = on_diagonal(y + np.where(net.is_l, net.br_g, 0.0) / rate)
        else:
            coils = on_diagonal(net.is_l.astype(float))
            self.branches = on_diagonal(y) + coils @ net.br_matrix @ coils / rate
        self.inc, self.ends = _incidence(net), None
        matrix = self.inc.T @ self.branches @ self.inc
        if waves is not None:
            self.ends = waves.steady(turn)
            matrix = matrix + net.lines.at.T @ self.ends @ net.lines.at
        if shunt is not None:
            matrix = matrix + shunt
        rows = matrix.tocsr()[net.unknown]
        self.inner, self.outer = rows[:, net.unknown], rows[:, net.known]
        self.factors = splu(self.inner.tocsc())

    def volts(self, known, drive):
        """Node voltages, ground last, from those of the ideal sources and the currents into every node."""
        v = np.zeros(drive.shape, dtype=complex)
        v[self.net.known] = known
        v[self.net.unknown] = _solve(self.inner, drive[self.net.unknown] - self.outer @ v[self.net.known], self.factors)
        return v

    def currents(self, v):
        """Currents of the branches and into the lines."""
        into = np.zeros(0) if self.ends is None else self.ends @ (self.net.lines.at @ v)
        return self.branches @ (self.inc @ v), into


def _joined(count, a, c):
    """Number of groups that these connections make of ``count`` things, and the group of each."""
    return connected_components(csr(np.ones(a.size), a, c, (count, count)), directed=False)


def _constant(net, dt, y_r, waves, volts, drive):
    """The same for constant sources.

    Nodes that inductors connect have one voltage, and resistors carry the currents between
    such groups. A part of the network that only capacitors tie to the rest keeps the charge
    zero. Where inductors alone form a loop, their currents have the least energy. Both is
    what a run from rest leads to.
    """
    n, inc = len(net.nodes), _incidence(net)
    short = net.is_l
    a, c, ease = net.br_a[short], net.br_c[short], net.br_g[short]  # ease = dt / (2 L)
    live = y_r > 0
    ra, rc = net.br_a[live], net.br_c[live]
    through = inc.T @ on_diagonal(y_r) @ inc
    storing = inc.T @ on_diagonal(np.where(net.is_c, dt / 2 * net.br_g, 0.0)) @ inc
    if waves is not None:
        at, (ohmic, charged, henry) = net.lines.at, net.lines.constant()
        through, storing = through + at.T @ ohmic @ at, storing + at.T @ charged @ at
        first = np.flatnonzero(net.lines.other > np.arange(len(net.lines.nodes)))  # one end of every conductor
        lossless, lossy = first[henry[first] > 0], first[henry[first] == 0]
        nodes, other = net.lines.nodes, net.lines.other
        a, c = np.r_[a, nodes[lossless]], np.r_[c, nodes[other[lossless]]]
        ease = np.r_[ease, dt / 2 / henry[lossless]]
        ra, rc = np.r_[ra, nodes[lossy]], np.r_[rc, nodes[other[lossy]]]

    # Voltage of each group of nodes that short circuits join. Ground and ideal sources fix some of them
    count, group = _joined(n + 1, a, c)
    fixed = np.append(net.known, n)
    held, base = np.zeros(count, dtype=bool), np.zeros(count)
    for node, value in zip(fixed, np.append(volts, 0.0)):
        g = group[node]
        if held[g] and abs(base[g] - value) > ROUNDED * np.abs(volts).max():
            where = " and ".join("ground" if k == n else repr(net.nodes[k]) for k in fixed if group[k] == g)
            raise ValueError(f"there is no steady state: a constant voltage lies between {where}, and only inductors "
                             "are in between. Their current grows without limit. Give them a resistance in series")
        held[g], base[g] = True, value
    unbound = np.flatnonzero(~held)  # groups without a node of a fixed voltage

    # Resistors join groups into islands. In one that has no fixed voltage the first group gets zero for now
    many, island = _joined(count, group[ra], group[rc])
    afloat = np.ones(many, dtype=bool)
    afloat[island[held]] = False
    held[np.unique(island, return_index=True)[1][afloat]] = True
    member = csr(np.ones(n + 1), np.arange(n + 1), group, (n + 1, count))
    push = member.T @ drive
    if (np.abs(np.bincount(island, push, many)[afloat]) > ROUNDED * np.abs(drive).sum()).any():
        raise ValueError("there is no steady state: the constant current of a source has no way back except through "
                         "capacitors. Their voltage grows without limit. Give it a path through a resistor")
    rows, open_groups = (member.T @ through @ member).tocsr(), np.flatnonzero(~held)
    base[open_groups] = _solve(rows[open_groups][:, open_groups], (push - rows @ base)[open_groups])
    v = base[group]
    inside = np.flatnonzero(afloat[island[group]])
    if inside.size:
        lift = csr(np.ones(inside.size), inside, (np.cumsum(afloat) - 1)[island[group[inside]]],
                   (n + 1, int(afloat.sum())))
        v = v + lift @ _solve((lift.T @ storing @ lift).tocsr(), -(lift.T @ (storing @ v)))

    # Currents of the short circuits: they carry away what the sources and resistors bring to a node
    ib, iw = y_r * (inc @ v), np.zeros(0)
    if a.size:
        order = np.arange(a.size)
        loops = csr(np.r_[np.ones(a.size), -np.ones(a.size)], np.r_[order, order], np.r_[a, c], (a.size, n + 1))
        rest = np.zeros(n + 1, dtype=bool)
        rest[a] = rest[c] = True
        rest[fixed] = False
        rest[np.unique(group, return_index=True)[1][unbound]] = False
        rest, height = np.flatnonzero(rest), np.zeros(n + 1)
        rows = (loops.T @ on_diagonal(ease) @ loops).tocsr()[rest][:, rest]
        height[rest] = _solve(rows, (drive - through @ v)[rest])
        amps = ease * (loops @ height)
        ib[short] = amps[:short.sum()]
    if waves is not None:
        iw = ohmic @ (at @ v)
        if lossless.size:
            iw[lossless], iw[other[lossless]] = amps[short.sum():], -amps[short.sum():]
    return v, ib, iw
