"""Time loop for circuits that change during a run: events, controls, diodes and models.

:func:`qtransient.simulate` uses this loop as soon as a circuit has a diode, an
inverter, a battery, a machine or a user-defined model, or the call has a ``control``
or ``events``. Between changes it takes the same trapezoidal steps as the fixed loop
in :mod:`qtransient.emt`. At a change it

1. finds the instant. A step is cut at every switching time that is known
   beforehand. A diode turns at the zero crossing of its own voltage or current
   and a tripped breaker opens at its next current zero. Linear interpolation
   between the two ends of the step locates these crossings (Kuffel et al., 1997).
   The inductor currents, the capacitor voltages and the states of the models at
   this instant lie on the parabola that belongs to the trapezoidal rule. On the
   straight line every change would take a little of each wave.
2. keeps these values and settles the diodes. The states of all diodes have to
   agree with their voltages and currents. This is a linear complementarity
   problem, solved by principal pivoting (Judice and Pires, 1994).
3. damps what the jump would excite. The trapezoidal rule alone would let some
   voltages alternate in sign from sample to sample. Two backward Euler steps
   prevent this, as in the critical damping adjustment (Marti and Lin, 1989).
   Here each covers an eighth of the time that is left in the step. Three more
   solutions follow. Their weights cancel the error of the first two, so that
   the way to the next sample is second order. All five have the same matrix and
   form a diagonally implicit Runge-Kutta method, which damps strongly (Alexander,
   1977; Noda et al., 2009). After a change late in its step too little time is
   left for all this. Then the next step does the same once more.

A linear solver that the caller chooses keeps one nodal matrix for the whole run. So
no switch can turn and no resistor change. After a change of a model two half steps
of backward Euler follow, because they have the conductances of a trapezoidal step.

Results stay on the uniform grid. docs/control.md has the equations, the
references and the checks.
"""

from __future__ import annotations

import heapq
import math
import time
import warnings
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
from scipy.linalg.lapack import dpotrf, dpotrs
from scipy.sparse.linalg import splu

from ._coupling import Coupling, Response
from ._record import Record, places, reported
from ._sparse import csr, on_diagonal
from ._steady import Sources, steady_sample
from .emt import _check_floating, _compile, _start_values, _time_grid
from .line import Waves
from .linsolve.base import _solve_real
from .result import SimulationResult
from .sources import _coincident
from .switching import ResistanceEvent, SwitchEvent

#: Dense Cholesky factors are faster than sparse LU up to about this order.
DENSE_LIMIT = 100
#: Largest number of kept factors, one per combination of switch states, and
#: the largest number of matrix entries in all of them together.
CACHE_SIZE, CACHE_ENTRIES = 256, 5_000_000
#: A change closer to a grid point than this share of a step is moved to it.
SNAP = 1e-6
#: Each of the two backward Euler steps after a change covers one of this many parts of the time that is left.
PARTS = 8
ROOT = math.sqrt(3)
#: If a change leaves less than this share of its step, the next step is damped as well.
LATE = 0.5
#: Share of the largest voltage and current, now or right after a change so far,
#: that counts as zero when a diode is watched during a step, and when its state
#: is chosen after a change.
WATCH, CHOOSE = 1e-9, 1e-12
NONE = np.zeros(0, dtype=int)
NOTHING = np.zeros(0)


class _Driven:
    """A source driven by the control: linear between the values at two samples."""

    __slots__ = ("start", "width", "first", "last", "target")

    def __init__(self, value):
        self.start, self.width, self.first, self.last, self.target = 0.0, 1.0, value, value, value

    @property
    def _phasors(self):
        return {0.0: self.last}

    def __call__(self, t):
        return self.first + (self.last - self.first) * ((t - self.start) / self.width)

    def advance(self, start, width):
        """Move from the present value to the target during the next step."""
        self.start, self.width, self.first, self.last = start, width, self.last, self.target


class _Point:
    """All voltages and currents at one instant.

    ``vu`` and ``vk`` are the unknown and the prescribed node voltages, ``vb``
    and ``ib`` the branch voltages and currents, ``amps`` the current sources and
    ``iw`` the currents into the ends of transmission lines. ``im`` are the currents
    into machines and user-defined models, ``x`` their states and ``dx`` the slopes of these.
    ``mutual`` are the voltages of coupled coils times their admittances, ``waves`` what
    leaves the ends of the lines, and ``ends`` the voltages at the terminals of the models.
    """

    __slots__ = ("vu", "vk", "vb", "ib", "amps", "iw", "im", "x", "dx", "mutual", "waves", "ends")

    def __init__(self, vu, vk, vb, ib, amps, iw, im=NOTHING, x=NOTHING, dx=NOTHING, mutual=NOTHING, waves=NOTHING,
                 ends=NOTHING):
        self.vu, self.vk, self.vb, self.ib, self.amps, self.iw = vu, vk, vb, ib, amps, iw
        self.im, self.x, self.dx, self.mutual, self.waves, self.ends = im, x, dx, mutual, waves, ends

    def towards(self, other, part):
        """Linear interpolation."""
        return _Point(*(getattr(self, name) + part * (getattr(other, name) - getattr(self, name))
                        for name in self.__slots__))

    def start(self, other, part):
        """What a backward Euler step takes from the point at this part of the line to another one, or beyond it."""
        p = _Point.__new__(_Point)
        p.vb, p.ib = self.vb + part * (other.vb - self.vb), self.ib + part * (other.ib - self.ib)
        p.x = self.x + part * (other.x - self.x) if self.x.size else self.x
        return p


class _Matrix:
    """Conductances and solver for one combination of switch states and one step width."""

    __slots__ = ("ratio", "y", "dynamic", "c", "solve", "entries", "response")

    def __init__(self, ratio, y, dynamic, c, solve, entries):
        self.ratio, self.y, self.dynamic, self.c = ratio, y, dynamic, c
        self.solve, self.entries = solve, entries
        self.response = None  # to the currents of models, when they need it


class Stepper:
    """State of one event-driven run. Controls see it through :class:`qtransient.control.Now`."""

    def __init__(self, circuit, dt, events, steps=math.inf, given=None, steady=False):
        self.dt = dt
        self.given = given  # a linear solver that the caller chose, or None
        self.steady = steady  # whether the run begins in steady state
        self.prepare_time = self.solve_time = 0.0  # of a given solver
        net = self.net = _compile(circuit, dt, open_resistors=frozenset(), events=True, lines=True)
        self.branch = {name: j for j, name in enumerate(net.br_names)}
        self.terminals = {name: parts for model in circuit._models.values()
                          for name, parts in model.currents.items()}
        nb, n = len(net.br_names), len(net.nodes)
        elements = {el.name: el for el in circuit.elements}

        # Incidence of branches on unknown and prescribed nodes. Ground is dropped.
        j = np.arange(nb)
        inc = csr(np.r_[np.ones(nb), -np.ones(nb)], np.r_[j, j], np.r_[net.br_a, net.br_c],
                  (nb, n + 1))[:, :n].tocsc()
        a, k = inc[:, net.unknown], inc[:, net.known]
        self.dense = net.unknown.size <= DENSE_LIMIT
        self.a = a.toarray() if self.dense else a.tocsr()
        self.at = self.a.T.copy() if self.dense else a.T.tocsr()
        self.k = k.toarray() if self.dense else k.tocsr()

        # Conductances at the nominal width. Inductors scale with the width,
        # capacitors with its inverse, resistors not at all.
        self.dynamic = net.is_l | net.is_c
        self.sign = np.where(net.is_l, 1.0, np.where(net.is_c, -1.0, 0.0))
        self.y_l = np.where(net.is_l, net.br_g, 0.0)
        self.y_c = np.where(net.is_c, net.br_g, 0.0)
        self.y_r = np.where(self.dynamic, 0.0, net.br_g)
        self.per_y_c = np.divide(1.0, self.y_c, out=np.zeros(nb), where=net.is_c)
        self.coupled = None
        if net.br_matrix is not None:
            pick = on_diagonal(net.is_l.astype(float))
            coupled = (pick @ net.br_matrix @ pick).tocsr()
            self.coupled = coupled.toarray() if self.dense else coupled
            self.y_l = np.zeros(nb)
        self.g_l = self._nodal(self.y_l) if self.coupled is None else self.at @ (self.coupled @ self.a)
        self.g_c = self._nodal(self.y_c)

        # Diodes: the off resistance, and above the forward voltage a second path in
        # parallel to it. The current is a continuous, rising function of the voltage,
        # so the diode states that agree with all voltages are unique.
        names = [el.name for el in circuit.elements if el.kind == "D"]
        self.diodes = np.array([self.branch[name] for name in names], dtype=int)
        self.diode_names = names
        hidden = set().union(*(model.inside for model in circuit._models.values()))
        self.silent = np.array([name in hidden for name in names], dtype=bool)  # nobody asks when they turn
        self.forward_v = np.array([elements[name].forward_v for name in names])
        path = np.array([1.0 / elements[name].value for name in names])
        self.g_off = np.array([1.0 / elements[name].off_ohm for name in names])
        self.g_on = path + self.g_off
        self.on_emf = self.forward_v * path / self.g_on
        self.on = np.zeros(len(names), dtype=bool)
        self.settled = self.on.copy()

        # Switches are resistors that can be disconnected. Keep the resistance meanwhile.
        self.ohms = {el.name: el.value for el in circuit.elements if el.kind == "R"}
        self.closed = {name: name not in circuit._open for name in self.ohms}
        self.tripping: dict = {}  # switches that wait for a current zero: branch, and time if an event said so
        self.sources = {}
        self.orders: dict = {}  # set-points of controlled models, as functions of time
        self.ideal = [wf for _, _, wf in net.ideal_v]
        self.norton = [(b, wf) for *_, wf, _, b in net.norton]
        self.series = {name: b for name, *_, b in net.norton}
        self.currents = [wf for *_, wf in net.isrc]
        self.injected = {name: i for i, (name, *_) in enumerate(net.isrc)}
        ends = np.zeros((n + 1, len(net.isrc)))  # +1 where a current source injects
        for col, (_, pos, neg, _) in enumerate(net.isrc):
            ends[pos, col] -= 1.0
            ends[neg, col] += 1.0
        self.inject, self.drawn = ends[net.unknown], -ends[net.known].T
        self.emf = np.zeros(nb)

        # Transmission lines: resistors to ground at both ends and current sources
        # that follow from what the waves were one travel time ago.
        self.lines = net.lines
        if self.lines is not None:
            self.waves, at = Waves(self.lines, dt, math.inf if steady else steps), self.lines.at.tocsc()
            parts = at[:, net.unknown], at[:, net.known], self.lines.conductance[net.unknown][:, net.unknown]
            self.w_u, self.w_k, self.g_w = [part.toarray() for part in parts] if self.dense else parts
            self.jumps: list = []  # of the waves that leave, since the last sample

        self.kept: OrderedDict = OrderedDict()
        self.kept_entries = 0
        self.ready: dict = {}  # matrices of the present states, by width
        # Widths whose matrices are kept: a full step, and one that begins with a change.
        self.widths = (dt, 2 * (dt / PARTS))
        self.anchored: set[bytes] = set()
        self.factorizations = self.solves = 0
        self.log: list = []
        self.touched: dict = {}
        self.new = False  # whether a change happened since the last damped steps
        self.switched = False  # whether a switch or resistor was among them
        self.changed = -math.inf  # time of the last change of a switch, resistor or diode
        self.queue: list = []
        self.count = 0
        for event in events:
            self.schedule(event)
        for name, closed in self.closed.items():
            if not closed:
                self.y_r[self.branch[name]] = 0.0
        self.volts_seen = self.amps_seen = self.time = 0.0
        self.watch = WATCH
        self._apply_diodes()
        own = circuit._own()
        self.coupling = Coupling(own, net, dt) if own else None
        self._join()

    def _join(self):
        """Put matrices together, so that a step needs few products.

        ``of_unknown`` and ``of_known`` give everything that depends on the node voltages at once, in the order of
        ``slots``. ``into_nodes`` adds up the currents of the branches, lines, models and sources that leave the nodes.
        ``ends`` gives the voltages at the terminals of the models alone.
        """
        lines, coupling = self.lines, self.coupling

        def form(m):
            return (m.toarray() if sp.issparse(m) else m) if self.dense else sp.csr_array(m)

        def depend(a, w, ends):
            parts = {"vb": form(a)}
            if self.coupled is not None:
                parts["mutual"] = form(self.coupled @ a)
            if lines is not None:
                amps = lines.y @ w
                parts["iw"], parts["waves"] = form(amps), form(lines.from_v @ w + lines.from_i @ amps)
            if coupling is not None:
                parts["ends"] = form(ends.T)
            return parts

        join, beside = (np.vstack, np.hstack) if self.dense else (
            lambda parts: sp.csr_array(sp.vstack(parts)), lambda parts: sp.csr_array(sp.hstack(parts)))
        w_u, w_k = (None, None) if lines is None else (self.w_u, self.w_k)
        e_u, e_k = (None, None) if coupling is None else (coupling.at_unknown, coupling.at_known)
        parts = depend(self.a, w_u, e_u)
        self.ends = parts.get("ends")
        at = np.cumsum([0, *(part.shape[0] for part in parts.values())])
        self.slots = {name: slice(first, last) for name, first, last in zip(parts, at, at[1:])}
        self.of_unknown = join(list(parts.values()))
        self.of_known = join(list(depend(self.k, w_k, e_k).values()))
        self.into_nodes = beside([form(m) for m in (
            self.at, None if w_u is None else w_u.T, e_u, -self.inject if self.currents else None) if m is not None])

    def _parts(self, vu, vk):
        """What follows from these node voltages, see :meth:`_join`."""
        out = self.of_unknown @ vu
        return out + self.of_known @ vk if vk.size else out

    # ------------------------------------------------------------- the network
    def zero(self):
        """The network at rest."""
        nb = len(self.net.br_names)
        ends = 0 if self.lines is None else len(self.lines.nodes)
        p = _Point(np.zeros(self.net.unknown.size), np.zeros(self.net.known.size),
                   np.zeros(nb), np.zeros(nb), np.zeros(len(self.currents)), np.zeros(ends))
        self._derive(p)
        if self.coupling is not None:
            count, (_, u, first), (*_, y) = self.coupling.count, self.coupling.path[-1], self.coupling.probe
            p.x, p.dx, p.im = u[:count], y[:count], first[count:]
        return p

    def _derive(self, p):
        """Fill in what follows from the node voltages and the currents of the lines."""
        parts = self._parts(p.vu, p.vk)
        if self.coupled is not None:
            p.mutual = parts[self.slots["mutual"]]
        if self.lines is not None:
            p.waves = self.waves.leaving(self.w_u @ p.vu + self.w_k @ p.vk, p.iw)
        if self.coupling is not None:
            p.ends = parts[self.slots["ends"]]

    def steady_state(self, models):
        """The network in steady state at t = 0, together with those of the models that can tell theirs.

        All others and the diodes carry no current until then.
        """
        net, p = self.net, self.zero()
        self.matrix(self.dt)  # which finds nodes without a connection
        sources = Sources(net, self.ideal, [wf for _, wf in self.norton], self.currents)
        devices = [device for device in (model.at_work() for model in models) if device is not None]
        v, ib, (_, emf, p.amps), p.iw = steady_sample(
            net, self.dt, self.y_r, self.waves if self.lines is not None else None, sources, devices)
        for (b, _), value in zip(self.norton, emf):
            ib[b] -= self.y_r[b] * value
        for name, source in self.sources.items():  # what the devices drive from now on
            if name in self.injected:
                p.amps[self.injected[name]] = source.last
        p.vu, p.vk, p.vb, p.ib = v[net.unknown], v[net.known], v[net.br_a] - v[net.br_c], ib
        self._derive(p)
        if self.coupling is not None:
            self.coupling.connect(p.ends,
                                  [(device.running, device.states) for device in devices if device.states is not None])
            count, (_, u, first), (*_, y) = self.coupling.count, self.coupling.path[-1], self.coupling.probe
            p.x, p.dx, p.im = u[:count], y[:count], first[count:]
        return p

    def charge(self, models, p):
        """Put the diode bridges inside of models into the first sample p. Return whether there are any.

        Then the run has to begin like after a change, because diodes can turn at once.
        """
        bridges = [bridge for bridge in (getattr(model, "drives", None) for model in models) if bridge]
        for bridge in bridges:
            bridge.charge(p)
        return bool(bridges)

    def _nodal(self, y):
        """Nodal matrix of uncoupled branches with conductances y."""
        if self.dense:
            return self.at @ (y[:, None] * self.a)
        return (self.at @ on_diagonal(y) @ self.a).tocsc()

    def _apply_diodes(self):
        self.ready.clear()
        self.new = True
        if self.diodes.size:
            self.y_r[self.diodes] = np.where(self.on, self.g_on, self.g_off)
            self.emf[self.diodes] = np.where(self.on, self.on_emf, 0.0)

    def matrix(self, width):
        """Conductances and solver for the present states and this width of a trapezoidal step."""
        if width in self.ready:
            return self.ready[width]
        if self.given is not None:
            assert width == self.dt and not self.factorizations, "a given solver keeps one matrix"
        if width not in self.widths:
            return self._factorize(width)
        key = width, self.y_r.tobytes()
        if key in self.kept:
            self.kept.move_to_end(key)
        else:
            self.kept[key] = made = self._factorize(width)
            self.kept_entries += made.entries
            while len(self.kept) > 2 and (len(self.kept) > CACHE_SIZE or self.kept_entries > CACHE_ENTRIES):
                self.kept_entries -= self.kept.popitem(last=False)[1].entries
        self.ready[width] = self.kept[key]
        return self.kept[key]

    def _factorize(self, width):
        open_branches = ~self.dynamic & (self.y_r == 0)
        if open_branches.any():
            pattern = open_branches.tobytes()
            if pattern not in self.anchored:
                net, joined, n = self.net, ~open_branches, len(self.net.nodes)
                ends = NONE if self.lines is None else self.lines.nodes
                try:
                    _check_floating(net.nodes, net.unknown, net.known, np.r_[net.br_a[joined], ends],
                                    np.r_[net.br_c[joined], np.full(len(ends), n)], n)
                except ValueError as error:
                    raise ValueError(f"at t = {self.time:.12g} s {error}") from None
                self.anchored.add(pattern)
        ratio = width / self.dt
        matrix = ratio * self.g_l + self.g_c / ratio + self._nodal(self.y_r)
        if self.lines is not None:
            matrix = matrix + self.g_w
        self.factorizations += 1
        if self.given is not None:
            solve, entries = self._prepare_given(matrix), 0
        elif self.dense:
            lower, info = dpotrf(matrix, lower=1, overwrite_a=1)
            if info:
                raise ArithmeticError("the nodal matrix is singular or not finite")
            solve, entries = (lambda b: dpotrs(lower, b, lower=1)[0]), lower.size
        else:
            factors = splu(matrix.tocsc())
            solve, entries = factors.solve, factors.nnz
        c = self.y_c / ratio
        dynamic = self.y_l * ratio + c
        return _Matrix(ratio, dynamic + self.y_r, dynamic, c, solve, entries)

    def _prepare_given(self, matrix):
        """Give the matrix to the solver of the caller. Return a function that uses it."""
        matrix = sp.csr_array(matrix)
        started = time.perf_counter()
        self.given.prepare(((matrix + matrix.T) / 2).tocsr())
        self.prepare_time += time.perf_counter() - started

        def solve(b):
            started = time.perf_counter()
            x = _solve_real(self.given, b, "nodal voltages")
            self.solve_time += time.perf_counter() - started
            return x
        return solve

    def _response(self, matrix):
        """How the network answers the currents of the models. It takes one solve per terminal."""
        if matrix.response is None:
            ends = self.coupling.at_unknown
            if self.given is None:
                nodes = matrix.solve(ends)
            else:  # it takes one vector at a time
                nodes = np.column_stack([matrix.solve(column) if column.any() else column for column in ends.T])
            self.solves += int(ends.any(axis=0).sum())
            matrix.response = Response(nodes, ends.T @ nodes, matrix.ratio * self.dt / 2)
        return matrix.response

    def _solve(self, matrix, history, t, past, sources=None):
        """Node voltages, then branch voltages and currents, at time t.

        ``past`` is the part of the states of the models that is known beforehand.
        """
        if sources is None:
            vk = np.array([wf(t) for wf in self.ideal], dtype=float) if self.ideal else NOTHING
            series = [wf(t) for _, wf in self.norton]
            amps = np.array([wf(t) for wf in self.currents], dtype=float) if self.currents else NOTHING
        else:
            vk, series, amps = sources
        for (b, _), value in zip(self.norton, series):
            self.emf[b] = value
        y, slots, coupling, lines = matrix.y, self.slots, self.coupling, self.lines
        if self.norton or self.diodes.size:
            history = history - y * self.emf
        drive, arriving = history, None if lines is None else self.waves.arriving(t / self.dt)
        given = self.of_known @ vk if vk.size else None  # what the prescribed voltages do
        if given is not None:
            drive = drive + y * given[slots["vb"]]
            if self.coupled is not None:
                drive = drive + matrix.ratio * given[slots["mutual"]]
        flows = [drive]
        if lines is not None:
            flows.append(arriving if given is None else arriving + given[slots["iw"]])
        if coupling is not None:
            guess, response = coupling.predict(t), self._response(matrix)
            flows.append(guess)
        if amps.size:
            flows.append(amps)
        b = -(self.into_nodes @ (np.concatenate(flows) if len(flows) > 1 else drive))
        vu, iw, im, x, dx, mutual, waves, ends = matrix.solve(b), *[NOTHING] * 7
        if coupling is not None:
            volts = self.ends @ vu if given is None else self.ends @ vu + given[slots["ends"]]
            im, x, dx = coupling.solve(response, volts, guess, past, t)
            vu = vu - response.nodes @ (im - guess)
        self.solves += 1
        parts = self.of_unknown @ vu
        if given is not None:
            parts = parts + given
        vb = parts[slots["vb"]]
        ib = y * vb + history
        if self.coupled is not None:
            mutual = parts[slots["mutual"]]
            ib = ib + matrix.ratio * mutual
        if lines is not None:
            iw, waves = arriving + parts[slots["iw"]], lines.from_i @ arriving + parts[slots["waves"]]
        if coupling is not None:
            ends = parts[slots["ends"]]
        return _Point(vu, vk, vb, ib, amps, iw, im, x, dx, mutual, waves, ends)

    def remember(self, step, p):
        """Keep the waves of this sample.

        A jump between two samples would travel as a ramp from one to the other,
        with its middle at the wrong time. A share of the jump moves to the sample
        before it, or stays out of the sample after it, so that the middle is right.
        """
        if self.lines is None:
            return
        w = p.waves.copy() if self.jumps else p.waves
        for t, jump in self.jumps:
            early = 0.5 - (t / self.dt - (step - 1))
            if early > 0:
                self.waves.correct(step - 1, early * jump)
            else:
                w += early * jump
        self.jumps.clear()
        self.waves.record(step, w)

    def trapezoidal(self, matrix, p, t):
        """Point one step width after p."""
        through = matrix.dynamic * p.vb
        if self.coupled is not None:
            through = through + matrix.ratio * p.mutual
        past = p.x + matrix.ratio * self.dt / 2 * p.dx if p.x.size else p.x
        return self._solve(matrix, self.sign * (p.ib + through), t, past)

    def euler(self, matrix, p, t, sources=None):
        """Point after p by backward Euler. The matrix has to be made for twice its width."""
        return self._solve(matrix, np.where(self.net.is_l, p.ib, 0.0) - matrix.c * p.vb, t, p.x, sources)

    # ------------------------------------------------------- diodes and events
    def wrong(self, p, share):
        """Diodes whose state disagrees with this point, and all their slacks.

        The slack is the voltage above ``forward_v``: positive for a diode that
        conducts, negative for one that blocks.
        """
        slack = p.vb[self.diodes] - self.forward_v
        if not ((slack < 0) == self.on).any():
            return NONE, slack
        volts, amps = max(self.volts_seen, np.abs(p.vb).max()), max(self.amps_seen, np.abs(p.ib).max())
        zero = share * np.where(self.on, amps / self.g_on + 0.01 * volts, volts)
        return np.flatnonzero(np.where(self.on, slack < -zero, slack > zero)), slack

    def settle(self, width, p, t):
        """Backward Euler step after a change, with diode states that agree with it."""
        width *= 2  # of the trapezoidal step with this matrix
        if not self.diodes.size:
            matrix = self.matrix(width)
            return matrix, self.euler(matrix, p, t + width / 2)
        fewest, chances, share = self.diodes.size + 1, 3, CHOOSE
        patience = 20 + 5 * self.diodes.size
        # When a switch turns, diodes often turn as well. Matrices that are kept find out which.
        used = self.widths[-1] if self.switched else width
        for tries in range(1, 8 * patience):
            matrix = self.matrix(used)
            q = self.euler(matrix, p, t + used / 2)
            wrong, _ = self.wrong(q, share)
            if not wrong.size and used != width:
                used = width
                continue
            if not wrong.size:
                for d in np.flatnonzero((self.settled != self.on) & ~self.silent):
                    self.log.append(SwitchEvent(float(t), self.diode_names[d], bool(self.on[d])))
                self.settled, self.watch = self.on.copy(), max(WATCH, 2 * share)
                self.volts_seen = max(self.volts_seen, float(np.abs(q.vb).max()))
                self.amps_seen = max(self.amps_seen, float(np.abs(q.ib).max()))
                return matrix, q
            if wrong.size < fewest:
                fewest, chances = wrong.size, 3
            elif chances:
                chances -= 1
            else:
                wrong = wrong[-1:]  # Murty's rule ends for every such matrix
            if tries % patience == 0:
                share *= 10  # rounding errors decide, so accept a little more
            self.on[wrong] = ~self.on[wrong]
            self._apply_diodes()
        raise ArithmeticError(f"the diode states do not settle at t = {t:.12g} s")

    def check(self, event):
        """Raise an error if this is no change of an existing switch or resistor."""
        if not isinstance(event, (SwitchEvent, ResistanceEvent)):
            raise TypeError("expected a SwitchEvent or a ResistanceEvent")
        if event.resistor not in self.ohms:
            raise ValueError(f"{event.resistor!r} must name an existing switch or resistor")
        self._keep(event.resistor)

    def _keep(self, name):
        """Raise an error if the matrix has to stay as it is."""
        if self.given is not None:
            raise ValueError(f"{name!r} can only change with the default solver, because every other solver keeps "
                             "the nodal matrix from the start of the run")

    def schedule(self, event):
        """Queue a change. Events at the same time keep their order."""
        self.check(event)
        heapq.heappush(self.queue, (float(event.time_s), self.count, event))
        self.count += 1

    def change(self, event):
        """Give a switch or resistor its new state. :meth:`commit` puts it into the network."""
        name = event.resistor
        if isinstance(event, SwitchEvent) and event.at_current_zero:
            return self.trip(name, event.time_s)
        self.touched.setdefault(name, (self.closed[name], self.ohms[name]))
        if isinstance(event, ResistanceEvent):
            self.ohms[name] = float(event.ohms)
        else:
            self.tripping.pop(name, None)
            self.closed[name] = event.closed

    def commit(self, t):
        """Carry out and log the net changes at time t. Return whether there are any."""
        if not self.touched:
            return False
        changed = False
        for name, (closed, ohms) in self.touched.items():
            j, now = self.branch[name], self.closed[name]
            conductance = 1.0 / self.ohms[name] if now else 0.0
            if self.y_r[j] == conductance:
                continue
            self.y_r[j], changed = conductance, True
            self.ready.clear()
            if now != closed:
                self.log.append(SwitchEvent(float(t), name, now))
            if now and self.ohms[name] != ohms:
                self.log.append(ResistanceEvent(float(t), name, self.ohms[name]))
        self.touched.clear()
        self.new |= changed
        self.switched |= changed
        return changed

    def trip(self, name, planned=None):
        """Open a switch at the next zero of its current. ``planned`` is the time of the event that asks for it."""
        if name not in self.ohms:
            raise ValueError(f"{name!r} must name an existing switch or resistor")
        self._keep(name)
        if self.closed[name] and name not in self.tripping:
            self.tripping[name] = self.branch[name], planned

    def cancel(self, name):
        """Forget every change of a switch or resistor that is still ahead."""
        if name not in self.ohms:
            raise ValueError(f"{name!r} must name an existing switch or resistor")
        self.tripping.pop(name, None)
        self.queue = [item for item in self.queue if item[2].resistor != name]
        heapq.heapify(self.queue)

    def hold(self, name, value, t):
        """Let a control drive a source from now on."""
        if not math.isfinite(value):
            raise ValueError(f"{name}: a source needs a finite value")
        if name not in self.sources:
            for group, names in ((self.ideal, [n for n, *_ in self.net.ideal_v]),
                                 (self.currents, [n for n, *_ in self.net.isrc])):
                if name in names:
                    i = names.index(name)
                    group[i] = self.sources[name] = _Driven(float(group[i](t)))
                    break
            else:
                names = [n for n, *_ in self.net.norton]
                if name not in names:
                    raise ValueError(f"{name!r} must name an existing source")
                i = names.index(name)
                b, wf = self.norton[i]
                self.sources[name] = _Driven(float(wf(t)))
                self.norton[i] = (b, self.sources[name])
        self.sources[name].target = value

    def preset(self, name, value):
        """Let a source that the simulation drives have this value from before the start."""
        self.hold(name, value, 0.0)
        source = self.sources[name]
        source.first = source.last = value

    def current(self, name, p):
        """Current of one element at a point, with the signs of SimulationResult."""
        if name in self.series:
            return -float(p.ib[self.series[name]])
        if name in self.branch:
            return float(p.ib[self.branch[name]])
        if name in self.terminals:
            total = 0.0  # added like the arrays of the result, which sum() would not do for numbers
            for part, sign in self.terminals[name]:
                total += sign * self.current(part, p)
            return total
        if name in self.injected:
            return float(p.amps[self.injected[name]])
        for i, (label, *_) in enumerate(self.net.ideal_v):
            if label == name:
                return float(self.delivered(p.ib, p.amps, p.iw, p.im)[i])
        ends = [] if self.lines is None else self.lines.currents
        if name in ends:
            return float(p.iw[ends.index(name)])
        own = {} if self.coupling is None else self.coupling.place
        if name in own:
            return self.coupling.current(name, p.im)
        inside = [label for label in [*self.terminals, *ends, *own] if label.startswith(f"{name}.")]
        if inside:
            raise KeyError(f"{name!r} has several currents: {', '.join(inside)}")
        raise KeyError(f"no element named {name!r}")

    def delivered(self, ib, amps, iw, im):
        """Currents that the ideal sources deliver, at one point or with one point per row."""
        out = ib @ self.k + amps @ self.drawn
        if self.coupling is not None:
            out = out + im @ self.coupling.at_known.T
        return out if self.lines is None else out + iw @ self.w_k

    def due(self, t):
        """Whether the next queued change belongs to a time up to t."""
        return bool(self.queue) and (self.queue[0][0] <= t or _coincident(self.queue[0][0], t))

    def carry_out_due(self, t):
        """Carry out the queued changes that belong to a time up to t."""
        while self.due(t):
            self.change(heapq.heappop(self.queue)[2])
        return self.commit(t)

    def crossing(self, p, q):
        """First zero crossing between two points: (share of the interval, kind, item)."""
        best = (math.inf, None, None)
        if self.diodes.size:
            wrong, slack = self.wrong(q, self.watch)
            if wrong.size:
                before = p.vb[self.diodes[wrong]] - self.forward_v[wrong]
                after = slack[wrong]
                crossed = before * after < 0
                share = np.where(crossed, before / np.where(crossed, before - after, 1.0), 0.0)
                i = int(np.argmin(share))
                best = (float(share[i]), "diode", int(wrong[i]))
        for name, (j, _) in self.tripping.items():
            a, b = p.ib[j], q.ib[j]
            if a == 0 or a * b <= 0:
                share = float(a / (a - b)) if a != b else 0.0
                if share < best[0]:
                    best = (share, "trip", name)
        return best

    def advance(self, p, fresh, ta, tb):
        """Carry point p from ta to the sample time tb. With ``fresh``, begin like after a change.

        Return the point there and whether the next step has to begin like this:
        if a diode or a tripped switch turned at tb, or if the last change left too
        little time to damp what it excited. Changes in the queue at tb are left for
        the caller.
        """
        nearly = SNAP * self.dt
        most = 1000 + 10 * self.diodes.size
        for _ in range(most):
            self.time, stop = ta, tb
            if self.queue and self.queue[0][0] < tb - nearly:
                stop = max(ta, self.queue[0][0])
            width = stop - ta
            if width <= nearly:
                fresh |= self.carry_out_due(stop)
                if stop < tb:
                    continue
            if abs(width - self.dt) <= 1e-9 * self.dt:
                width = self.dt  # not the rounded difference, to find the kept matrices
            if fresh:
                pieces = self.after_change(p, ta, stop, width)
            else:
                pieces = [(p, self.trapezoidal(self.matrix(width), p, stop), ta, stop, 0.0)]
            for left, right, t1, t2, behind in pieces:
                share, kind, item = self.crossing(left, right)
                if kind:
                    break
            else:
                again = fresh and width < LATE * self.dt
                if stop == tb:
                    return right, again
                p, ta, fresh = right, stop, self.carry_out_due(stop) or again
                continue
            at = t1 + share * (t2 - t1)
            if tb - at <= nearly:
                self.turn(kind, item, tb)
                return right, True
            p, ta, fresh = self.between(left, right, share, t2 - t1, behind), at, True
            self.turn(kind, item, at)
        raise ArithmeticError(f"more than {most} changes in one step at t = {ta:.12g} s")

    def between(self, left, right, share, width, behind):
        """Point at this share of the way from left to right, to go on from after a change.

        Only what does not jump is used afterwards: inductor currents, capacitor voltages and the states of the
        models. Their slopes at both ends are known, so they follow a parabola. ``behind`` tells how far the left
        point is behind it, see :meth:`after_change`. With None the slopes are not good enough for that.
        """
        p = left.start(right, share)
        if self.lines is not None:
            p.waves = left.waves + share * (right.waves - left.waves)
        if behind is None:
            return p
        bend = (1 - share) * (share + behind) * width / self.dt
        slopes = self.y_l * (right.vb - left.vb)
        if self.coupled is not None:
            slopes = slopes + (right.mutual - left.mutual)
        p.ib -= bend * slopes
        p.vb -= bend * self.per_y_c * (right.ib - left.ib)
        if p.x.size:
            p.x -= bend * self.dt / 2 * (right.dx - left.dx)
        return p

    def after_change(self, p, ta, tb, width):
        """Go from a change at ta to tb. Yield pairs of points, their times and what :meth:`between` needs.

        Two backward Euler steps come first. Three more solutions make the way to tb second order, each with the
        same matrix. The third and the fourth are second order too, and the last one is a trapezoidal step. See
        docs/control.md.
        """
        part = width / (PARTS if self.given is None else 2)
        if self.coupling is not None:
            self.coupling.forget()
        matrix, q = self.settle(part, p, ta)
        if self.coupling is not None:
            self.coupling.forget()  # nothing continues through the jump
        if self.new:
            self.changed = ta
            if self.lines is not None:
                self.jumps.append((ta, q.waves - p.waves))
        self.new = self.switched = False
        yield p, q, ta, ta + part, None
        r = self.euler(matrix, q, ta + 2 * part)
        yield q, r, ta + part, ta + 2 * part, None
        if self.given is not None:  # its one matrix belongs to two half steps
            return
        third, fourth = ta + (3 + ROOT) * part, ta + 6 * part
        s = self.euler(matrix, q.start(r, 1 + ROOT), third)
        yield r, s, ta + 2 * part, third, 2 - ROOT
        begin = r.start(s, 1.5 * (ROOT - 1))
        u = self.euler(matrix, begin, fourth)
        yield s, u, third, fourth, 0.0
        yield u, self.euler(matrix, begin.start(u, 2), tb), fourth, tb, 0.0

    def turn(self, kind, item, t):
        """Open a tripped switch, or turn a diode. settle() confirms and logs the diode."""
        if kind == "trip":
            self.change(SwitchEvent(float(t), item, False))
            self.commit(t)
        else:
            self.on[item] = ~self.on[item]
            self._apply_diodes()


def _pscad_sample(m):
    """Sample at t = 0 as PSCAD/EMTDC forms it, see docs/pscad.md."""
    if m.diodes.size:
        raise ValueError("start='pscad' is not available for circuits with diodes")
    halves, p, matrix = [], m.zero(), m.matrix(m.dt)
    for half in (0, 1):
        values = lambda group: np.array([_start_values(wf)[half] for wf in group], dtype=float)
        p = m.euler(matrix, p, 0.0, (values(m.ideal), values([wf for _, wf in m.norton]),
                                     values(m.currents)))
        halves.append(p)
    return halves[0].towards(halves[1], 0.5)


def _solver_info(m):
    """What a run says about its linear solver. Warn if a solution is not what it should be."""
    if m.coupling is not None and m.coupling.rough:
        at, name = m.coupling.rough[0]
        warnings.warn(
            f"the equations of the model {name!r} jump with its voltages or states. So {len(m.coupling.rough)} of "
            f"{m.solves} solutions are not exact, the first at t = {at:.12g} s. Let update() switch between the two "
            "sides of the jump, or check the result with a shorter time step", RuntimeWarning, stacklevel=5)
    if m.given is None:
        return dict(name="lu", method="trapezoidal, damped after each change",
                    solves=m.solves, factorizations=m.factorizations)
    info = {**m.given.info(), "method": "trapezoidal, two half steps of backward Euler after each change",
            "prepare_time_s": m.prepare_time, "solve_time_s": m.solve_time, "gain_time_s": 0.0}
    if info.get("not_converged", 0):
        warnings.warn(f"{info['name']}: {info['not_converged']} inner solves did not reach the requested tolerance; "
                      "check result.solver and result.residual", RuntimeWarning, stacklevel=5)
    return info


def _still_waiting(m):
    """Warn about switches that an event should have opened at a current zero that never came."""
    late = [f"{name!r} (event at {at:.12g} s)" for name, (_, at) in m.tripping.items() if at is not None]
    if late:
        warnings.warn("still closed at the end of the run, because the current did not cross zero: "
                      + ", ".join(late), RuntimeWarning, stacklevel=5)


class _Samples(Record):
    """The samples of a run, and how well the currents at every free node add up to zero."""

    def __init__(self, circuit, m, models, singles, steps, keep, note):
        net, coupling, self.m = m.net, m.coupling, m
        self.families = [] if coupling is None else coupling.families
        # The parts of a sample. The currents lie side by side, and ``into`` has +1 where one leaves a free node.
        into = [m.at, -m.inject, None if m.lines is None else m.w_u.T,
                None if coupling is None else coupling.phases_unknown]
        branches, sources, lines, terminals = (0 if part is None else part.shape[1] for part in into)
        self.into = sp.csr_array(sp.hstack([sp.csr_array(part) for part in into if part is not None and part.shape[1]]))
        self.sizes = abs(self.into)
        parts = places(net.unknown.size, net.known.size, branches, sources, lines, terminals, terminals,
                       len(net.ideal_v))
        _, _, ib, amps, iw, phases, _, ideal = (part.start for part in parts)

        column = np.empty(len(net.nodes), dtype=int)
        column[np.r_[net.unknown, net.known]] = np.arange(len(net.nodes))
        series = set(m.series.values())
        own = {name: (ib + j, 1) for j, name in enumerate(net.br_names) if j not in series}
        own.update((name, (ideal + j, 1)) for j, (name, *_) in enumerate(net.ideal_v))
        own.update((name, (ib + j, -1)) for name, j in m.series.items())
        own.update((name, (amps + j, 1)) for j, (name, *_) in enumerate(net.isrc))
        if lines:
            own.update((name, (iw + j, 1)) for j, name in enumerate(m.lines.currents))
        if terminals:
            own.update((name, (phases + j, 1)) for name, j in coupling.place.items())

        # The signals of a model lie side by side, and so do those of all generators
        owners = [(model, len(model.SIGNALS)) for model in singles] + [(f, f.columns) for f in self.families]
        tables = places(*(size for _, size in owners))
        for (owner, _), table in zip(owners, tables):
            owner.column = table.start
        super().__init__(
            keep, steps, dict(zip(net.nodes, column.tolist())), reported(circuit, own), parts[-1].stop,
            {f"{model.data.name}.{name}": model.column + k for model in models for k, name in enumerate(model.SIGNALS)},
            sum(size for _, size in owners), note)
        for (owner, _), table in zip(owners, tables):
            owner.samples = self.models[:, table]
        self.parts = [self.network[:, part] for part in parts]
        self.flows = slice(ib, phases + terminals)
        self.residual, self.largest = np.zeros(steps + 1), np.zeros(steps + 1)

    def take(self, k, p):
        """Take the network at the sample k. Return the row of this sample."""
        row = self.row(k)
        vu, vk, ib, amps, iw, _, im, _ = self.parts
        vu[row], vk[row], ib[row], amps[row], iw[row], im[row] = p.vu, p.vk, p.ib, p.amps, p.iw, p.im
        return row

    def complete(self, rows, at):
        for family in self.families:
            family.settle()
        _, _, ib, amps, iw, phases, im, ideal = (part[rows] for part in self.parts)
        if im.size:
            phases[:] = self.m.coupling.per_phase(im)
        if ideal.size:
            ideal[:] = self.m.delivered(ib, amps, iw, im)
        flows = self.network[rows, self.flows].T
        imbalance = self.into @ flows
        scale = np.linalg.norm(self.sizes @ np.abs(flows), axis=0)
        np.divide(np.linalg.norm(imbalance, axis=0), scale, out=self.residual[at], where=scale > 0)
        self.largest[at] = np.abs(imbalance).max(axis=0)


def run_events(circuit, dt, t_end, control, events, start, given=None, keep=None) -> SimulationResult:
    """Simulate a circuit that changes during the run. See the module docstring.

    ``given`` is a linear solver other than the default one. ``keep`` names the results to keep.
    """
    from .control import Now

    started = time.perf_counter()
    dt, steps = _time_grid(dt, t_end)
    controls = [] if control is None else [control] if callable(control) else list(control)
    if not all(callable(call) for call in controls):
        raise TypeError("control must be a function or a sequence of functions")
    m = Stepper(circuit, dt, events, steps, given, start == "steady")
    try:
        return _run(circuit, m, Now, controls, steps, start, started, keep)
    finally:
        if m.coupling is not None:
            m.coupling.restore()


def _run(circuit, m, Now, controls, steps, start, started, keep):
    """The loop over all samples, and the results."""
    dt, coupling = m.dt, m.coupling
    t = dt * np.arange(steps + 1)
    if m.queue and (max(m.queue)[0] >= t[-1] or _coincident(max(m.queue)[0], t[-1])):
        raise ValueError("events must occur before t_end")
    models = [data.start(m) for data in circuit._controlled.values()]
    singles = [model for model in models if not getattr(model, "together", False)]  # their family measures the others
    samples = _Samples(circuit, m, models, singles, steps, keep,
                       ". What a control records is kept in any case" if controls else "")
    p = _pscad_sample(m) if start == "pscad" else m.steady_state(models) if m.steady else m.zero()
    damp = m.charge(models, p)
    m.remember(0, p)
    now = Now(m, models, steps + 1)
    for k in range(steps + 1):
        here, row = dt * k, samples.take(k, p)
        while m.due(here):
            m.change(heapq.heappop(m.queue)[2])
        if controls or models:
            now._move(k, here, p, row)
            if coupling is not None:
                coupling.move(p)
                for family in coupling.families:
                    family.measure(now, coupling)
            for model in singles:
                model.measure(now)
            for call in controls:
                call(now)
            for model in singles:
                model.act(now)
        fresh = m.commit(here) or damp
        if k == steps:
            break
        if coupling is not None and coupling.renewed(bool(controls), p):
            fresh = m.new = True
        there = dt * (k + 1)
        for source in m.sources.values():
            source.advance(here, there - here)
        p, damp = m.advance(p, fresh, here, there)
        if not math.isfinite(p.vu.dot(p.vu) + p.ib.dot(p.ib)):
            raise ArithmeticError(f"nonfinite voltage or current at t = {there:.12g} s")
        m.remember(k + 1, p)

    _still_waiting(m)
    found = samples.results()
    found["signals"] = {**now._recorded(), **found["signals"]}
    return SimulationResult(t=t, residual=samples.residual, residual_inf_a=samples.largest, solver=_solver_info(m),
                            events=m.log, wall_time=time.perf_counter() - started, **found)
