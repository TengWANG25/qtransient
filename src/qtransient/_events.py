"""Time loop for circuits that change during a run: events, controls and diodes.

:func:`qtransient.simulate` uses this loop as soon as a circuit has a diode or
the call has a ``control`` or ``events``. Between changes it takes the same
trapezoidal steps as the fixed loop in :mod:`qtransient.emt`. At a change it

1. finds the instant. A step is cut at every switching time that is known
   beforehand. A diode turns at the zero crossing of its own voltage or current
   and a tripped breaker opens at its next current zero. Linear interpolation
   between the two ends of the step locates these crossings (Kuffel et al., 1997).
2. keeps inductor currents and capacitor voltages and settles the diodes. The
   states of all diodes have to agree with their voltages and currents. This is
   a linear complementarity problem, solved by principal pivoting (Judice and
   Pires, 1994).
3. damps what the jump would excite. The trapezoidal rule alone would let some
   voltages alternate in sign from sample to sample. Two backward Euler steps
   prevent this, as in the critical damping adjustment (Marti and Lin, 1989).
   Here each covers a tenth of the time step instead of half of it, so their
   first-order error is 25 times smaller. The rest of the step uses the
   two-stage diagonally implicit Runge-Kutta method, which is second order and
   damps strongly too (Alexander, 1977; Noda et al., 2009). After a change late
   in its step too little time is left for all this. Then the next step does the
   same once more.

Results stay on the uniform grid. docs/control.md has the equations, the
references and the checks.
"""

from __future__ import annotations

import heapq
import math
import time
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
from scipy.linalg.lapack import dpotrf, dpotrs
from scipy.sparse.linalg import splu

from .emt import _check_floating, _compile, _start_values, _time_grid
from .line import Waves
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
#: Width of each of the two backward Euler steps after a change, in time steps.
SHORT = 0.1
#: Share of its step that a stage of the Runge-Kutta method covers.
STAGE = 1 - math.sqrt(0.5)
#: If a change leaves less than this share of its step, the next step is damped as well.
LATE = 0.3
#: Share of the largest voltage and current, now or right after a change so far,
#: that counts as zero when a diode is watched during a step, and when its state
#: is chosen after a change.
WATCH, CHOOSE = 1e-9, 1e-12
NONE = np.zeros(0, dtype=int)
NO_CURRENT = np.zeros(0)


class _Driven:
    """A source driven by the control: linear between the values at two samples."""

    __slots__ = ("start", "width", "first", "last", "target")

    def __init__(self, value):
        self.start, self.width, self.first, self.last, self.target = 0.0, 1.0, value, value, value

    def __call__(self, t):
        return self.first + (self.last - self.first) * ((t - self.start) / self.width)

    def advance(self, start, width):
        """Move from the present value to the target during the next step."""
        self.start, self.width, self.first, self.last = start, width, self.last, self.target


class _Point:
    """All voltages and currents at one instant.

    ``vu`` and ``vk`` are the unknown and the prescribed node voltages, ``vb``
    and ``ib`` the branch voltages and currents, ``amps`` the current sources and
    ``iw`` the currents into the ends of transmission lines.
    """

    __slots__ = ("vu", "vk", "vb", "ib", "amps", "iw")

    def __init__(self, vu, vk, vb, ib, amps, iw):
        self.vu, self.vk, self.vb, self.ib, self.amps, self.iw = vu, vk, vb, ib, amps, iw

    def towards(self, other, part):
        """Linear interpolation. Only quantities that do not jump are used afterwards."""
        return _Point(*(getattr(self, name) + part * (getattr(other, name) - getattr(self, name))
                        for name in self.__slots__))


class _Matrix:
    """Conductances and solver for one combination of switch states and one step width."""

    __slots__ = ("ratio", "y", "dynamic", "c", "solve", "entries")

    def __init__(self, ratio, y, dynamic, c, solve, entries):
        self.ratio, self.y, self.dynamic, self.c = ratio, y, dynamic, c
        self.solve, self.entries = solve, entries


class Stepper:
    """State of one event-driven run. Controls see it through :class:`qtransient.control.Now`."""

    def __init__(self, circuit, dt, events, steps=math.inf):
        self.dt = dt
        net = self.net = _compile(circuit, dt, open_resistors=frozenset(), events=True, lines=True)
        self.branch = {name: j for j, name in enumerate(net.br_names)}
        self.terminals = {name: parts for model in circuit._models.values()
                          for name, parts in model.currents.items()}
        nb, n = len(net.br_names), len(net.nodes)
        elements = {el.name: el for el in circuit.elements}

        # Incidence of branches on unknown and prescribed nodes. Ground is dropped.
        j = np.arange(nb)
        inc = sp.csr_matrix((np.r_[np.ones(nb), -np.ones(nb)], (np.r_[j, j], np.r_[net.br_a, net.br_c])),
                            shape=(nb, n + 1))[:, :n].tocsc()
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
        self.coupled = None
        if net.br_matrix is not None:
            pick = sp.diags(net.is_l.astype(float))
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
        self.tripping: dict[str, int] = {}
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
            self.waves, at = Waves(self.lines, dt, steps), self.lines.at.tocsc()
            parts = at[:, net.unknown], at[:, net.known], self.lines.conductance[net.unknown][:, net.unknown]
            self.w_u, self.w_k, self.g_w = [part.toarray() for part in parts] if self.dense else parts
            self.jumps: list = []  # of the waves that leave, since the last sample

        self.kept: OrderedDict = OrderedDict()
        self.kept_entries = 0
        self.ready: dict = {}  # matrices of the present states, by width
        # Widths whose matrices are kept: a full step and the two parts of one after a change.
        self.widths = (dt, 2 * SHORT * dt, 2 * STAGE * (dt - 2 * (SHORT * dt)))
        self.anchored: set[bytes] = set()
        self.factorizations = self.solves = 0
        self.log: list = []
        self.touched: dict = {}
        self.new = False  # whether a change happened since the last damped steps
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

    # ------------------------------------------------------------- the network
    def zero(self):
        """The network at rest."""
        nb = len(self.net.br_names)
        ends = 0 if self.lines is None else len(self.lines.nodes)
        return _Point(np.zeros(self.net.unknown.size), np.zeros(self.net.known.size),
                      np.zeros(nb), np.zeros(nb), np.zeros(len(self.currents)), np.zeros(ends))

    def _nodal(self, y):
        """Nodal matrix of uncoupled branches with conductances y."""
        if self.dense:
            return self.at @ (y[:, None] * self.a)
        return (self.at @ sp.diags(y) @ self.a).tocsc()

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
        if self.dense:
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

    def _solve(self, matrix, history, t, sources=None):
        """Node voltages, then branch voltages and currents, at time t."""
        if sources is None:
            vk = np.array([wf(t) for wf in self.ideal], dtype=float)
            series = [wf(t) for _, wf in self.norton]
            amps = np.array([wf(t) for wf in self.currents], dtype=float)
        else:
            vk, series, amps = sources
        for (b, _), value in zip(self.norton, series):
            self.emf[b] = value
        prescribed = self.k @ vk if vk.size else 0.0
        drive = matrix.y * (prescribed - self.emf) + history
        if self.coupled is not None and vk.size:
            drive = drive + matrix.ratio * (self.coupled @ prescribed)
        b = -(self.at @ drive)
        if amps.size:
            b = b + self.inject @ amps
        iw = NO_CURRENT
        if self.lines is not None:
            iw = self.waves.arriving(t / self.dt) + self.lines.y @ (self.w_k @ vk)
            b = b - iw @ self.w_u
        vu = matrix.solve(b)
        self.solves += 1
        own = self.a @ vu
        ib = matrix.y * own + drive
        if self.coupled is not None:
            ib = ib + matrix.ratio * (self.coupled @ own)
        if self.lines is not None:
            iw = iw + self.lines.y @ (self.w_u @ vu)
        return _Point(vu, vk, own + prescribed, ib, amps, iw)

    def leaving(self, p):
        """The waves that leave the ends of the lines at this point."""
        return self.waves.leaving(self.w_u @ p.vu + self.w_k @ p.vk, p.iw)

    def remember(self, step, p):
        """Keep the waves of this sample.

        A jump between two samples would travel as a ramp from one to the other,
        with its middle at the wrong time. A share of the jump moves to the sample
        before it, or stays out of the sample after it, so that the middle is right.
        """
        if self.lines is None:
            return
        w = self.leaving(p)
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
            through = through + matrix.ratio * (self.coupled @ p.vb)
        return self._solve(matrix, self.sign * (p.ib + through), t)

    def euler(self, matrix, p, t, sources=None):
        """Point after p by backward Euler. The matrix has to be made for twice its width."""
        return self._solve(matrix, np.where(self.net.is_l, p.ib, 0.0) - matrix.c * p.vb, t, sources)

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
        after, width = t + width, 2 * width
        if not self.diodes.size:
            matrix = self.matrix(width)
            return matrix, self.euler(matrix, p, after)
        fewest, chances, share = self.diodes.size + 1, 3, CHOOSE
        patience = 20 + 5 * self.diodes.size
        for tries in range(1, 8 * patience):
            matrix = self.matrix(width)
            q = self.euler(matrix, p, after)
            wrong, _ = self.wrong(q, share)
            if not wrong.size:
                for d in np.flatnonzero(self.settled != self.on):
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

    def schedule(self, event):
        """Queue a change. Events at the same time keep their order."""
        self.check(event)
        heapq.heappush(self.queue, (float(event.time_s), self.count, event))
        self.count += 1

    def change(self, event):
        """Give a switch or resistor its new state. :meth:`commit` puts it into the network."""
        name = event.resistor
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
        return changed

    def trip(self, name):
        """Open a switch at the next zero of its current."""
        if name not in self.ohms:
            raise ValueError(f"{name!r} must name an existing switch or resistor")
        if self.closed[name]:
            self.tripping[name] = self.branch[name]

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
                return float(self.delivered(p.ib, p.amps, p.iw)[i])
        ends = [] if self.lines is None else self.lines.currents
        if name in ends:
            return float(p.iw[ends.index(name)])
        inside = [label for label in [*self.terminals, *ends] if label.startswith(f"{name}.")]
        if inside:
            raise KeyError(f"{name!r} has several currents: {', '.join(inside)}")
        raise KeyError(f"no element named {name!r}")

    def delivered(self, ib, amps, iw):
        """Currents that the ideal sources deliver, at one point or with one point per row."""
        out = ib @ self.k + amps @ self.drawn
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
        for name, j in self.tripping.items():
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
                pieces = [(p, self.trapezoidal(self.matrix(width), p, stop), ta, stop)]
            for left, right, t1, t2 in pieces:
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
            p, ta, fresh = left.towards(right, share), at, True
            self.turn(kind, item, at)
        raise ArithmeticError(f"more than {most} changes in one step at t = {ta:.12g} s")

    def after_change(self, p, ta, tb, width):
        """Go from a change at ta to tb. Yield pairs of points with their times."""
        short = min(SHORT * self.dt, width / 2)
        matrix, q = self.settle(short, p, ta)
        if self.new:
            self.changed = ta
            if self.lines is not None:
                self.jumps.append((ta, self.leaving(q) - self.leaving(p)))
        self.new = False
        yield p, q, ta, ta + short
        r = self.euler(matrix, q, ta + 2 * short)
        yield q, r, ta + short, ta + 2 * short
        rest = width - 2 * short
        if rest > SNAP * self.dt:
            matrix, middle = self.matrix(2 * STAGE * rest), tb - (1 - STAGE) * rest
            q = self.euler(matrix, r, middle)
            yield r, q, tb - rest, middle
            yield q, self.euler(matrix, r.towards(q, 1 / STAGE - 1), tb), middle, tb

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


def _staircase(steps, pairs):
    """Recorded values on the whole grid: each one stays until the next."""
    out = np.full(steps + 1, np.nan)
    for (step, value), (after, _) in zip(pairs, pairs[1:] + [(steps + 1, None)]):
        out[step:max(after, step + 1)] = value
    return out


def run_events(circuit, dt, t_end, control, events, start) -> SimulationResult:
    """Simulate a circuit with events, controls or diodes. See the module docstring."""
    from .control import Now

    started = time.perf_counter()
    dt, steps = _time_grid(dt, t_end)
    controls = [] if control is None else [control] if callable(control) else list(control)
    if not all(callable(call) for call in controls):
        raise TypeError("control must be a function or a sequence of functions")
    m = Stepper(circuit, dt, events, steps)
    net = m.net
    t = dt * np.arange(steps + 1)
    if m.queue and (max(m.queue)[0] >= t[-1] or _coincident(max(m.queue)[0], t[-1])):
        raise ValueError("events must occur before t_end")
    p = m.zero() if start == "rest" else _pscad_sample(m)
    vu, vk, ib, amps, iw = (np.zeros((steps + 1, part.size)) for part in (p.vu, p.vk, p.ib, p.amps, p.iw))
    vu[0], vk[0], ib[0], amps[0], iw[0] = p.vu, p.vk, p.ib, p.amps, p.iw
    m.remember(0, p)
    models = [data.start(m, steps) for data in circuit._controlled.values()]
    now = Now(m, models)
    damp = False
    for k in range(steps + 1):
        here = float(t[k])
        while m.due(here):
            m.change(heapq.heappop(m.queue)[2])
        if controls or models:
            now._move(k, here, p)
            for model in models:
                model.measure(now)
            for call in controls:
                call(now)
            for model in models:
                model.act(now)
        fresh = m.commit(here) or damp
        if k == steps:
            break
        there = float(t[k + 1])
        for source in m.sources.values():
            source.advance(here, there - here)
        p, damp = m.advance(p, fresh, here, there)
        if not math.isfinite(p.vu.dot(p.vu) + p.ib.dot(p.ib)):
            raise ArithmeticError(f"nonfinite voltage or current at t = {there:.12g} s")
        vu[k + 1], vk[k + 1], ib[k + 1], amps[k + 1], iw[k + 1] = p.vu, p.vk, p.ib, p.amps, p.iw
        m.remember(k + 1, p)

    volts = np.zeros((steps + 1, len(net.nodes)))
    volts[:, net.unknown], volts[:, net.known] = vu, vk
    series = set(m.series.values())
    currents = {name: ib[:, j] for j, name in enumerate(net.br_names) if j not in series}
    delivered = m.delivered(ib, amps, iw)
    for i, (name, *_) in enumerate(net.ideal_v):
        currents[name] = delivered[:, i]
    for name, b in m.series.items():
        currents[name] = -ib[:, b]
    for col, (name, *_) in enumerate(net.isrc):
        currents[name] = amps[:, col]

    # Kirchhoff's current law at every free node, from the stored currents.
    imbalance = ib @ m.a - amps @ m.inject.T
    total = np.abs(ib) @ abs(m.a) + np.abs(amps) @ np.abs(m.inject.T)
    if m.lines is not None:
        currents.update((name, iw[:, j]) for j, name in enumerate(m.lines.currents))
        imbalance, total = imbalance + iw @ m.w_u, total + np.abs(iw) @ m.w_u
    scale = np.linalg.norm(total, axis=1)
    residual = np.linalg.norm(imbalance, axis=1)
    return SimulationResult(
        t=t, nodes=list(net.nodes), voltages=volts, currents=circuit._reported(currents),
        residual=np.divide(residual, scale, out=np.zeros(steps + 1), where=scale > 0),
        residual_inf_a=np.abs(imbalance).max(axis=1),
        solver=dict(name="lu", method="trapezoidal, damped after each change",
                    solves=m.solves, factorizations=m.factorizations),
        signals={**{name: _staircase(steps, pairs) for name, pairs in now.signals.items()},
                 **{name: column for model in models for name, column in model.signals()}},
        events=m.log, wall_time=time.perf_counter() - started,
    )
