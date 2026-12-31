"""Solve machines and user-defined models together with the network.

As long as the currents of the models are given, the network is linear. Let v0 be the
voltages at their terminals while they draw the currents i0. Other currents i give

    v = v0 - Z (i - i0),

where column k of Z holds the voltages that one ampere into terminal k takes from
all terminals. The models add their own equations

    i = g(t, v, x),    x = past + w f(t, v, x)

for their currents and states. ``past`` and ``w`` belong to the integration rule. A
trapezoidal step of width h has x(t - h) + h/2 f(t - h) and h/2, a backward Euler
step x(t - h) and h. Newton's method solves all equations at once for v and x.

This is the compensation method (Dommel, 1971). The models never enter the nodal
matrix, so any linear solver will do, and it solves one system per time step. The
currents i0 are extrapolated from the last solutions. Then i - i0 is small, and Z
does not magnify the error of the linear solver.

No model acts directly on another one. So each correction of Newton's method first
eliminates the states of every model for itself. Only the voltages at the terminals
remain, and the network joins them. Models of the same size are eliminated together.

A step begins with a correction that needs no evaluation of the models. It takes the
slopes and currents from an extrapolation and the voltages from the network. Then most
steps need one evaluation of the smooth models, see :class:`Trust`, and one or two of the
others.

docs/models.md has the references and the checks.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

#: A solution is found when its error is below this share of the largest values so far.
ENOUGH = 1e-10
#: Share that is accepted if rounding errors prevent a better solution.
ROUNDED = 1e-7
#: Shares of a voltage and of a state that are accepted, with a warning, if a jump in a model prevents one.
ROUGH, STATE_ROUGH = 0.5, 10.0
#: New derivatives are taken if a correction leaves more than this share of the one before.
SLOW = 0.05
#: Width of the finite differences as a share of the largest values so far.
NUDGE = 1e-7
#: Below this value a state in per unit is mostly a rounding error, or a wave that just passes through zero.
NOTHING = 1e-6
#: Most corrections for one solution, and the smallest share of a correction that is tried.
MOST, SMALLEST = 200, 1e-6
#: Number of corrections after which the search may be going round in a circle.
PATIENCE = 5
#: A search begins elsewhere if the equations miss by more than this share. There rounding errors would spoil it.
FAR = 1e6
#: A value has to exceed what counted as large so far by this share before the scale of the errors follows.
GROWTH = 0.01
#: A correction may leave this many times the share that the last measured one left. It is measured this often.
CAUTION, OFTEN = 100.0, 10
#: New derivatives that only save evaluations come after at least this many solutions, and after at most so many.
WAIT, LONGEST = 10, 1000
#: Evaluations for one solution before the search looks for difficulties.
DIRECT = 5
#: Share of a correction by which the equations of the network may still miss, and the most rounds to get there.
LEFT, ROUNDS = 1e-9, 50
#: Up to this many states a full matrix is faster than a sparse one.
FULL = 150
TINY = 1e-300


def pair(a):
    """The first two columns as complex numbers, without a copy."""
    return a[..., :2].view(complex)[..., 0]


class Response:
    """What the network with one nodal matrix answers to currents at the terminals.

    The other values belong to Newton's method, see :meth:`Coupling.correction`.
    """

    __slots__ = ("nodes", "z", "w", "whole", "first", "second", "joint", "through", "odd", "rounds", "made_from")

    def __init__(self, nodes, z, w):
        self.nodes, self.z, self.w = nodes, z, w  # voltages taken from nodes and from terminals, weight of the slopes
        self.whole = self.odd = None
        self.made_from = None  # the derivatives that these matrices contain


class Family:
    """Models with equally many states and terminals. Their values lie side by side in u and y."""

    #: Coordinates of the terminals: a matrix that makes them out of the phases, or None for the phases themselves.
    frame = None
    #: Whether the derivatives turn with an angle, see :meth:`turned`.
    turns = False
    #: Whether the models are smooth, so that a correction leaves about the same share as the last time.
    smooth = False

    def __init__(self, members, width, ends):
        self.members, self.count, self.width, self.ends = members, len(members), width, ends

    def arrange(self, first, terminal):
        """Take the places in u that begin here, for the states and for the voltages."""
        self.states = slice(first, first + self.count * self.width)
        self.volts = slice(terminal, terminal + self.count * self.ends)
        # The places of the states and voltages of each model, one row for each
        self.own = np.arange(first, self.states.stop).reshape(self.count, self.width)
        self.outer = np.arange(terminal, self.volts.stop).reshape(self.count, self.ends)
        self.parts = []
        for k, data in enumerate(self.members):
            volts = slice(terminal + k * self.ends, terminal + (k + 1) * self.ends)
            self.parts.append((data, data.model, self.places(k), volts, volts.start if data.single else volts))

    def places(self, k):
        """Where the states of model k are in u."""
        return slice(self.states.start + k * self.width, self.states.start + (k + 1) * self.width)

    def owners(self):
        """All places in u of each model, with its name."""
        for k, data in enumerate(self.members):
            first, terminal = self.states.start + k * self.width, self.volts.start + k * self.ends
            yield (*range(first, first + self.width), *range(terminal, terminal + self.ends)), data.name

    def split(self, u):
        """States and voltages, with one row for each model."""
        shape = *u.shape[:-1], self.count
        return u[..., self.states].reshape(*shape, self.width), u[..., self.volts].reshape(*shape, self.ends)

    def check(self, u):
        """Raise an error if a model gives something else than numbers for all its states and terminals."""
        for data, model, states, volts, at in self.parts:
            for call, place, what in ((model.currents, volts, "terminal"), (model.derivatives, states, "state")):
                needed = place.stop - place.start
                if not needed:
                    continue
                try:
                    given = np.asarray(call(0.0, u[at], u[states]))
                except (ZeroDivisionError, OverflowError):
                    continue
                label = f"{data.name}: {call.__name__}()"
                if given.dtype.kind not in "fiub":
                    raise TypeError(f"{label} must return real numbers")
                if given.shape != (needed,) and not (given.ndim == 0 and (needed == 1 or given == 0)):
                    raise ValueError(f"{label} must return {needed} values, one for each {what}, not {given.size}")

    def evaluate(self, t, u, y):
        """Write the slopes and currents of all models for u into y."""
        for _, model, states, volts, at in self.parts:
            _ask(model, t, u[at], u[states], y, states, volts)

    def differentiate(self, t, u, y, scale):
        """Derivatives of slopes and currents, one matrix for each model, by finite differences."""
        size, states, ends = self.width + self.ends, slice(0, self.width), slice(self.width, self.width + self.ends)
        out = np.zeros((self.count, size, size))
        for k, (_, model, own, outer, at) in enumerate(self.parts):
            here, base, step = (np.concatenate((each[own], each[outer])) for each in (u, y, NUDGE * scale))
            for j in range(size):
                change = []
                for sign in (1, -1):
                    moved, found = here.copy(), np.empty(size)
                    moved[j] += sign * step[j]
                    moved.flags.writeable = False
                    volts = moved[self.width if isinstance(at, int) else ends]
                    _ask(model, t, volts, moved[states], found, states, ends)
                    change.append((found - base) / (moved[j] - here[j]))
                out[k, :, j] = _smaller(*change)
        return out

    def waves(self):
        """Angular frequency of the wave that each state and each voltage mostly follows, or 0. A row for each model.

        The states of a machine that do not alternate swing with twice the frequency of the grid when the three
        phases differ.
        """
        rates = np.zeros((self.count, self.width + self.ends))
        for row, data in zip(rates, self.members):
            if data.per_unit:
                w0, alternating = data.model._w0, data.model._alternating
                row[:] = *(w0 if name in alternating else 2 * w0 for name in data.model.states), *[w0] * self.ends
        return rates

    def turned(self, t, u):
        """Angles by which the derivatives have turned since they were made, as complex numbers, if they turn."""

    def unchanged(self, t):
        """Whether these models know that nothing changed them since the last evaluation, at the time t."""
        return False

    #: How many signals it records for all its models together, see :mod:`qtransient._record`.
    columns = 0

    def measure(self, now, coupling):
        """Whatever has to happen for all models at once after a sample."""

    def settle(self):
        """Calculate what is still missing of the signals up to this sample."""


def _ask(model, t, v, x, y, states, volts):
    """Write the slopes and currents of one model into y."""
    try:
        y[volts] = model.currents(t, v, x)
        if x.size:
            y[states] = model.derivatives(t, v, x)
    except (ZeroDivisionError, OverflowError):
        y[volts] = np.nan


def _smaller(a, b):
    """Of the differences to both sides the smaller one. So a jump close by does not look like a steep curve."""
    a, b = np.where(np.isfinite(a), a, np.inf), np.where(np.isfinite(b), b, np.inf)
    change = np.where(np.abs(b) < np.abs(a), b, a)
    return np.where(np.isfinite(change), change, 0.0)


class Smooth(Family):
    """Models with smooth equations. No curve in them bends suddenly, as it does at a limit."""

    smooth = True


class Trust:
    """What a correction leaves of the error, because the derivatives are not quite right.

    For smooth models this share is about the same as in the last solutions, or it grows with the error. So one
    evaluation is mostly enough for them. From time to time a second one measures the share anew.
    """

    def __init__(self):
        self.age = 0  # solutions since the last new derivatives
        self.forget()

    def forget(self):
        """Something jumped."""
        self.share, self.error, self.ago = 1.0, 0.0, OFTEN  # the share, for which error, and how many solutions ago
        self.wait = WAIT  # solutions before the next new derivatives

    def begin(self):
        """The search for the next solution begins."""
        self.age, self.ago = self.age + 1, self.ago + 1

    def renewed(self):
        """There are new derivatives."""
        self.age, self.ago = 0, OFTEN

    def enough(self, error):
        """Whether a correction leaves little enough of this error."""
        share = self.share * max(1.0, error / self.error) if self.ago < OFTEN else 1.0
        return error * min(1.0, CAUTION * share) <= ENOUGH

    def measure(self, before, after):
        """A correction changed the error from ``before`` to ``after``. Return whether to take new derivatives.

        With them one evaluation may be enough again. If not, the next ones wait longer.
        """
        if not (self.ago and self.age):
            return False  # only the first correction of a solution counts, and none right after new derivatives
        self.share, self.error, self.ago = after / before, before, 0
        if CAUTION * after <= ENOUGH:
            self.wait = WAIT
        elif self.age >= self.wait:
            self.wait = min(2 * self.wait, LONGEST)
            return True
        return False


class Coupling:
    """All machines and user-defined models of a circuit during one run.

    A vector u holds the states of all models and then the voltages at all
    terminals. The vector y holds the slopes of the states and the currents into the
    terminals, in the same places.
    """

    def __init__(self, models, net, dt):
        from .circuit import is_ground

        self.dt = dt
        groups = {}
        for data in models:
            groups.setdefault(data.family, []).append(data)
        self.families = [kind(members, *size) for (kind, *size), members in groups.items()]
        self.count = n = sum(family.count * family.width for family in self.families)
        size, first = n + sum(family.count * family.ends for family in self.families), 0
        node = {name: k for k, name in enumerate(net.nodes)}
        phases = np.zeros((len(net.nodes) + 1, size - n))  # +1 where a current leaves the network
        self.parts, self.place, self.names, terminal, rest = [], {}, [""] * size, n, np.zeros(size)
        self.nothing = np.full(size, TINY)  # values up to which nobody knows yet what counts as large
        for family in self.families:
            family.arrange(first, terminal)
            family.here = slice(terminal - n, family.volts.stop - n)
            first, terminal = family.states.stop, family.volts.stop
            for data, model, states, volts, at in family.parts:
                for k, ends in enumerate(zip(data.nodes, data.back), volts.start - n):
                    for sign, name in zip((1, -1), ends):
                        phases[len(net.nodes) if is_ground(name) else node[name], k] += sign
                rest[states] = [float(value) for value in model.states.values()]
                self.nothing[states] = NOTHING if data.per_unit else TINY
                self.parts.append((data, model, states, volts, at))
                self.place.update(zip(data.labels, range(volts.start - n, volts.stop - n)))
            for places, owner in family.owners():  # names: which model has each place of u
                for k in places:
                    self.names[k] = owner
        self.phases_unknown, self.phases_known = phases[net.unknown], phases[net.known]
        # The same in the coordinates in which the models calculate
        self.at_unknown, self.at_known = (self.turn_over(part) for part in (self.phases_unknown, self.phases_known))

        self.derivatives = None  # dy/du, one array for each family, a new list each time
        self.turning = next((family for family in self.families if family.turns), None)
        self.angle = None  # by which the derivatives of this family have turned since then
        self.reach = [np.zeros((f.count, f.width, f.width + f.ends)) for f in self.families]  # see _grown()
        self.chain = max(getattr(data.model, "_chain", 2) for data in models)  # states in a row that act on each other
        turns = np.empty(size)  # by which angle the wave in each place of u turns during a step
        for family in self.families:
            waves = dt * family.waves()
            turns[family.own], turns[family.outer] = waves[:, :family.width], waves[:, family.width:]
        self.ahead, self.across = 2 + 2 * np.cos(turns), 2 + 4 * np.cos(turns)  # factors for predict()
        self.even = 0  # how many of the last steps in a row were full ones
        self.smooth = [family for family in self.families if family.smooth]
        self.others = [family for family in self.families if not family.smooth]
        self.trust = Trust()
        self.path = [(0.0, rest, np.zeros(size))]  # time, u and y of up to four solutions
        self.guess = rest, self.path[0][2]  # where the next search begins
        self.here = rest  # u at the present sample
        self.sizes = np.zeros(size), np.full(size, TINY), np.zeros(size), None  # see _grown()
        self.kept = [(data.model, dict(vars(data.model))) for data in models]
        self.updated = any(data.updates for data in models)
        self.told = False  # whether a model said that it changed after the present sample
        self.asked = None, None  # currents in both coordinates, see current()
        self.leaps = []  # places in u and new values of the states that jump after the present sample
        self.rough = []  # time, model and error where a jump in its equations prevented an exact solution
        self.start()

    # ------------------------------------------------------------- the models
    def turn_over(self, ends):
        """Ends of the terminals in the coordinates of the models. The last axis has the phases."""
        return self._framed(ends, lambda part, frame: part @ frame.T)

    def per_phase(self, amps):
        """Currents into the terminals from those in the coordinates of the models."""
        return self._framed(amps, lambda part, frame: part @ frame)

    def current(self, name, amps):
        """Current into the terminal with this name. ``amps`` has all of them in the coordinates of the models."""
        if self.asked[0] is not amps:
            self.asked = amps, self.per_phase(amps)
        return float(self.asked[1][self.place[name]])

    def _framed(self, values, change):
        if all(family.frame is None for family in self.families):
            return values
        values = values.copy()
        for family in self.families:
            if family.frame is not None:
                part = values[..., family.here].reshape(*values.shape[:-1], family.count, family.ends)
                values[..., family.here] = change(part, family.frame).reshape(values[..., family.here].shape)
        return values

    def start(self):
        """Check what the models give at rest, where all voltages are zero."""
        u = self.here
        with np.errstate(all="ignore"):
            for family in self.families:
                family.check(u)
            y = self.evaluate(0.0, u)
        self.probe = 0.0, u, y  # the last solution at which the models were evaluated
        if not np.isfinite(y[:self.count]).all():
            name = self.names[int(np.argmin(np.isfinite(y)))]
            raise ValueError(f"{name}: derivatives() must be finite at rest, where all voltages are zero")

    def connect(self, volts, settled):
        """Begin at these voltages instead of zero.

        ``settled`` has pairs of a running model in steady state and the values of its states. The
        currents of all other models start after t = 0.
        """
        u, n, begun = np.concatenate((self.here[:self.count], volts)), self.count, np.zeros(volts.size, dtype=bool)
        for running, states in settled:
            u[running.place] = states
            begun[running.volts.start - n:running.volts.stop - n] = True
        y = self.evaluate(0.0, u)
        first = y.copy()
        first[n:] = np.where(begun, y[n:], 0.0)
        self.path = [(0.0, u, first)]
        self.guess, self.here = (u, first), u
        self.sizes = self._grown(self.sizes, u)
        self.probe = 0.0, u, y
        self.told = not np.array_equal(first, y)  # then the first step is like one after a change

    def evaluate(self, t, u, families=None, y=None):
        """Slopes and currents of all models for u. With ``families`` only these get new values in y."""
        u.flags.writeable = False  # the models only read it
        y = np.empty(u.size) if y is None else y
        for family in self.families if families is None else families:
            family.evaluate(t, u, y)
        return y

    def differentiate(self, t, u, y, scale):
        """Derivatives of slopes and currents by finite differences."""
        self.derivatives = [family.differentiate(t, u, y, scale) for family in self.families]
        self.angle = None
        self.trust.renewed()
        self.reach = [self.dt / 2 * np.abs(d[:, :family.width]) for family, d in zip(self.families, self.derivatives)]

    def renew(self):
        """The equations of a model have another form from now on."""
        self.derivatives, self.told = None, True

    def jump(self, places, values):
        """Give the states at these places of u new values after the present sample."""
        self.leaps.append((places, values))
        self.told = True

    def renewed(self, controlled, point):
        """Whether a model changed since the last solution. With ``controlled`` a control could have done it.

        States that jumped get their new values here, also in ``point``, where the next step begins.
        """
        told, self.told = self.told, False
        if self.leaps:
            t, u, y = self.path[-1]
            u = u.copy()
            for places, values in self.leaps:
                u[places] = values
            self.leaps, self.path[-1], point.x = [], (t, u, y), u[:self.count]
            self.guess = u, y
            self.probe = t, u, self.evaluate(t, u)
        return told or (controlled or self.updated) and self.changed()

    def changed(self):
        """Whether the models give new values at the last solution, because something changed them since."""
        t, u, y = self.probe
        unknown = [family for family in self.families if not family.unchanged(t)]
        if not unknown:
            return False
        with np.errstate(all="ignore"):
            now = self.evaluate(t, u, unknown, y.copy())
        self.probe = t, u, now
        return not ((now == y).all() or np.array_equal(now, y, equal_nan=True))

    def restore(self):
        """Give the models back the attributes from before the run."""
        for model, attributes in self.kept:
            vars(model).clear()
            vars(model).update(attributes)

    # ------------------------------------------------------- the joint solution
    def move(self, point):
        """Go to a new sample."""
        self.here = np.concatenate((point.x, point.ends))
        self.here.flags.writeable = False

    def forget(self):
        """Begin a new path at the last solution. Nothing is extrapolated through a jump."""
        self.path, self.even = self.path[-1:], 0
        self.trust.forget()

    def predict(self, t):
        """Currents at the time t, extrapolated from the last solutions.

        Two solutions continue a straight line. Three of them, one full step apart, continue a constant and a wave,
        and four a straight line and a wave. :meth:`Family.waves` has the frequencies.
        """
        path = self.path
        at, u, y = path[-1]
        full = abs(t - at - self.dt) < 1e-6 * self.dt
        if full and self.even > 2:
            u, y = (self.ahead * (path[3][k] + path[1][k]) - self.across * path[2][k] - path[0][k] for k in (1, 2))
        elif full and self.even == 2:
            u, y = ((self.ahead - 1) * (path[-1][k] - path[-2][k]) + path[-3][k] for k in (1, 2))
        elif len(path) > 1 and t - at <= 2 * (at - path[-2][0]):
            share = (t - at) / (at - path[-2][0])
            u, y = u + share * (u - path[-2][1]), y + share * (y - path[-2][2])
        self.guess = u, y
        return y[self.count:]

    def _eliminate(self, response):
        """Newton's matrix with the present derivatives, without the states of the models.

        ``first`` gives the changes of all states and currents that follow from what the equations miss, as long as
        the voltages stay. ``second`` gives what the voltages add. In between, the network finds the voltages.
        """
        z, w, n = response.z, response.w, self.count
        first, second, admittance, share = [], [], np.zeros(z.shape), 0.0
        for family, d in zip(self.families, self.derivatives):
            s = family.width
            inner = w * d[:, :s, :s]
            own = np.eye(s) + inner @ np.linalg.inv(np.eye(s) - inner)  # so without rounding errors for constant states
            per_volt = own @ (w * d[:, :s, s:])
            given = d[:, s:, s:] + d[:, s:, :s] @ per_volt
            first.append(np.concatenate((own, d[:, s:, :s] @ own), axis=1))
            second.append(np.concatenate((per_volt, given), axis=1))
            if family.turns:
                # Two parts of the currents that a voltage causes: one turns with it, the other one against it. The
                # second depends on the angle of the machine, so correction() adds it afterwards.
                (a, b), (c, e) = given[:, 0, :2].T, given[:, 1, :2].T
                even, response.odd, given = (a + e + 1j * (c - b)) / 2, (a - e + 1j * (c + b)) / 2, given.copy()
                given[:, 0, 0] = given[:, 1, 1] = even.real
                given[:, 1, 0], given[:, 0, 1] = even.imag, -even.imag
                share = (np.abs(response.odd) / np.maximum(np.abs(even), TINY)).max()
            admittance[family.outer[:, :, None] - n, family.outer[:, None] - n] = given
        network = np.eye(len(z)) + z @ admittance
        response.joint = np.linalg.inv(network)
        response.through, response.rounds, response.made_from = response.joint @ z, 0, self.derivatives
        if share:
            # Every round leaves a share of what the second part does. A weak network magnifies the rest.
            ends = np.abs(response.through[:, self.turning.here]).reshape(len(z), *self.turning.outer.shape)
            share = min(share, ((ends[..., 0] + ends[..., 1]) @ np.abs(response.odd)).max())
            left = share * np.abs(network).sum(axis=1).max()
            while left > LEFT and response.rounds < ROUNDS:
                left, response.rounds = left * share, response.rounds + 1
        response.first = self._together(first, [family.own[:, None] for family in self.families], n)
        response.second = self._together(second, [family.outer[:, None] - n for family in self.families], len(z))
        if n <= FULL and self.turning is None:
            volts = np.concatenate((-response.through @ response.first[n:], response.joint), axis=1)
            both = response.second @ volts
            both[:, :n] += response.first
            slopes = (both[:n] - np.eye(*both[:n].shape)) / w
            response.whole = np.concatenate((both[:n], volts, slopes, both[n:]))

    def _together(self, blocks, columns, count):
        """One matrix with ``count`` columns from the blocks of all models. A row for each state and each current."""
        rows = [np.concatenate((family.own, family.outer), axis=1)[:, :, None] for family in self.families]
        shape = len(self.names), count
        if self.count <= FULL:
            out = np.zeros(shape)
            for block, row, column in zip(blocks, rows, columns):
                out[row, column] = block
            return out
        places = (np.concatenate([np.broadcast_to(at, block.shape).ravel() for at, block in zip(ats, blocks)])
                  for ats in (rows, columns))
        out = sp.csr_array((np.concatenate([block.ravel() for block in blocks]), tuple(places)), shape)
        out.eliminate_zeros()  # not every state of a composite load acts on all others
        return out

    def correction(self, response, left):
        """Newton's correction for what the equations miss, and by how much it changes the slopes and currents."""
        if response.made_from is not self.derivatives:
            self._eliminate(response)
        n, size = self.count, left.size
        if response.whole is not None:
            both = response.whole @ left
            return both[:size], both[size:]
        if self.angle is None:
            both = response.first @ left[:n]
            volts = self._join(response, left[n:], both[n:], response.odd)
            both += response.second @ volts
        else:  # the matrices hold where the machines were when the derivatives were made, so turn there and back
            forth, back = self.angle, self.angle.conj()
            both = response.first @ self._turned(left[:n], back)
            volts = self._join(response, left[n:], self._turned(both[n:], forth, True), response.odd * forth * forth)
            both += response.second @ self._turned(volts, back, True)
            both = np.concatenate((self._turned(both[:n], forth), self._turned(both[n:], forth, True)))
        change = np.concatenate(((both[:n] - left[:n]) / response.w, both[n:]))
        both[n:] = volts
        return both, change

    def _join(self, response, left, amps, odd):
        """Changes of the voltages when the models draw these currents more."""
        first = volts = response.joint @ left - response.through @ amps
        if response.rounds:
            more = np.zeros(volts.size)
            against = self._pairs(more, True)
        for _ in range(response.rounds):
            np.multiply(odd, self._pairs(volts, True).conj(), out=against)
            volts = first - response.through @ more
        return volts

    def _pairs(self, values, ends=False):
        """What belongs to the axes alpha and beta of the turning machines, as complex numbers: states or terminals."""
        family = self.turning
        if ends:
            return pair(values[family.here].reshape(family.count, family.ends))
        return pair(values[family.states].reshape(family.count, family.width))

    def _turned(self, values, angle, ends=False):
        values = values.copy()
        pairs = self._pairs(values, ends)
        pairs *= angle
        return values

    def solve(self, response, v0, i0, past, t):
        """Currents, states and slopes at the time t. Without the change i - i0 the voltages would be v0."""
        n, last = self.count, self.path[-1][1]

        def missing(u, y):
            r = u.copy()
            r[:n] -= past + response.w * y[:n]
            r[n:] += response.z @ (y[n:] - i0) - v0
            return r

        failed = None
        with np.errstate(all="ignore"):
            if self.derivatives and self.turning is not None:
                self.angle = self.turning.turned(t, self.guess[0])
            try:
                found = self._directly(response, missing, past, t, v0) if self.derivatives else None
            except np.linalg.LinAlgError:
                found = None
            for start in () if found else self._starts(response, missing, past, t, v0):
                try:
                    u, y, errors, points = self._newton(response, missing, t, *start)
                except np.linalg.LinAlgError:
                    errors, points = np.full(last.size, np.inf), []
                if errors.max() <= ROUNDED:
                    break
                name = self.names[int(errors.argmax())]
                beside = self._beside_a_jump(response, missing, t, points)
                if beside is not None:
                    self.rough.append((t, name))
                    u, y = beside
                    break
                failed, self.derivatives = failed or name, None
            else:
                if not found:
                    raise ArithmeticError(
                        f"found no solution for the model {failed!r} and the network at t = {t:.12g} s. Perhaps it "
                        "takes more power than the network can deliver, or its current is discontinuous. A load whose "
                        "current falls when the voltage rises needs a capacitor at its terminals")
                u, y = found
        self.sizes = self._grown(self.sizes, u)
        step = t - self.path[-1][0]
        self.even = self.even + 1 if abs(step - self.dt) < 1e-6 * self.dt else 0
        self.path = [*self.path[-3:], (t, u, y)] if step > 0 else [(t, u, y)]
        return y[n:], u[:n], y[:n]

    def _first(self, response, past, v0):
        """What follows from the extrapolated slopes and currents without an evaluation of the models."""
        (u, y), n = self.guess, self.count
        left = u.copy()
        left[:n] -= past + response.w * y[:n]
        left[n:] -= v0
        return u - self.correction(response, left)[0]

    def _directly(self, response, missing, past, t, v0):
        """Newton's method without a search, the usual way. Return u and y, or None if it does not get closer quickly.

        Smooth models are evaluated until :class:`Trust` says that it is enough, and then follow their derivatives. The
        other ones are evaluated until the error is small.
        """
        trust, scale, last, missed = self.trust, self.sizes[1], None, 0.0
        sure, fresh = not self.smooth, False  # whether the smooth ones are done, whether the derivatives are new
        trust.begin()
        u = self._first(response, past, v0)
        y = self.evaluate(t, u)
        self.probe = t, u, y
        for _ in range(DIRECT):
            left = missing(u, y)
            size = np.abs(left)
            if not (size <= FAR * scale).all():
                return None
            step, change = self.correction(response, left)
            errors, rates = np.abs(step) / scale, 1.0
            if last is not None:
                before, after = float(last.max()), float(errors.max())
                renew = not sure and trust.measure(before, after)
                if after < SLOW * before and not renew:
                    # Some voltages and states can settle much later than the one that changes most
                    rates = np.minimum(np.maximum(errors / np.maximum(last, TINY), after / before), 1.0)
                elif fresh:
                    return None
                else:
                    y = self.evaluate(t, u, self.smooth, y) if sure else y
                    self.differentiate(t, u, y, np.where(scale > self.nothing, scale, 1.0))
                    left = missing(u, y)
                    step, change = self.correction(response, left)
                    errors, size, fresh = np.abs(step) / scale, 0.0, True
            sure = sure or trust.enough(float(errors.max()))
            # Derivatives from elsewhere can be far too large. Then a correction is small although much is missing.
            if sure and (not self.others or (errors * rates).max() <= ENOUGH and (
                    size <= np.maximum(ENOUGH * scale, missed / 2)).all()):
                return u - step, y - change
            u, last, missed = u - step, errors, np.abs(left)
            y = self.evaluate(t, u, self.others, y - change) if sure else self.evaluate(t, u)
        return None

    def _starts(self, response, missing, past, t, v0):
        """Points from which to search for a solution, with what their equations miss. The first is mostly enough."""
        last, far, finite, n = self.path[-1][1], [], False, self.count

        def guesses():
            if self.derivatives is not None:
                try:
                    yield self._first(response, past, v0)
                except np.linalg.LinAlgError:
                    pass
            yield self.guess[0]
            yield last
            yield np.concatenate((last[:n], v0))

        for u in guesses():
            y = self.evaluate(t, u)
            left, sizes = missing(u, y), self._grown(self.sizes, u)
            share = (np.abs(left) / sizes[1]).max()
            if share < FAR:
                finite = True
                yield u, y, left, sizes
            elif np.isfinite(y).all():  # an extrapolated voltage can lie where a model is very steep
                finite = True
                far.append((share, (u, y, left, sizes)))
            else:
                strange = self.names[int(np.argmin(np.isfinite(y)))]
        if not finite:
            raise ArithmeticError(f"the model {strange!r} gives no finite values at t = {t:.12g} s")
        yield from (start for _, start in sorted(far, key=lambda pair: pair[0]))

    def _newton(self, response, missing, t, u, y, left, sizes):
        """Newton's method. The next correction measures the progress of a line search (Deuflhard, 1974).

        Return u, y, an estimate of the relative errors of u and the last points (u, y) of a longer search.
        """
        n = self.count
        if self.derivatives is None:
            scale = sizes[1].copy()
            if scale[-1] <= TINY:  # the first step from rest: take the voltages without the models
                scale[n:] = np.abs(left[n:]).max()
            self.differentiate(t, u, y, np.where(scale > self.nothing, scale, 1.0))
        step, change = self.correction(response, left)
        errors = np.abs(step) / sizes[1]
        # Shares by which corrections shrink, share of the next one to take, whether the derivatives belong to u.
        rates, part, current = np.ones(u.size), 1.0, False
        shrinks = np.zeros(u.size, dtype=bool)  # which equations came closer to a solution
        points, visited = [], []  # all points and those that were an improvement
        for tries in range(MOST):
            # Derivatives from elsewhere can be far too large. Then a correction is small although much is missing.
            if (errors * rates).max() <= ENOUGH and (
                    current or (shrinks | (np.abs(left) <= ENOUGH * sizes[1])).all()):
                self.probe = t, u, y
                return u - step, y - change, errors * rates, points
            trial = u - part * step
            found = self.evaluate(t, trial)
            if tries > PATIENCE:
                points = [*points[-9:], (trial, found)]
            remains = missing(trial, found)
            after, more = self.correction(response, remains)
            grown = self._grown(sizes, trial)
            before, rest = np.abs(step) / grown[1], np.abs(after) / grown[1]
            # States can follow the voltages very steeply. So they count only when the voltages have settled.
            first = n if before[n:].max() > ROUNDED else 0
            if rest[first:].max() < (1 - part / 2) * before[first:].max():
                rate = rest.max() / before.max() if part == 1 else 1.0
                # Some voltages and states can settle much later than the one that changes most.
                rates = np.minimum(np.maximum(rest / np.maximum(before, TINY), rate), 1.0)
                shrinks = np.abs(remains) <= np.abs(left) / 2
                u, y, left, step, change, current = trial, found, remains, after, more, False
                sizes = self._grown(self.sizes, u)  # without the points before, which can be far away
                errors = np.abs(step) / sizes[1]
                renew = (part < 1 or rate > SLOW) and (errors * rates).max() > ENOUGH
                part = min(1.0, 2 * part)
                if tries > PATIENCE:
                    if any((np.abs(u - old) <= 1e-9 * sizes[1]).all() for old in visited):
                        break  # the search goes round in a circle or creeps
                    visited = [*visited[-5:], u]
            elif current:
                if part < SMALLEST or errors.max() <= ROUNDED:
                    break
                part, renew = part / 2, False
            else:
                part, renew = 1.0, True
            if renew:
                self.differentiate(t, u, y, sizes[1])
                step, change = self.correction(response, left)
                errors, rates, current = np.abs(step) / sizes[1], np.ones(u.size), True
        self.probe = t, u, y
        return u, y, errors, [*points, (u, y)]

    def _beside_a_jump(self, response, missing, t, points):
        """The point next to a jump in the models that fits best, or None if there is no jump among the points.

        No exact solution may exist where the currents or slopes jump. The integration
        rule and the network then get what the models say on one side of the jump.
        """
        points = [point for point in points if np.isfinite(point[1]).all()]
        if len(points) < 2:
            return None
        n, scale = self.count, self._grown(self.sizes, points[-1][0])[1]

        def apart(p, q):
            """What the difference between two evaluations does to the states and voltages."""
            change = p[1] - q[1]
            return (np.abs(np.concatenate((response.w * change[:n], response.z @ change[n:]))) / scale).max()

        a = points[-1]
        b = max(points[:-1], key=lambda point: apart(a, point))
        whole = apart(a, b)
        for _ in range(20):
            u = (a[0] + b[0]) / 2
            middle = u, self.evaluate(t, u)
            a, b = (a, middle) if apart(a, middle) >= apart(middle, b) else (middle, b)
        if not apart(a, b) > 1e-3 * whole:
            return None  # what looked like a jump was smooth
        misses = [np.abs(missing(*point)) / scale for point in (a, b)]
        miss, (u, y) = min(zip(misses, (a, b)), key=lambda each: each[0].max())
        if not (miss[n:].max() <= ROUGH and (miss[:n] <= STATE_ROUGH).all()):
            return None
        self.probe = t, u, y
        return u - missing(u, y), y

    def _grown(self, sizes, u):
        """The largest values so far with those of u, what counts as large for each place of u, and when both change.

        For a voltage this is the largest voltage at any terminal. For a state it can be
        more than its own largest value, namely the change that all others could cause in
        half a step, because this change limits how well the state is known.
        """
        size = np.abs(u)
        if sizes[3] is self.reach and (size <= sizes[2]).all():
            return sizes
        n, top = self.count, np.maximum(sizes[0], size)
        top[n:] = top[n:].max()
        scale = np.maximum(top, self.nothing)
        for _ in range(self.chain):  # a voltage can act on a state through another one
            for family, reach in zip(self.families, self.reach):
                own = np.concatenate(family.split(scale), axis=1)[..., None]
                scale[family.states] = np.maximum(scale[family.states], (reach @ own).ravel())
        return top, scale, (1 + GROWTH) * scale, self.reach
