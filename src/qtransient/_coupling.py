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

docs/models.md has the references and the checks.
"""

from __future__ import annotations

import numpy as np

from .circuit import is_ground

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
#: Below this value a state in steady state is mostly a rounding error, or a wave that just passes through zero.
NOTHING = 1e-6
#: Most corrections for one solution, and the smallest share of a correction that is tried.
MOST, SMALLEST = 200, 1e-6
#: Number of corrections after which the search may be going round in a circle.
PATIENCE = 5
#: A search begins elsewhere if the equations miss by more than this share. There rounding errors would spoil it.
FAR = 1e6
TINY = 1e-300


class Response:
    """What the network with one nodal matrix answers to currents at the terminals."""

    __slots__ = ("nodes", "z", "w", "inverse", "made_from")

    def __init__(self, nodes, z, w):
        self.nodes, self.z, self.w = nodes, z, w  # voltages taken from nodes and from terminals, weight of the slopes
        self.inverse = self.made_from = None  # inverse of Newton's matrix, and the derivatives that it contains


class Coupling:
    """All machines and user-defined models of a circuit during one run.

    A vector u holds the states of all models and then the voltages at all
    terminals. The vector y holds the slopes of the states and the currents into the
    terminals, in the same places.
    """

    def __init__(self, models, net, dt):
        self.dt = dt
        self.count = sum(len(data.model.states) for data in models)
        size = self.count + sum(len(data.nodes) for data in models)
        node = {name: k for k, name in enumerate(net.nodes)}
        ends = np.zeros((len(net.nodes) + 1, size - self.count))  # +1 where a current leaves the network
        self.parts, self.place, self.names = [], {}, [""] * size  # names: which model has each place of u
        self.ends = {}  # where the voltages at the terminals of each model begin and end
        rest = np.zeros(size)
        rows, first, terminal = [], 0, self.count
        for data in models:
            states = slice(first, first + len(data.model.states))
            volts = slice(terminal, terminal + len(data.nodes))
            for k, pair in enumerate(zip(data.nodes, data.back), terminal - self.count):
                for sign, name in zip((1, -1), pair):
                    ends[len(net.nodes) if is_ground(name) else node[name], k] += sign
            rest[states] = [float(value) for value in data.model.states.values()]
            self.parts.append((data, data.model, states, volts, terminal if data.single else volts))
            self.place.update(zip(data.labels, range(volts.start - self.count, volts.stop - self.count)))
            self.ends[data.name] = volts.start, volts.stop
            rows.append(np.r_[states, volts])
            for k in rows[-1]:
                self.names[k] = data.name
            first, terminal = states.stop, volts.stop
        self.at_unknown, self.at_known = ends[net.unknown], ends[net.known]

        # Finite differences move one variable of every model at a time, since no model sees another one.
        self.moves = []
        for k in range(max(map(len, rows))):
            seen = [own for own in rows if len(own) > k]
            which = np.repeat(np.arange(len(seen)), [len(own) for own in seen])
            self.moves.append((np.array([own[k] for own in seen]), np.concatenate(seen), which))
        self.derivatives = None  # dy/du, a new array each time
        self.reach = np.zeros((self.count, size))  # largest change of a state in half a step, per unit of u
        self.chain = max(getattr(data.model, "_chain", 2) for data in models)  # states in a row that act on each other
        self.path = [(0.0, rest, np.zeros(size - self.count))]  # time, u and currents of up to three solutions
        self.first = self.here = rest  # where the next search begins, and u at the present sample
        self.sizes = np.zeros(size), np.full(size, TINY)  # largest values so far, and what counts as large
        self.nothing = np.full(size, TINY)  # values up to which nobody knows yet what counts as large
        self.kept = [(data.model, dict(vars(data.model))) for data in models]
        self.updated = any(data.updates for data in models)
        self.told = False  # whether a model said that it changed after the present sample
        self.leaps = []  # places in u and new values of the states that jump after the present sample
        self.rough = []  # time, model and error where a jump in its equations prevented an exact solution
        self.start()

    # ------------------------------------------------------------- the models
    def start(self):
        """Check what the models give at rest, where all voltages are zero."""
        u = self.here
        with np.errstate(all="ignore"):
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
            self.nothing[running.place] = NOTHING  # these models count in per unit, so their states are around 1
            begun[slice(*(np.array(self.ends[running.data.name]) - n))] = True
        y = self.evaluate(0.0, u)
        amps = np.where(begun, y[n:], 0.0)
        self.path = [(0.0, u, amps)]
        self.first = self.here = u
        self.sizes = self._grown(self.sizes, u)
        self.probe = 0.0, u, y
        self.told = not np.array_equal(amps, y[n:])  # then the first step is like one after a change

    def evaluate(self, t, u):
        """Slopes and currents of all models for u."""
        u.flags.writeable = False  # the models only read it
        y = np.empty(u.size)
        for _, model, states, volts, at in self.parts:
            v, x = u[at], u[states]
            try:
                y[volts] = model.currents(t, v, x)
                if x.size:
                    y[states] = model.derivatives(t, v, x)
            except (ZeroDivisionError, OverflowError):
                y[volts] = np.nan
        return y

    def differentiate(self, t, u, y, scale):
        """Derivatives of slopes and currents by finite differences.

        Of the differences to both sides the smaller one counts. So a jump close to u does
        not look like a steep curve.
        """
        self.derivatives = np.zeros((u.size, u.size))
        for columns, rows, which in self.moves:
            change = np.full(rows.size, np.inf)
            for sign in (1, -1):
                moved = u.copy()
                moved[columns] += sign * NUDGE * scale[columns]
                other = (self.evaluate(t, moved) - y)[rows] / (moved - u)[columns][which]
                change = np.where(np.abs(other) < np.abs(change), other, change)
            self.derivatives[rows, columns[which]] = np.where(np.isfinite(change), change, 0.0)
        self.reach = self.dt / 2 * np.abs(self.derivatives[:self.count])

    def jump(self, first, values):
        """Give the states from this place of u on new values after the present sample."""
        self.leaps.append((first, values))
        self.told = True

    def renewed(self, controlled, point):
        """Whether a model changed since the last solution. With ``controlled`` a control could have done it.

        States that jumped get their new values here, also in ``point``, where the next step begins.
        """
        told, self.told = self.told, False
        if self.leaps:
            t, u, amps = self.path[-1]
            u = u.copy()
            for first, values in self.leaps:
                u[first:first + len(values)] = values
            self.leaps, self.path[-1], point.x = [], (t, u, amps), u[:self.count]
            self.probe = t, u, self.evaluate(t, u)
        return told or (controlled or self.updated) and self.changed()

    def changed(self):
        """Whether the models give new values at the last solution, because something changed them since."""
        t, u, y = self.probe
        with np.errstate(all="ignore"):
            now = self.evaluate(t, u)
        self.probe = t, u, now
        return not np.array_equal(now, y, equal_nan=True)

    def restore(self):
        """Give the models back the attributes from before the run."""
        for model, attributes in self.kept:
            vars(model).clear()
            vars(model).update(attributes)

    # ------------------------------------------------------- the joint solution
    def volts(self, vu, vk):
        """Voltages at the terminals from those of the nodes."""
        return vu @ self.at_unknown + vk @ self.at_known

    def move(self, point):
        """Go to a new sample."""
        self.here = np.concatenate((point.x, self.volts(point.vu, point.vk)))
        self.here.flags.writeable = False

    def forget(self):
        """Begin a new path at the last solution. Nothing is extrapolated through a jump."""
        self.path = self.path[-1:]

    def predict(self, t):
        """Currents at the time t, extrapolated from the last solutions."""
        (at, u, amps), path = self.path[-1], self.path
        if len(path) > 1:
            step = at - path[-2][0]
            share = (t - at) / step
            if len(path) == 3 and abs(share - 1) < 1e-6 and abs(path[1][0] - path[0][0] - step) < 1e-6 * step:
                self.first = 3 * (u - path[1][1]) + path[0][1]
                return 3 * (amps - path[1][2]) + path[0][2]
            if 0 < share <= 2:
                self.first = u + share * (u - path[-2][1])
                return amps + share * (amps - path[-2][2])
        self.first = u
        return amps

    def inverse(self, response):
        """Inverse of the matrix for Newton's method, with the present derivatives."""
        if response.made_from is not self.derivatives:
            n = self.count
            matrix = np.eye(len(self.derivatives))
            matrix[:n] -= response.w * self.derivatives[:n]
            matrix[n:] += response.z @ self.derivatives[n:]
            response.inverse, response.made_from = np.linalg.inv(matrix), self.derivatives
        return response.inverse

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
            for start in self._starts(missing, t, v0):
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
                raise ArithmeticError(
                    f"found no solution for the model {failed!r} and the network at t = {t:.12g} s. Perhaps it takes "
                    "more power than the network can deliver, or its current is discontinuous. A load whose current "
                    "falls when the voltage rises needs a capacitor at its terminals")
        self.sizes = self._grown(self.sizes, u)
        path = self.path if t > self.path[-1][0] else []
        self.path = [*path[-2:], (t, u, y[n:])]
        return y[n:], u[:n], y[:n]

    def _starts(self, missing, t, v0):
        """Points from which to search for a solution, with what their equations miss. The first is mostly enough."""
        last, far, finite = self.path[-1][1], [], False

        def guesses():
            yield self.first
            yield last
            yield np.concatenate((last[:self.count], v0))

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
        step = self.inverse(response) @ left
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
                return u - step, y - self.derivatives @ step, errors * rates, points
            trial = u - part * step
            found = self.evaluate(t, trial)
            if tries > PATIENCE:
                points = [*points[-9:], (trial, found)]
            remains = missing(trial, found)
            after = self.inverse(response) @ remains
            grown = self._grown(sizes, trial)
            before, rest = np.abs(step) / grown[1], np.abs(after) / grown[1]
            # States can follow the voltages very steeply. So they count only when the voltages have settled.
            first = n if before[n:].max() > ROUNDED else 0
            if rest[first:].max() < (1 - part / 2) * before[first:].max():
                rate = rest.max() / before.max() if part == 1 else 1.0
                # Some voltages and states can settle much later than the one that changes most.
                rates = np.minimum(np.maximum(rest / np.maximum(before, TINY), rate), 1.0)
                shrinks = np.abs(remains) <= np.abs(left) / 2
                u, y, left, step, current = trial, found, remains, after, False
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
                step = self.inverse(response) @ left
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
        miss, (u, y) = min(zip(misses, (a, b)), key=lambda pair: pair[0].max())
        if not (miss[n:].max() <= ROUGH and (miss[:n] <= STATE_ROUGH).all()):
            return None
        self.probe = t, u, y
        return u - missing(u, y), y

    def _grown(self, sizes, u):
        """The largest values so far with those of u, and what counts as large for each place of u.

        For a voltage this is the largest voltage at any terminal. For a state it can be
        more than its own largest value, namely the change that all others could cause in
        half a step, because this change limits how well the state is known.
        """
        top, _ = sizes
        size = np.abs(u)
        if (size <= top).all():
            return sizes
        n, top = self.count, np.maximum(top, size)
        top[n:] = top[n:].max()
        scale = np.maximum(top, TINY)
        for _ in range(self.chain):  # a voltage can act on a state through another one
            scale[:n] = np.maximum(scale[:n], self.reach @ scale)
        return top, scale
