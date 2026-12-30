"""All synchronous generators of a circuit, calculated together.

Every step of a simulation needs the slopes and currents of all machines. An operation on
arrays takes nearly as long for one machine as for a hundred, so :class:`Fleet` keeps the
data and states of the machines side by side, one row for each. Exciters, governors and
stabilizers of the same shape are calculated together too, see
:func:`qtransient.regulators.together`.

The columns of the states are the currents of the stator in stationary coordinates, the
flux linkages of the field winding, of the damper in the d axis and of both dampers in the
q axis, the speed, the angle of the q axis, the current of the zero sequence if any machine
has a neutral, and then the states of the controls. A machine without some of them has
zeros there. docs/synchronous_generator.md has the equations.

Voltages and currents of the terminals are in the coordinates alpha, beta and zero, so that
one complex number holds the first two. If both turn by some angle together with the rotor,
the derivatives of the equations do so as well. :mod:`qtransient._coupling` makes use of this
and rarely needs new ones.
"""

from __future__ import annotations

import math

import numpy as np

from ._coupling import NUDGE, Family, _smaller, pair
from .regulators import together

#: From the three phases to alpha, beta and zero. The inverse is the transpose.
CLARKE = np.array([[math.sqrt(2 / 3), -math.sqrt(1 / 6), -math.sqrt(1 / 6)],
                   [0.0, math.sqrt(0.5), -math.sqrt(0.5)], [math.sqrt(1 / 3)] * 3])
#: Below this speed, in per unit, the torque of the turbine no longer grows.
SLOWEST = 0.01
#: Columns of some states.
SPEED, ANGLE, ZERO = 6, 7, 8
#: The controls of a machine, by the names of its attributes.
PARTS = "_exciter", "_governor", "_stabilizer"
#: What is recorded for every machine. The last one is only there with a stabilizer.
SIGNALS = "rpm", "delta", "v", "p", "q", "efd", "ifd", "torque", "pm", "vs"
#: The results of this many samples are calculated together.
BATCH = 64


def _rows(rows, count):
    """An index for these rows of ``count``. A slice is faster than a list of numbers."""
    if len(rows) == rows[-1] + 1 - rows[0]:
        return slice(rows[0], rows[-1] + 1) if len(rows) < count else slice(None)
    return np.array(rows)


class Group:
    """Controls of the same shape."""

    def __init__(self, controls, rows, count, first):
        self.kind, self.rows, self.size = together(controls), rows, len(controls[0]._states)
        self.at, self.whole = _rows(rows, count), len(rows) == count
        self.first, self.columns = first, slice(first, first + self.size)
        self.rates = np.array([control._rates for control in controls])  # from drives to slopes
        self.stop = None  # where the limited states rest: 1 at the upper limit, -1 at the lower one

    def states(self, x):
        """The states of these controls, one array for each."""
        x = x[..., self.at, self.columns]
        return [x[..., k] for k in range(self.size)]

    def of(self, values):
        """The values of these machines."""
        return values if self.whole else values[..., self.at]


class Fleet(Family):
    """All generators of a circuit during one run.

    A generator that is still a source behind a reactance, see docs/synchronous_generator.md, is
    calculated for itself.
    """

    frame, turns, smooth = CLARKE, True, True

    def __init__(self, members):
        self.machines = machines = [data.model for data in members]
        self.grounded = any(machine._x0 is not None for machine in machines)
        width, self.first = ZERO + self.grounded, {}
        for part in PARTS:
            controls = [getattr(machine, part) for machine in machines]
            self.first[part], width = width, width + max((len(c._states) for c in controls if c), default=0)
        super().__init__(members, width, 3)
        self.w0 = np.array([machine._w0 for machine in machines])
        self.stops = np.zeros((len(machines), width))  # 1 or -1 where a state rests at its upper or lower limit
        self.kept, self.when = [], None  # the samples whose results are still missing
        self.running = [None] * len(machines)
        self.gather()

    def places(self, k):
        machine, places = self.machines[k], [*range(ZERO), *[ZERO] * (self.machines[k]._x0 is not None)]
        for part in PARTS:
            control = getattr(machine, part)
            places += range(self.first[part], self.first[part] + (len(control._states) if control else 0))
        return self.states.start + k * self.width + np.array(places)

    def check(self, u):
        """Nothing to check, since users do not write these equations."""

    def waves(self):
        rates = np.outer(self.w0, np.full(self.width + self.ends, 2.0))
        rates[:, [0, 1, *[ZERO] * self.grounded, *range(self.width, self.width + self.ends)]] /= 2
        return rates

    # --------------------------------------------------------------- data as arrays
    def gather(self):
        """Put the data of all machines into arrays."""
        self.settle()
        self.stale = False  # whether a machine changed since then
        self.held = [k for k, machine in enumerate(self.machines) if machine._held]
        self.turning = [k for k, machine in enumerate(self.machines) if not machine._held]
        self.at = np.array(self.turning, dtype=int) if self.held else slice(None)

        def of(name, machines=self.machines):
            return np.array([getattr(machine, name) for machine in machines], dtype=float)

        self.per_volt, self.amperes = 1 / of("_line_v"), -math.sqrt(1.5) * of("_amps")[:, None]
        if self.grounded:
            x0 = np.array([machine._x0 or math.inf for machine in self.machines])
            self.zero = -self.w0 / x0, self.per_volt / math.sqrt(2), of("_ra"), -math.sqrt(3) * of("_amps")
        machines = [self.machines[k] for k in self.turning]
        self.equations(*(of(name, machines) for name in (
            "_w0", "_ra", "_xl", "_xd2", "_xq2", "_xad", "_xfd", "_x1d", "_x1q", "_x2q",
            "_rfd", "_r1d", "_r1q", "_r2q")))
        self.speeds, self.volt = of("_w0", machines), self.per_volt[self.at]
        self.damping, self.inertia = of("_damping", machines), of("_twice_h", machines)
        self.shown = of("_rpm", machines), 1 / self.volt, of("_va", machines), of("_nm", machines)

        def alike(shapes):
            """Rows of the machines whose shape is the same. None stands for no such part."""
            found = {}
            for row, shape in enumerate(shapes):
                if shape is not None:
                    found.setdefault(shape, []).append(row)
            return found.values()

        self.cores, self.groups = [], {}
        for rows in alike([machine._core.kind if machine._core else None for machine in machines]):
            cores, transient = [machines[row]._core for row in rows], [machines[row]._transient for row in rows]
            self.cores.append((cores[0].field, together(cores), np.array(transient), _rows(rows, len(machines))))
        for part in PARTS:
            own = [getattr(machine, part) for machine in machines]
            self.groups[part] = [Group([own[row] for row in rows], rows, len(machines), self.first[part])
                                 for rows in alike([control._shape() if control else None for control in own])]
        groups = [group for part in PARTS for group in self.groups[part]]
        self.free = np.zeros((len(machines), self.width - self.first[PARTS[0]]))  # from drives to slopes
        for group in groups:
            self.free[group.at, group.columns.start - self.width:group.columns.stop - self.width or None] = group.rates
        self.limited = [group for group in groups if group.kind._limited is not None]
        self.low, self.high = (np.full((len(machines), self.width), end) for end in (-math.inf, math.inf))
        for group in self.limited:
            column = group.first + group.kind._limited
            self.low[group.at, column], self.high[group.at, column] = group.kind._limits
        self.tied = [group for group in self.limited if group.kind._moves]  # whose limits move with the voltage
        self.drives = np.zeros((len(machines), self.width))  # of the controls, from the last evaluation
        self.halt()
        self.watch()

    def halt(self):
        """Let the limited states rest that ``stops`` names."""
        self.rates = np.where(self.stops[self.at, self.first[PARTS[0]]:] == 0, self.free, 0.0)
        for group in self.limited:
            stop = self.stops[self.at, group.first + group.kind._limited][group.at]
            group.stop = stop if stop.any() else None
        self.resting = [group for group in self.limited if group.stop is not None]

    def equations(self, w0, ra, xl, xd2, xq2, xad, xfd, x1d, x1q, x2q, rfd, r1d, r1q, r2q):
        """The equations of the machines are linear except for a few products. Put all coefficients into matrices.

        ``fluxes`` gives the flux linkages d and q behind the subtransient reactances and the current of the field
        winding, without saturation, from the first six of these ten values. ``slopes`` gives the slopes of the four
        flux linkages of the rotor from all of them, then two parts of the slopes of the stator currents in the frame
        of the rotor. The second part is multiplied by the speed.
        """
        (fd, d1, q1, q2, i_q, i_d, u_q, u_d, drive, lost), size = np.eye(10)[:, None], len(w0)
        # i_d and u_d are what the complex numbers have as imaginary parts, so the current in the d axis is -i_d
        part_d, part_q, field, one = xd2 - xl, xq2 - xl, xad / xfd, np.ones(size)

        def times(values, row):
            return np.asarray(values * one)[:, None] * row

        d = times(part_d / xfd, fd) + times(part_d / x1d, d1)
        q = times(part_q / x1q, q1) + times(part_q / x2q, q2)
        gap_d, gap_q = d + times(part_d, i_d), q - times(part_q, i_q)
        self.fluxes = np.stack([d, q, times(field, fd - gap_d)], axis=1)[:, :, :6]
        slope_fd = times(w0 * rfd / xad, drive)
        slope_1d = times(w0 * r1d / x1d, gap_d - d1)
        slope_1q = times(w0 * r1q / x1q, gap_q - q1) - times(w0 * r1q / xad, lost)
        slope_2q = times(w0 * r2q / x2q, gap_q - q2)
        # What the voltage of the subtransient flux leaves over for the reactances changes the currents
        by_q, by_d = w0 / xq2, w0 / xd2
        along_q = (times(part_q / xq2 / x1q, slope_1q) + times(part_q / xq2 / x2q, slope_2q)
                   - times(by_q, u_q + times(ra, i_q)))
        along_d = -(times(part_d / xd2 / xfd, slope_fd) + times(part_d / xd2 / x1d, slope_1d)
                    + times(by_d, u_d + times(ra, i_d)))
        turned_q = times(by_q, d) - times(w0 * (1 - xd2 / xq2), i_d)
        turned_d = times(by_d, q) + times(w0 * (1 - xq2 / xd2), i_q)
        self.slopes = np.stack([slope_fd, slope_1d, slope_1q, slope_2q, along_q, along_d, turned_q, turned_d], axis=1)
        self.salient = xq2 - xd2

    def watch(self):
        """Sort the set-points of voltage, power and field voltage into constant ones and functions of time."""
        self.settle()
        machines = [self.machines[k] for k in self.turning]
        self.renewed, self.when = False, None  # whether a set-point changed, and the time of the values
        self.points, self.moving = np.zeros((3, len(machines))), []
        for row, machine in enumerate(machines):
            for kind, (point, share, more) in enumerate((
                    (machine.v_pu, 1.0, machine._more_v), (machine.efd_pu, 1.0, 0.0),
                    (machine.p_w, 1 / machine._va, machine._more_p))):
                if point is None:
                    continue
                if hasattr(point, "_always"):
                    self.points[kind, row] = point._always * share + more
                else:
                    self.moving.append((kind, row, point, share, more))

    def aim(self, t):
        """Set-points at the time t: the reference of the voltage, the field voltage and the power."""
        if self.renewed:
            self.watch()
        if t != self.when:
            self.when = t
            if self.moving:
                self.points = self.points.copy()
                for kind, row, point, share, more in self.moving:
                    self.points[kind, row] = point(t) * share + more
        return self.points

    def unchanged(self, t):
        if self.stale or self.renewed:
            return False
        if self.moving:
            before = self.points if t == self.when else None
            self.when = None
            return before is not None and np.array_equal(before, self.aim(t))
        return True

    # -------------------------------------------------------------------- equations
    def evaluate(self, t, u, y):
        self.answer(t, *self.split(u), *self.split(y))

    def answer(self, t, x, v, dx, amps):
        """Write the slopes and currents of all machines. More axes in front stand for more points."""
        if self.stale:
            self.gather()
        dx[...] = amps[..., 2] = 0.0
        amps[..., :2] = x[..., :2] * self.amperes
        if self.grounded:
            rate, per_volt, ra, amperes = self.zero
            dx[..., ZERO] = rate * (v[..., 2] * per_volt + ra * x[..., ZERO])
            amps[..., 2] = x[..., ZERO] * amperes
        if not self.held:
            self.move(t, x, v, dx)
            return
        for row in self.held:
            for point in np.ndindex(x.shape[:-2]):
                dx[(*point, row, slice(ZERO))] = self.machines[row].source(t, *self.seen(t, x[point], v[point], row))
        if self.turning:
            part = np.zeros((*x.shape[:-2], len(self.turning), self.width))
            self.move(t, x[..., self.at, :], v[..., self.at, :], part)
            part[..., ZERO:ZERO + self.grounded] = dx[..., self.at, ZERO:ZERO + self.grounded]
            dx[..., self.at, :] = part

    def seen(self, t, x, v, row):
        """States of one machine, the direction of its q axis, and its voltage and current in this frame."""
        values = x[row].tolist()
        turn = complex(math.cos(angle := self.w0[row] * t + values[ANGLE] - math.pi / 2), math.sin(angle))
        return (values, turn, complex(*v[row, :2]) * self.per_volt[row] * turn.conjugate(),
                complex(*values[:2]) * turn.conjugate())

    def inside(self, t, x, v):
        """What slopes and results have in common.

        The values for :meth:`equations`, the direction of the q axes, voltages and currents in the frames of the
        rotors, the size of the voltages, the flux linkages d and q, and the currents of the field windings.
        """
        turn = np.exp(1j * (x[..., ANGLE] + (self.speeds * t - math.pi / 2)))
        values = np.zeros((*turn.shape, 10))
        values[..., :4] = x[..., 2:6]
        i, u = pair(values[..., 4:6]), pair(values[..., 6:8])
        back = turn.conj()
        np.multiply(pair(x), back, out=i)
        np.multiply(pair(v) * self.volt, back, out=u)
        found = (self.fluxes @ values[..., :6, None])[..., 0]
        d, q, current = found[..., 0], found[..., 1], found[..., 2]
        for of_field, core, transient, at in self.cores:
            if of_field:
                flux = transient * x[..., at, 2]
                current[..., at] += core.factor(flux) * flux
            else:
                d_, q_ = d[..., at], q[..., at]
                factor = core.factor(np.hypot(d_, q_))
                current[..., at] += factor * d_
                values[..., at, 9] = factor * q_
        return values, turn, u, i, np.abs(u), d, q, current

    def move(self, t, x, v, dx):
        """Slopes of the machines that turn on their own."""
        values, turn, u, i, volts, d, q, current = self.inside(t, x, v)
        speed = x[..., SPEED]
        slip = speed - 1

        def use(group, drives):
            for column, drive in enumerate(drives, group.first):
                dx[..., group.at, column] = drive

        efd, power, _ = self.control(self.aim(t), x, u, i, volts, current, slip, use)
        slopes = dx[..., self.first[PARTS[0]]:]
        if x.ndim == 2:
            self.drives[:, self.first[PARTS[0]]:] = slopes
        slopes *= self.rates
        values[..., 8] = efd - current
        found = (self.slopes @ values[..., None])[..., 0]
        dx[..., 2:6] = found[..., :4]
        change = pair(found[..., 4:6]) + speed * pair(found[..., 6:8])
        np.multiply(change, turn, out=pair(dx))
        torque = i.real * (d - self.salient * i.imag) + q * i.imag
        dx[..., SPEED] = (power / np.maximum(speed, SLOWEST) - self.damping * slip - torque) / self.inertia
        dx[..., ANGLE] = self.speeds * slip

    def control(self, points, x, u, i, volts, current, slip, use=None):
        """Field voltages, powers of the turbines and signals of the stabilizers.

        ``points`` are the set-points from :meth:`aim`. ``use`` gets each group with what drives its states.
        """
        reference, efd, wanted = points[0], points[1], points[2]
        exciters, governors, stabilizers = (self.groups[part] for part in PARTS)
        found = []
        for group in governors:
            power, drives = group.kind._work(group.of(wanted), group.of(slip), group.states(x))
            found.append(power)
            if use:
                use(group, drives)
        power, found = _joined(governors, found, wanted, slip.shape), []
        for group in stabilizers:
            kind = group.kind
            heard = slip if kind.signal == "speed" else volts if kind.signal == "voltage" else (u * i.conj()).real
            if kind.signal == "accelerating power":
                heard = power - heard
            signal, drives = kind._work(group.of(heard), group.of(volts), group.states(x))
            found.append(signal)
            if use:
                use(group, drives)
        signal, found = _joined(stabilizers, found, 0.0, slip.shape), []
        aims = reference + signal
        for group in exciters:
            kind, states, own = group.kind, group.states(x), group.of(volts)
            if group.stop is not None and kind._moves:  # these states are where their limits are now
                low, high = kind._limits_at(own)
                k = kind._limited
                states[k] = np.where(group.stop > 0, high, np.where(group.stop < 0, low, states[k]))
            field, drives = kind._work(group.of(aims), own, group.of(current), states)
            found.append(field)
            if use:
                use(group, drives)
        return _joined(exciters, found, efd, slip.shape), power, signal

    # ------------------------------------------------------------------ derivatives
    def direction(self, t, x):
        """Direction of the q axes, turned by a quarter, as complex numbers."""
        return np.exp(1j * (x[..., ANGLE] + self.w0 * t))

    def turned(self, t, u):
        return self.direction(t, self.split(u)[0]) * self.made

    def differentiate(self, t, u, y, scale):
        """As in the base class, but for all machines and all variables at once."""
        size = self.width + self.ends
        here, base, step = (np.concatenate(self.split(each), axis=1) for each in (u, y, NUDGE * scale))
        moved, k = np.empty((2 * size, *here.shape)), np.arange(size)
        moved[:] = here
        moved[k, :, k] += step.T
        moved[size + k, :, k] -= step.T
        found = np.empty(moved.shape)
        (x, v), (dx, amps) = (np.split(each, [self.width], axis=-1) for each in (moved, found))
        self.answer(t, x, v, dx, amps)
        up, down = ((found[part] - base) / (moved[part][k, :, k] - here.T)[..., None]
                    for part in (slice(size), slice(size, None)))
        self.made = self.direction(t, here).conj()
        return np.ascontiguousarray(_smaller(up, down).transpose(1, 2, 0))

    # -------------------------------------------------------------- after each sample
    @property
    def columns(self):
        return self.count * len(SIGNALS)

    def table(self):
        """The last samples of all signals, for each sample, machine and signal."""
        return self.samples.reshape(len(self.samples), self.count, len(SIGNALS))

    def measure(self, now, coupling):
        """Keep the sample for :meth:`settle`, and look after the limits of the controls."""
        if self.stale:
            self.gather()
        x, v = self.split(coupling.here)
        for row in self.held:
            out = self.samples[now._row, row * len(SIGNALS):(row + 1) * len(SIGNALS)]
            out[:] = *self.machines[row].as_source(*self.seen(now.t, x, v, row)), 0.0  # its stabilizer waits
            if self.grounded:
                out[3] -= v[row, 2] * x[row, ZERO] * self.zero[-1][row]
        if self.turning:
            x, v = x[self.at], v[self.at]
            self.kept.append((now._row, now.t, x, v, self.aim(now.t)))
            if self.reached(x, v):
                self.rest(x, coupling)
            if len(self.kept) >= BATCH:
                self.settle()
        for row in self.held:
            self.running[row].wait(now)

    def settle(self):
        """Calculate the results of the samples that wait for it."""
        if not self.kept:
            return
        (rows, times, *parts), self.kept = zip(*self.kept), []
        x, v, points = (np.array(part) for part in parts)
        _, _, u, i, volts, d, q, current = self.inside(np.array(times)[:, None], x, v)
        speed, given, (rpm, line_v, va, nm) = x[..., SPEED], u * i.conj(), self.shown
        efd, power, signal = self.control(points.transpose(1, 0, 2), x, u, i, volts, current, speed - 1)
        torque = i.real * (d - self.salient * i.imag) + q * i.imag
        out = np.stack(np.broadcast_arrays(
            speed * rpm, np.degrees(x[..., ANGLE]), volts * line_v, given.real * va, given.imag * va, efd, current,
            torque * nm, power * va, signal), axis=-1)
        if self.grounded:  # the zero sequence has power, too
            out[..., 3] -= v[..., 2] * x[..., ZERO] * self.zero[-1][self.at]
        self.table()[rows[0]:rows[-1] + 1, self.at] = out

    def reached(self, x, v):
        """Whether a limited state has reached its limit or rests there."""
        for group in self.tied:
            column = group.first + group.kind._limited
            volts = np.abs(pair(v)[group.at]) * self.volt[group.at]
            self.low[group.at, column], self.high[group.at, column] = group.kind._limits_at(volts)
        return self.resting or ((x > self.high) | (x < self.low)).any()

    def rest(self, x, coupling):
        """Let states rest that have reached a limit. Let those go whose drive points inwards again.

        The drives are those of the last evaluation. It belongs to this sample, up to the error that is allowed.
        """
        before = self.stops[self.at]
        after = np.where(before == 0, 1.0 * (x > self.high) - (x < self.low),
                         np.where(before * self.drives < 0, 0.0, before))
        if (after == before).all():
            return
        self.settle()  # the results up to here belong to the states before
        moving = {(k, group.first + group.kind._limited) for group in self.tied for k in group.rows}
        for k, column in zip(*np.nonzero(after != before)):
            low, high = self.low[k, column], self.high[k, column]
            if before[k, column] and (k, column) in moving:  # the state has not followed its limit so far
                new = high if before[k, column] > 0 else low
            else:
                new = min(max(x[k, column], low), high)
            row = self.turning[k]
            coupling.jump(self.states.start + row * self.width + column, float(new))
            self.stops[row, column] = after[k, column]
        self.halt()


def _joined(groups, values, others, shape):
    """One array from the values of all groups, with ``others`` for the machines without such a control."""
    if not groups:
        return others
    if groups[0].whole:
        return values[0]
    out = np.empty(shape)
    out[...] = others
    for group, own in zip(groups, values):
        out[..., group.at] = own
    return out
