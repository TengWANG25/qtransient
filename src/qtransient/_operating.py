"""Point at which motors, generators and inverters work when a run begins in steady state.

The network is linear, but these devices are not. A motor or an inverter tells the current
that it takes or gives at a voltage. A generator holds its power and its voltage. Newton's
method finds the currents with which all of this fits the network. That is a power flow in
the network of the simulation, for the samples that the trapezoidal rule gives, see
:mod:`qtransient._steady`.

Only to the positive sequence of the voltages a device is nonlinear. To the negative and the
zero sequence it is an admittance. All values are in per unit of the peak values of a phase,
and a current counts from the device into the network.

A part of the network without an AC source finds its frequency itself. If a generator there
has no set-point for its power, or an inverter keeps its frequency, this is the rated one,
and these devices give what the others leave. Otherwise the droops of governors and inverters
decide on it.

docs/steady_start.md has the use, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from ._sparse import csr, on_diagonal
from ._steady import Phasors, _constant, _joined

TURN = cmath.exp(2j * math.pi / 3)
BACK = TURN.conjugate()
#: Symmetrical components of three phases: positive, negative and zero sequence.
SEQUENCES = np.array([[1, TURN, BACK], [1, BACK, TURN], [1, 1, 1]]) / 3
#: A source sets the frequency of a device whose rated frequency differs by at most this share.
NEAR = 0.2
#: Generators at one node share their reactive power, because each lets its voltage fall by this much with it.
SHARE = 1e-7
#: A solution is found when nothing misses by more than this, and accepted below the second value.
ENOUGH, ROUNDED = 1e-12, 1e-9
#: Width of the finite differences.
NUDGE = 1e-6
#: Up to this value a voltage has no angle from which a search could begin.
SMALL = 1e-6
#: Most corrections for one solution, and rounds until the voltages of the negative sequence settle.
MOST, ROUNDS = 40, 20
#: Shares of all powers, one after the other, if the search does not find the whole point at once.
STAIRS = 0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0


class Field:
    """A field that turns with the angular frequency ``w``.

    A derivative becomes the factor j ``rate``, or j ``twice`` and j ``thrice`` for the harmonics.
    """

    __slots__ = ("w", "rate", "twice", "thrice")

    def __init__(self, w, dt):
        self.w = w
        self.rate, self.twice, self.thrice = (2 / dt * math.tan(k * w * dt / 2) for k in (1, 2, 3))


class Device:
    """A motor, generator or inverter at work. A subclass for each kind knows its equations.

    ``volts`` and ``amps`` are its base values and ``w0`` is its rated angular frequency.
    """

    #: Whether it makes a voltage. Then it has set-points for its power and its voltage.
    forms = False
    #: Two nodes of its DC side. Its voltage is in per unit of the peak voltage between two phases.
    dc = None
    #: Power in per unit that a device with ``forms`` has to give, and by how much the frequency falls between no
    #: load and rated power. A power of None is what the others leave. A droop of None does not act on the power.
    power, droop = 0.0, None
    #: Voltage that it expects, and the angle that the voltage from :meth:`mark` has if nothing else sets it.
    level, angle = 1.0, -math.pi / 2  # phase a like a sine
    #: States of a model in steady state, from :meth:`begin`. None as long as the device is not at work.
    states = None
    #: Third harmonic of the current that it gives without such a voltage, and its admittance, from :meth:`begin`.
    third = 0j, 0j
    #: Diode bridges in this device, whose currents have harmonics, or None. See :mod:`qtransient._harmonics`.
    bridge = None
    #: Harmonics of the voltage that bridges cause: order, field, and the parts of positive and negative sequence.
    harmonics = ()
    #: Why the device cannot work at the point where the search is.
    trouble = None

    def __init__(self, running, nodes, back, volts, amps, w0):
        self.running, self.name, self.nodes, self.back = running, running.data.name, nodes, back
        self.volts, self.amps, self.w0 = volts, amps, w0
        self.part = 1.0  # of all powers, while the search approaches a difficult point
        self.second = 0j  # voltage of the negative sequence

    @property
    def loose(self):
        """Whether it gives what the others leave, at its rated frequency."""
        return self.forms and (self.power is None or self.droop == 0)

    def wanted(self, field, more):
        """Power that a device with a voltage of its own has to give."""
        power = self.part * (self.power or 0.0) + more
        return power - (field.w / self.w0 - 1) / self.droop if self.droop else power

    # ---------------------------------------------------------------- what subclasses say
    def others(self, field):
        """Admittances for the negative and the zero sequence."""
        return 0j, 0j

    def harmonic(self, field, order):
        """Admittances for a harmonic in the positive, the negative and the zero sequence. Its field is ``field``."""
        second, zero = self.others(field)
        return second, second, zero

    def beside(self, field):
        """Currents that the negative sequence and the harmonics drive into the network, as a vector at t = 0."""
        total = -(self.others(field)[0] * self.second).conjugate()
        for order, own, one, two in self.harmonics:
            first, second, _ = self.harmonic(own, order)
            total -= first * one + (second * two).conjugate()
        return total

    def guess(self, v):
        """A first current for the voltage v."""
        return self.part * (self.power or 0.0) * v / abs(v) ** 2

    def misses(self, v, i, u, field, more):
        """By how much the current i misses at the voltage v and the DC voltage u, and the DC current that it takes.

        With ``forms`` the first value has what is missing in its power and in its voltage. ``more`` is power that
        it has to give beyond its set-point.
        """
        raise NotImplementedError

    def mark(self, v, i, field):
        """The voltage whose angle this device sets where no source does."""
        return v

    def sleeps(self, v, u):
        """Whether it does not even start at the voltage v, with the DC voltage u that it has without a current."""
        return False

    def begin(self, v, i, u, field, zero):
        """Put the device in steady state. Return the states of a model.

        ``zero`` is the voltage of the zero sequence. Raise an error if a limit is in the way.
        """
        raise NotImplementedError

    def answer(self, v):
        """Add to the states what the third harmonic v of the voltage does."""


class _Asleep(Exception):
    """These devices do not work, because their DC sides lack the voltage at which they start."""


class _Island:
    """Devices whose voltages turn alike, because the network connects them."""

    def __init__(self, members, hertz, sources):
        self.members, self.hertz = members, hertz
        self.sharing, self.leader = [], None  # who gives what the others leave, and who sets the angle
        self.floats = False  # whether the droops decide on the frequency
        if hertz is not None:
            return
        forming = [device for device in members if device.forms]
        loose = [device for device in forming if device.loose]
        self.leader = (loose or forming)[0]
        self.floats = not loose and any(device.droop for device in forming)
        if not self.floats:
            self.sharing, rated = loose or forming, self.leader.w0 / (2 * math.pi)
            self.hertz = next((hertz for hertz in sources.hertz if abs(hertz / rated - 1) < 1e-9), rated)


class _Group:
    """Islands with one frequency."""

    def __init__(self, islands, first):
        self.islands, self.hertz = islands, islands[0].hertz
        self.devices = [device for island in islands for device in island.members]
        self.place = slice(first, first + len(self.devices))  # among all devices
        self.seen = None  # the network as its devices see it


class _Seen:
    """The network at one frequency, as some devices see it.

    Each of them has an admittance of one per unit in parallel. So it gives k = i + v instead of i, and the
    voltages stay moderate where nothing else ties them. They are v = ``v0`` + ``z`` k.
    """

    __slots__ = ("w", "field", "network", "first", "gives", "opened", "answers", "v0", "z", "second", "zero", "back",
                 "down", "bridges")


class _Search:
    """Search for the currents of all devices.

    The unknowns x are k of every device, the voltages of the DC sides, and one number for each
    island without a source: its frequency, or the power that some devices give in addition. A
    point has a row for every device: v and i with their real and imaginary parts, the DC voltage,
    the angular frequency and the additional power.
    """

    def __init__(self, net, dt, y_r, waves, sources, devices):
        from .circuit import is_ground

        self.net, self.dt, self.y_r, self.waves, self.sources = net, dt, y_r, waves, sources
        place, n = {name: k for k, name in enumerate(net.nodes)}, len(net.nodes)
        self.index = lambda node: n if is_ground(node) else place[node]
        self.expected = np.array([*(net.expected.get(node, math.nan) for node in net.nodes), 0.0], complex)
        self.ends = {device: ([*map(self.index, device.nodes)], [*map(self.index, device.back)]) for device in devices}
        self.islands = self._islands(devices)
        groups, self.groups, self.devices = {}, [], []
        for k, island in enumerate(self.islands):
            groups.setdefault((k,) if island.floats else island.hertz, []).append(island)
        for islands in groups.values():
            self.groups.append(_Group(islands, len(self.devices)))
            self.devices += self.groups[-1].devices
        self.order = {device: k for k, device in enumerate(self.devices)}
        self.free = [island for island in self.islands if island.leader]
        self.sided = [device for device in self.devices if device.dc]
        self._direct_current()

    # ------------------------------------------------------------------------- the network
    def _islands(self, devices):
        """Sort the devices by the parts of the network that hang together. Leave out those without a voltage."""
        net, n = self.net, len(self.net.nodes)
        live = (self.y_r > 0) | net.is_l | net.is_c
        pairs = [(net.br_a[live], net.br_c[live])]
        if net.br_matrix is not None:  # coupled windings
            near, coils = np.where(net.br_a < n, net.br_a, net.br_c), net.br_matrix.tocoo()
            pairs.append((near[coils.row], near[coils.col]))
        if net.lines is not None:
            lines, first = net.lines.group // 2, np.unique(net.lines.group // 2, return_index=True)[1]
            pairs.append((net.lines.nodes, net.lines.nodes[first[lines]]))
        for nodes, back in self.ends.values():
            own = [k for k in nodes if k < n] or back
            pairs.append((np.array(own), np.full(len(own), own[0])))
        a, c = (np.concatenate(side) for side in zip(*pairs))
        joined = (a < n) & (c < n)
        _, part = _joined(n + 1, a[joined], c[joined])

        heard, members, islands = {}, {}, []  # frequencies of the sources and devices in every part
        for rows, kind, stop in zip((net.ideal_v, net.norton, net.isrc), self.sources.kinds, (2, 3, 3)):
            for row, source in zip(rows, kind):
                for node in row[1:stop]:
                    if node < n:
                        heard.setdefault(part[node], set()).update(hertz for hertz in source if hertz and source[hertz])
        for device, (nodes, back) in self.ends.items():
            members.setdefault(part[min(*nodes, *back)], []).append(device)
        for key, group in members.items():
            rated = group[0].w0 / (2 * math.pi)
            hertz = min(heard.get(key, ()), key=lambda hertz: abs(hertz - rated), default=None)
            if hertz is not None and abs(hertz / rated - 1) > NEAR:
                hertz = None
            if hertz is None and not any(device.forms for device in group):
                continue  # nothing makes a voltage here
            island = _Island(group, hertz, self.sources)
            for device in group:
                if device.droop == 0 and abs(2 * math.pi * island.hertz / device.w0 - 1) > 1e-9:
                    raise ValueError(f"there is no steady state: without a droop {device.name!r} keeps "
                                     f"{device.w0 / (2 * math.pi):g} Hz, but the network has {island.hertz:g} Hz")
            islands.append(island)
        return islands

    def _direct_current(self):
        """Voltages of the DC sides without the devices, and by how much they fall per unit of the currents."""
        count, still = len(self.sided), np.zeros(len(self.net.known))
        self.feeds = np.zeros((len(self.net.nodes) + 1, count))  # currents into the nodes per unit
        self.u0, self.falls = np.zeros(count), np.zeros((count, count))
        if not count:
            return
        plus, minus = (np.array([self.index(device.dc[side]) for device in self.sided]) for side in (0, 1))
        volts, amps = np.array([(device.volts, device.amps) for device in self.sided]).T
        np.add.at(self.feeds, (plus, np.arange(count)), math.sqrt(0.75) * amps)
        np.add.at(self.feeds, (minus, np.arange(count)), -math.sqrt(0.75) * amps)

        def across(known, drive):
            v = _constant(self.net, self.dt, self.y_r, self.waves, known, drive)[0]
            return (v[plus] - v[minus]) / (math.sqrt(3) * volts)

        given = self.sources.at(0.0)
        self.u0 = across(given[0], self.sources.into_nodes(given))
        for k, device in enumerate(self.sided):
            try:
                self.falls[:, k] = across(still, self.feeds[:, k])
            except ValueError:
                if not device.forms:
                    raise _Asleep(device) from None
                raise ValueError(f"there is no steady state: nothing feeds the DC side of {device.name!r}") from None

    def _component(self, devices, which):
        """Matrices from the node voltages to one symmetrical component at the devices, and from its currents back."""
        rows, cols, sees, gives = [], [], [], []
        for k, device in enumerate(devices):
            three = len(device.nodes) == 3
            shares = SEQUENCES[which] if three else np.array([1.0 if which == 0 else 0.0])
            phases = 3 * shares.conj() if three else np.ones(1)
            for sign, ends in zip((1, -1), self.ends[device]):
                rows += ends
                cols += [k] * len(ends)
                sees += (sign * shares / device.volts).tolist()
                gives += (sign * phases * device.amps).tolist()
        rows, cols, shape = np.array(rows), np.array(cols), (len(self.net.nodes) + 1, len(devices))
        return (csr(np.array(sees, dtype=complex), cols, rows, shape[::-1]),
                csr(np.array(gives, dtype=complex), rows, cols, shape))

    def _see(self, group, w):
        """The network at this frequency for the devices of a group."""
        if w * self.dt >= math.pi:
            raise ValueError(f"the time step of {self.dt:.4g} s is too long for {w / (2 * math.pi):g} Hz")
        seen = _Seen()
        seen.w, seen.field = w, Field(w, self.dt)
        others = np.array([device.others(seen.field) for device in group.devices])
        (seen.first, seen.gives), (seen.second, seen.back), (seen.zero, seen.down) = (
            self._component(group.devices, which) for which in range(3))
        shunt = (seen.gives @ seen.first + seen.back @ on_diagonal(others[:, 0]) @ seen.second
                 + seen.down @ on_diagonal(others[:, 1]) @ seen.zero)
        seen.network = Phasors(self.net, w * self.dt, self.y_r, self.waves, shunt)
        seen.answers = seen.network.volts(0.0, seen.gives.toarray())
        given = self.sources.at(group.hertz or math.nan)
        drive, seen.bridges = self.sources.into_nodes(given), self._unbalanced(group)
        if seen.bridges.any():
            drive = drive - seen.back @ seen.bridges
        seen.opened = seen.network.volts(given[0], drive)
        seen.v0, seen.z = seen.first @ seen.opened, seen.first @ seen.answers
        return seen

    @staticmethod
    def _unbalanced(group):
        """Currents of the negative sequence that the diode bridges of the devices draw."""
        return np.array([device.bridge.second if device.bridge else 0j for device in group.devices])

    # -------------------------------------------------------------------- the equations
    def _parts(self, x):
        """k of all devices, the DC voltages and the numbers of the free islands."""
        count, last = len(self.devices), 2 * len(self.devices) + len(self.sided)
        return x[:count] + 1j * x[count:2 * count], x[2 * count:last], x[last:]

    def points(self, x):
        """The point at which every device is for these unknowns."""
        k, u, free = self._parts(x)
        out = np.zeros((k.size, 7))
        for group in self.groups:
            island = group.islands[0]
            if island.floats:
                w = island.leader.w0 * (1 + free[self.free.index(island)])
                if group.seen is None or w != group.seen.w:
                    group.seen = self._see(group, w)
            v = group.seen.v0 + group.seen.z @ k[group.place]
            i = k[group.place] - v
            out[group.place, :4], out[group.place, 5] = np.column_stack((v.real, v.imag, i.real, i.imag)), group.seen.w
        for device, value in zip(self.sided, u):
            out[self.order[device], 4] = value
        for island, value in zip(self.free, free):
            for device in island.sharing:
                out[self.order[device], 6] = value
        return out

    def _ask(self, device, point):
        """What a device misses at a point, and by how much its voltage is ahead of the angle that a leader sets."""
        v_re, v_im, i_re, i_im, u, w, more = point.tolist()
        v, i, field = complex(v_re, v_im), complex(i_re, i_im), Field(w, self.dt)
        missing, taken = device.misses(v, i, u, field, more)
        ahead = device.mark(v, i, field) * cmath.exp(-1j * device.angle)
        return np.array([missing.real, missing.imag, taken, ahead.imag, ahead.real])

    def _sum_up(self, own, rest):
        """All equations from the answers of the devices. ``rest`` belongs to the DC voltages alone."""
        sided, leaders = ([self.order[device] for device in devices]
                          for devices in (self.sided, [island.leader for island in self.free]))
        sagged = np.tensordot(self.falls, own[sided, 2], 1)
        return np.concatenate((own[:, 0], own[:, 1], rest + sagged, own[leaders, 3]))

    def missing(self, x):
        """What is missing: at the devices, on their DC sides, and in the angles of the leaders."""
        points = self.points(x)
        own = np.array([self._ask(device, point) for device, point in zip(self.devices, points)])
        return self._sum_up(own, self._parts(x)[1] - self.u0)

    def slopes(self, x):
        """Derivatives of :meth:`missing`, from finite differences at one device after the other."""
        points, count, sided = self.points(x), len(self.devices), len(self.sided)
        moves = np.zeros((count, 7, x.size))  # of the points, by the unknowns
        for group in self.groups:
            here, z = np.arange(count)[group.place], group.seen.z
            for sign, first in ((1, 0), (-1, 2)):  # i = k - v
                for part, column in ((z, here), (1j * z, count + here)):
                    moves[np.ix_(here, [first], column)] = sign * part.real[:, None]
                    moves[np.ix_(here, [first + 1], column)] = sign * part.imag[:, None]
            island = group.islands[0]
            if island.floats:
                column = 2 * count + sided + self.free.index(island)
                other = self._see(group, group.seen.w + NUDGE * island.leader.w0)
                k = self._parts(x)[0][group.place]
                change = ((other.v0 - group.seen.v0) + (other.z - group.seen.z) @ k) / NUDGE
                moves[here, :4, column] = np.column_stack((change.real, change.imag, -change.real, -change.imag))
                moves[here, 5, column] = island.leader.w0
        order = np.arange(count)
        moves[order, 2, order] += 1
        moves[order, 3, count + order] += 1
        for k, device in enumerate(self.sided):
            moves[self.order[device], 4, 2 * count + k] = 1
        for k, island in enumerate(self.free, 2 * count + sided):
            for device in island.sharing:
                moves[self.order[device], 6, k] = 1

        own = np.zeros((count, 5, x.size))
        for k, device in enumerate(self.devices):
            for j in np.flatnonzero(moves[k].any(axis=1)):
                width = NUDGE * (device.w0 if j == 5 else 1.0)
                step = width * (np.arange(7) == j)
                slope = (self._ask(device, points[k] + step) - self._ask(device, points[k] - step)) / (2 * width)
                own[k] += np.outer(slope, moves[k, j])
        rest = np.zeros((sided, x.size))
        rest[:, 2 * count:2 * count + sided] = np.eye(sided)
        return self._sum_up(own, rest)

    # ----------------------------------------------------------------------- the search
    def start(self, told=False):
        """First values of the unknowns.

        With ``told`` the devices begin at the voltages that the circuit expects at their nodes. Without these, those
        that make a voltage have the angles from the user.
        """
        k, u, free = np.zeros(len(self.devices), complex), self.u0.copy(), np.zeros(len(self.free))
        for group in self.groups:
            group.seen = self._see(group, group.islands[0].leader.w0 if group.islands[0].floats
                                   else 2 * math.pi * group.hertz)
            if told:
                volts = np.nan_to_num(group.seen.first @ self.expected)  # zero where the circuit expects nothing
                for j, device in enumerate(group.devices):
                    if device.forms and abs(volts[j]) <= SMALL:
                        volts[j] = device.level * cmath.exp(1j * device.angle)
                known = np.abs(volts) > SMALL
                # Where a device makes the voltage, k follows from it. Where nobody knows it, the device gives nothing.
                matrix, given = group.seen.z - np.diag(~known), volts * known - group.seen.v0
                for j, device in enumerate(group.devices):
                    if known[j] and not device.forms:
                        matrix[j], given[j] = np.arange(known.size) == j, volts[j] + device.guess(volts[j])
                first = np.linalg.lstsq(matrix, given, rcond=None)[0]
                for j in np.flatnonzero(~known):
                    first[j] += group.devices[j].guess(first[j] if abs(first[j]) > SMALL else group.devices[j].level)
                k[group.place] = first
                continue
            volts = group.seen.v0.copy()
            for island in group.islands:
                if island.leader:  # its voltage alone, which tells how transformers turn the angles
                    j = group.devices.index(island.leader)
                    volts += group.seen.z[:, j] / group.seen.z[j, j] * cmath.exp(1j * island.leader.angle)
            for device, volt in zip(group.devices, volts):
                v = device.level * (volt / abs(volt) if abs(volt) > SMALL else 1.0)
                k[self.order[device]] = v + device.guess(v)
        return np.concatenate((k.real, k.imag, u, free))

    def newton(self, x):
        """Newton's method with a line search. Return the unknowns and what is still missing."""
        left = self.missing(x)
        for _ in range(MOST):
            size = np.abs(left).max()
            if size <= ENOUGH:
                break
            slopes = self.slopes(x)
            try:
                step = np.linalg.solve(slopes, left)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(slopes, left, rcond=None)[0]
            part = min(1.0, 1 / max(np.abs(step).max(), 1e-300))
            while part > 1e-4:
                try:
                    after = self.missing(x - part * step)
                    if np.abs(after).max() < (1 - part / 4) * size:
                        break
                except (ArithmeticError, RuntimeError, ValueError):  # it went to where there is no solution at all
                    pass
                part /= 2
            else:
                break  # rounding errors, or a dead end
            x, left = x - part * step, after
        return x, left

    def run(self, x=None):
        """Find the point, from the unknowns ``x`` of an earlier one if the bridges have changed. Return them."""
        for device in self.devices:
            device.part = 1.0  # an earlier search, with more devices, can have changed it
        told = bool(self.net.expected) or any(device.forms and device.angle != Device.angle for device in self.devices)
        if x is None:
            x = self.start(told)
        else:
            told = False
            for group in self.groups:
                if np.abs(self._unbalanced(group) - group.seen.bridges).max() > ENOUGH:
                    group.seen = self._see(group, group.seen.w)
        for _ in range(ROUNDS):
            x, left = self.newton(x)
            if told and not np.abs(left).max() <= ROUNDED:
                x, left = self.newton(self.start())
            told = False
            if not np.abs(left).max() <= ROUNDED:
                for part in STAIRS:
                    for device in self.devices:
                        device.part = part
                    x, left = self.newton(x if part else self.start())
                    if not np.abs(left).max() <= ROUNDED:
                        self._give_up(left)
            changed = 0.0
            for group in self.groups:
                volts = group.seen.opened + group.seen.answers @ self._parts(x)[0][group.place]
                for device, second in zip(group.devices, group.seen.second @ volts):
                    changed, device.second = max(changed, abs(second - device.second)), complex(second)
            if changed <= ENOUGH:
                break
            for group in self.groups:
                group.seen = self._see(group, group.seen.w)
        self._turn(x)
        points = self.points(x)[[self.order[device] for device in self.sided]]
        alone = [point[4] + own * self._ask(device, point)[2]  # DC voltages without the device's own current
                 for device, point, own in zip(self.sided, points, np.diag(self.falls))]
        asleep = [device for device, point, u in zip(self.sided, points, alone)
                  if device.sleeps(complex(*point[:2]), u)]
        if asleep:
            raise _Asleep(*asleep)
        return x

    def _turn(self, x):
        """Give every island the angle of its leader.

        Without a source every point has a twin in which all voltages and currents have the other sign. The
        equations hold there too.
        """
        points = self.points(x)
        for island in self.free:
            if self._ask(island.leader, points[self.order[island.leader]])[4] < 0:
                for device in island.members:
                    k = self.order[device]
                    x[[k, len(self.devices) + k]] *= -1
                    device.second *= -1

    def _give_up(self, left):
        """Name the device that is in the way, or the one that is farthest from a solution."""
        asleep = [device for device, u in zip(self.sided, self.u0) if device.sleeps(device.level, u)]
        if asleep:
            raise _Asleep(*asleep)
        trouble = next((device.trouble for device in self.devices if device.trouble), None)
        if trouble:
            raise ValueError(trouble)
        count = len(self.devices)
        far = np.hypot(left[:count], left[count:2 * count])
        device = self.devices[int(np.argmax(far))]
        raise ValueError(f"found no steady state in which {device.name!r} works. Perhaps the network cannot carry its "
                         "power, or two devices hold different voltages at one node")


def find(net, dt, y_r, waves, sources, devices):
    """Find the operating point and put all devices there.

    Return the voltages of the nodes for every frequency at which devices work, as (hertz, network, volts)
    with None for the frequency of an island that sets it itself, and the constant currents out of the nodes.
    """
    while True:
        try:
            search = _Search(net, dt, y_r, waves, sources, devices)
            if not search.devices:
                return [], np.zeros(len(net.nodes) + 1)
            x, harmonics = search.run(), []
            if any(device.bridge for device in search.devices):
                from ._harmonics import join

                x, harmonics = join(search, x)
            break
        except _Asleep as found:
            devices = [device for device in devices if device not in found.args]
    points = search.points(x)
    k, parts = search._parts(x)[0], []
    for group in search.groups:
        volts = group.seen.opened + group.seen.answers @ k[group.place]
        parts.append((group.hertz, group.seen.network, volts))
        for device, point, zero in zip(group.devices, points[group.place], group.seen.zero @ volts):
            device.states = device.begin(complex(*point[:2]), complex(*point[2:4]), point[4], group.seen.field,
                                         complex(zero))
        amps, shunts = np.array([device.third for device in group.devices]).T
        if amps.any():
            first, gives = group.seen.first, group.seen.gives
            network = Phasors(net, 3 * group.seen.w * dt, y_r, waves, gives @ on_diagonal(shunts) @ first)
            volts = network.volts(0.0, gives @ amps)
            parts.append((None, network, volts))
            for device, volt in zip(group.devices, first @ volts):
                device.answer(complex(volt))
    taken = np.array([search._ask(device, points[search.order[device]])[2] for device in search.sided])
    return parts + harmonics, search.feeds @ taken
