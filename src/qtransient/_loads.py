"""All composite loads of a circuit, calculated together.

:class:`Loads` keeps the data and states of the loads side by side, one row for each, as
:class:`qtransient._fleet.Fleet` does with generators. A row has three motors with two cages, the filtered voltages of
three phases and the current that a stalled air conditioner would take in each of them.

Besides the states, two kinds of quantities change with time: the admittances with which the air conditioners, the
electronic and the static load take their powers, and the shares of the loads that are connected. After every sample
:meth:`Loads.measure` finds what they will be at the next one, and in between they move in a straight line. So they are
known before a step begins, and only the motors make its equations nonlinear.

All values are in per unit, voltages and currents of their peak values. docs/composite_load.md has the equations.
"""

from __future__ import annotations

import math

import numpy as np

from ._coupling import NUDGE, OFTEN, Family, _smaller
from .motor import CREEP

#: Damping of the filters that measure the voltage. Their output follows with a time constant of 2 / (K w0).
K = math.sqrt(2)
#: Time constant (s) with which the share of connected loads follows the relays. Many loads never switch at one instant.
SPREAD = 2e-3
#: Below these voltages the static and the electronic load go on as impedances.
LOWEST, LEAST = 0.5, 0.1
#: Below this voltage air conditioners take the current of a stalled motor in any case.
STANDSTILL = 0.4
#: Below this voltage of the positive sequence nobody can tell the frequency. A larger deviation than ``FARTHEST`` is a
#: jump of the angle, as in a fault.
QUIET, FARTHEST = 0.1, 0.1
#: Inverse-time characteristic for stalling: voltages, and the time in cycles. From the last voltage on none stalls.
STALLING = (0.45, 0.49, 0.55, 0.565), (2.0, 3.0, 12.0, 15.0)
#: By how much an admittance or a share can move until the simulation measures again how good its derivatives are.
DRIFT = 1e-6
#: The results of this many samples are calculated together.
BATCH = 64
#: Relays look at the voltages at about this distance (s).
LOOK = 2e-4
#: A time counts as over when this share of a step is still missing, because of rounding errors.
EARLY = 1e-6
NEVER, TINY = math.inf, 1e-300

#: Places of the states in a row: flux linkages of the stator and of both cages for each motor and the speeds of the
#: motors, then the filtered voltage of each phase as a complex number and the current of a stalled air conditioner.
FLUX, SPEED, WAVE, LOCKED, WIDTH = slice(0, 18), slice(18, 21), slice(21, 27), slice(27, 30), 30
#: From the phases to a vector as a complex number, and from complex phases to their positive sequence.
VECTOR = 2 / 3 * np.exp(2j * math.pi / 3 * np.arange(3))
POSITIVE = VECTOR / 2
#: From a vector back to the phases, for its real and its imaginary part.
ALPHA, BETA = np.array([1.0, -0.5, -0.5]), np.array([0.0, math.sqrt(0.75), -math.sqrt(0.75)])
#: What is recorded for every load. A to D are the motors, E is the electronic load and S the static one.
SIGNALS = ("v", "p", "q", *(f"{motor}.{name}" for motor in "ABC" for name in ("p", "q", "speed", "on")),
           "D.p", "D.q", "D.on", "D.stalled", "E.p", "E.q", "E.on", "S.p", "S.q")


def _lag(dt, seconds):
    """Weights of a first-order lag for its old output and for its input at both ends of a step.

    They are exact if the input moves in a straight line. ``seconds`` has the time constants.
    """
    seconds = np.maximum(seconds, 1e-6 * dt)
    kept, mean = np.exp(-dt / seconds), -np.expm1(-dt / seconds) * seconds / dt
    return kept, mean - kept, 1 - mean


def _ramp(value, low, high):
    """0 below ``low``, 1 above ``high`` and a straight line in between."""
    return np.minimum(np.maximum((value - low) / np.maximum(high - low, 1e-9), 0.0), 1.0)


def _powers(values, exponents):
    """Powers of positive values, with an axis more at the end for the exponents."""
    return np.exp(np.log(values)[..., None] * exponents)


class Air:
    """Characteristic of running air conditioners in per unit of their rating.

    ``load`` is their power at the voltage ``start``, and ``factor`` the power factor that they have at the rated one.
    Above and below the voltage ``knee`` a factor times a power of the distance is added to P and to Q: ``factors``
    and ``exponents`` have those for P and Q below it and then those above it. The arrays have an axis for the phases,
    and the last two also one for these four values.
    """

    def __init__(self, load, factor, start, knee, factors, exponents, resistance, reactance):
        self.knee, self.factors, self.exponents = knee, factors, exponents
        self.p0 = self.q0 = 0.0
        self.p0 = load - self.power(start)[0]
        self.q0 = load * np.tan(np.arccos(factor)) - self.power(np.ones_like(knee))[1]
        square = resistance ** 2 + reactance ** 2
        self.g, self.b = resistance / square, reactance / square  # of a stalled motor
        low, high = np.full_like(knee, STANDSTILL), np.maximum(knee, STANDSTILL)
        for _ in range(60):
            middle = (low + high) / 2
            over = self.g * middle ** 2 > self.power(middle)[0]
            low, high = np.where(over, low, middle), np.where(over, middle, high)
        #: The voltage at which running and stalled motors take the same active power
        self.meet = np.where(self.g * knee ** 2 > self.power(knee)[0], high, STANDSTILL)

    def power(self, volts):
        """P and Q at these voltages."""
        over = volts - self.knee
        above = (over > 0)[..., None]
        more = np.where(above, self.factors[..., 2:], self.factors[..., :2]) * _powers(
            np.maximum(np.abs(over), TINY), np.where(above, self.exponents[..., 2:], self.exponents[..., :2]))
        return self.p0 + more[..., 0], self.q0 + more[..., 1]


class Static:
    """Characteristic of the static load, whose power is ``p`` and ``q`` at the rated voltage.

    ``factors`` and ``exponents`` have two terms for P and then two for Q. A constant power is the rest.
    """

    def __init__(self, p, q, factors, exponents):
        rest = 1 - factors[..., ::2] - factors[..., 1::2]
        self.p = p[..., None] * np.concatenate([factors[..., :2], rest[..., :1]], axis=-1)
        self.q = q[..., None] * np.concatenate([factors[..., 2:], rest[..., 1:]], axis=-1)
        nothing = np.zeros_like(rest[..., :1])
        self.exponents = np.concatenate([exponents[..., :2], nothing, exponents[..., 2:], nothing], axis=-1) - 2

    def admittance(self, volts):
        """P and Q at these voltages over their square."""
        terms = _powers(np.maximum(volts, LOWEST), self.exponents)
        return (terms[..., :3] * self.p).sum(axis=-1), (terms[..., 3:] * self.q).sum(axis=-1)


class Loads(Family):
    """All composite loads of a circuit during one run.

    ``values`` are the quantities that change with time besides the states, at the last sample: the admittances of the
    phases as complex numbers G - j B, the shares of the stalled air conditioners times their rating, and the shares of
    the motors A to C that are connected. ``slope`` is their change per second until the next sample.
    """

    smooth = True

    def __init__(self, members, width, ends):
        super().__init__(members, width, ends)
        self.models = [data.model for data in members]
        self.kept, self.running = [], [None] * self.count
        self.gather()

    def check(self, u):
        """Nothing to check, since users do not write these equations."""

    def waves(self):
        rates = np.repeat(self.w0, self.width + self.ends, axis=1)
        rates[:, SPEED] *= 2
        return rates

    def unchanged(self, t):
        return True  # everything goes on from its present value

    # --------------------------------------------------------------- data as arrays
    def gather(self):
        """Put the data of all loads into arrays, a row for each. The second axis has the phases or the motors."""
        models, n = self.models, self.count

        def of(pick, *shape):
            return np.array([pick(model) for model in models], dtype=float).reshape(n, *(shape or (1,)))

        def data(names):
            return [of(lambda model, name=name: getattr(model.data, name)) for name in names.split()]

        def motors(pick, *shape):
            return np.array([[pick(motor) for motor in model.motors] for model in models], float).reshape(n, 3, *shape)

        def levels(names):
            return of(lambda model: [[getattr(motor, name) for name in names.split()] for motor in model.data._motors],
                      3, 2)

        self.w0, self.until = of(lambda model: model._w0), of(lambda model: model.hold_s)[:, 0]
        self.w = self.w0  # of the filters, see tune()
        self.per_volt, self.amps = 1 / of(lambda model: model.volts), of(lambda model: model.amps)
        self.line_v, self.va = (of(pick)[:, 0] for pick in (lambda model: model.line_v, lambda model: model.va))
        self.start = of(lambda model: model.start_pu)
        self.shares = of(lambda model: model.shares, 1, 6)  # of all kinds of loads in the power at the start

        self.per_x, self.ohms = motors(lambda motor: motor._per_x, 3, 3).astype(complex), motors(lambda m: m._r, 3)
        self.inertia, self.hurry = 1 / motors(lambda motor: motor._twice_h), motors(lambda motor: motor._hurry)
        self.ratings = of(lambda model: model.ratings, 3)  # over that of the load
        self.torque, self.power = of(lambda model: model.torques, 3), of(lambda model: model.powers, 3)
        self.trip_volts, self.trip_s, self.trip_share = map(levels, ("vtr1_pu vtr2_pu", "ttr1_s ttr2_s", "ftr1 ftr2"))
        self.back_volts, self.back_s = map(levels, ("vrc1_pu vrc2_pu", "trc1_s trc2_s"))

        self.resistance, reactance = data("rstall_pu xstall_pu")
        self.rate = self.w0 / reactance
        self.air = Air(*data("lfmd comppf"), self.start, of(lambda model: model.knee_pu), *(
            np.stack(data(names), axis=-1) for names in ("kp2 kq2 kp1 kq1", "np2 nq2 np1 nq1")), self.resistance,
            reactance)
        self.air_rating = of(lambda model: model.air_rating)
        self.stall_volts, self.stall_s = of(lambda model: model.stall_pu), data("tstall_s")[0]
        self.inverse = self.stall_s < 0
        self.restarts, self.again_volts, self.again_s = data("frst vrst_pu trst_s")
        self.open1, self.open2, self.close1, self.close2 = data("vc1off_pu vc2off_pu vc1on_pu vc2on_pu")
        self.relayed, *relay = data("fuvr vtr1_pu vtr2_pu ttr1_s ttr2_s")
        self.relay_volts, self.relay_s = (np.stack(relay[k:k + 2], axis=-1) for k in (0, 2))
        self.heat_s, *warm = data("tth_s th1t th2t")
        # A second temperature that is not above the first one switches the protection off
        self.warm1, self.warm2 = (np.where(warm[1] > warm[0], each, far)[..., None]
                                  for each, far in zip(warm, (1e30, 2e30)))
        self.tv, self.tf, self.kpf, self.kqf, self.pfrq, self.qfrq = data("tv_s tf_s cmpkpf cmpkqf pfrq qfrq")

        self.electronic = of(lambda model: model.electronic, 2) @ np.array([[1], [-1j]])  # P - j Q
        self.off1, self.off2, self.recovers = data("vd1_pu vd2_pu frcel")
        self.lowest_e = np.maximum(self.off2, LEAST)
        p, q = of(lambda model: model.static, 2).T[..., None]
        self.static = Static(p, q, *(np.stack(data(names), axis=-1) for names in ("p1c p2c q1c q2c",
                                                                                  "p1e p2e q1e q2e")))
        self.fast = np.maximum(p, 0.0)  # the conductance for all but the fundamental
        self.compensation = of(lambda model: model.compensation_pu)
        # Above this voltage no relay has anything to do, as long as all loads are connected
        self.fine = np.max([self.trip_volts.max(axis=(1, 2), keepdims=True)[..., 0], self.back_volts.max(
            axis=(1, 2), keepdims=True)[..., 0], self.stall_volts, self.relay_volts.max(axis=2), self.close1,
            self.off1, self.air.meet, np.where(self.inverse, STALLING[0][-1], 0.0)], axis=0) + EARLY
        self.release(-NEVER)
        self.rest()

    def rest(self):
        """Let all loads be connected and run, at the voltage for which their data are made."""
        n, volts = self.count, np.repeat(self.start, 3, axis=1)
        self.calm, self.moving = True, False  # whether no relay is at work, and whether the shares still change
        self.usual = self.before = self.seen = self.slow = volts
        self.low_since = self.high_since = np.full((n, 3, 2), NEVER)
        self.tripped = np.zeros((n, 3, 2), dtype=bool)
        self.stall_since = self.again_since = np.full((n, 3), NEVER)
        self.stuck_a = self.stuck_b = self.back_b = self.cut = np.zeros((n, 3), dtype=bool)
        self.dose, self.haste = np.zeros((n, 3)), None
        self.relay_since, self.closed, self.cool = np.full((n, 3, 2), NEVER), np.ones((n, 3)), np.ones((n, 3, 2))
        self.lowest = np.maximum(np.minimum(volts, self.off1), self.off2)
        self.heard, self.wave = np.zeros((n, 1)), np.zeros(n, dtype=complex)  # frequency, last positive sequence
        # Shares of the air conditioners that run and that take the current of a stalled motor, of the electronic load,
        # and of the air conditioners that have stalled for good. Each has three phases.
        self.share = self.aim = np.repeat(np.repeat([[[1.0], [0.0], [1.0], [0.0]]], 3, axis=2), n, axis=0)
        self.on = self.on_aim = np.ones((n, 3))
        self.values = self.ahead = self.admittances(volts, self.share, self.on)
        self.warm = self.heat = np.repeat(self.heating(*self.taken)[..., None], 2, axis=2)
        self.slope, self.when, self.made = None, 0.0, None

    def tune(self, dt):
        """Prepare what depends on the time step."""
        self.dt, self.follows = dt, math.exp(-dt / SPREAD)
        self.follow(self.heard)
        self.every = max(1, round(LOOK / dt))  # samples between two looks of the relays
        self.look = look = self.every * dt
        self.turn, self.lag_v = self.w0[:, 0] * look, _lag(dt, self.tv - 2 / (K * self.w0))
        self.lag_f, self.lag_h = (-np.expm1(-look / np.maximum(each, 1e-6 * dt)) for each in (self.tf, self.heat_s))

    def follow(self, heard):
        """Let the filters work at a frequency that deviates by these shares. So their samples are exact there."""
        self.heard, self.w = heard, 2 / self.dt * np.tan(self.w0 * (1 + heard) * self.dt / 2)

    def release(self, t):
        """Hold the speeds of the motors until their time has come. Meanwhile the flux of their cages settles fast."""
        self.held = self.until > t
        self.holding, held = bool(self.held.any()), self.held[:, None]
        self.faster, self.free = np.where(held, self.hurry, 1.0), np.where(held, 0.0, self.inertia)
        self.damping = self.ohms * np.stack([np.ones_like(self.faster), self.faster, self.faster], axis=-1)

    def begin(self, row, wave, w):
        """Let a load begin in steady state, with these complex voltages of its phases and this angular frequency."""
        volts, one = np.abs(wave), complex(wave @ POSITIVE)
        for name in ("usual", "before", "seen", "slow"):
            setattr(self, name, np.vstack([getattr(self, name)[:row], volts, getattr(self, name)[row + 1:]]))
        self.lowest = np.maximum(np.minimum(self.before, self.off1), self.off2)
        self.heard[row], self.wave[row] = w / self.w0[row] - 1, one * np.exp(-1j * w * self.look)
        self.follow(self.heard)
        self.until[row] = -NEVER
        self.release(0.0)
        self.values = self.ahead = self.admittances(self.before, self.share, self.on)
        self.warm = self.heat = np.repeat(self.heating(*self.taken)[..., None], 2, axis=2)

    # -------------------------------------------------------------------- equations
    def given(self, t):
        """The quantities that change with time besides the states, at a time between two samples."""
        return self.values if self.slope is None else self.values + (t - self.when) * self.slope

    def evaluate(self, t, u, y):
        self.answer(t, *self.split(u), *self.split(y))

    def answer(self, t, x, v, dx, amps):
        """Write the slopes and currents of all loads. More axes in front stand for more points."""
        given, volts = self.given(t), v * self.per_volt
        # Motors A to C
        flux, speed = x[..., FLUX].view(complex), x[..., SPEED]
        flux = flux.reshape(*flux.shape[:-1], 3, 3)
        i = (self.per_x @ flux[..., None])[..., 0]
        change = -self.damping * i
        change[..., 0] += (volts @ VECTOR)[..., None]
        turning = 1 + self.faster * (speed - 1) if self.holding else speed
        change[..., 1:] += 1j * turning[..., None] * flux[..., 1:]
        dx[..., FLUX].view(complex)[...] = (self.w0[..., None] * change).reshape(*x.shape[:-1], 9)
        dx[..., SPEED] = self.free * ((flux[..., 0].conj() * i[..., 0]).imag - self.load(speed))
        # Everything else, phase by phase
        wave, locked = x[..., WAVE].view(complex), x[..., LOCKED]
        beside = volts - wave.real
        dx[..., WAVE].view(complex)[...] = self.w * (K * beside + 1j * wave)
        dx[..., LOCKED] = self.rate * (volts - self.resistance * locked)
        amps[...] = self.amps * self.current(given, i[..., 0], beside, wave, locked)

    def current(self, given, motors, beside, wave, locked):
        """Current of each phase from those of the motors and from the states of the other loads."""
        total = (motors * (given[..., 9:] * self.ratings)).sum(axis=-1)
        return (self.fast * beside + (given[..., :6].view(complex) * wave).real + given[..., 6:9] * locked
                + total.real[..., None] * ALPHA + total.imag[..., None] * BETA)

    def load(self, speed):
        """Torque of the loads of the motors. It holds a shaft but never turns it."""
        return self.torque * np.tanh(speed / CREEP) * np.maximum(speed, 0.0) ** self.power

    def admittances(self, volts, share, on):
        """What :attr:`values` are at these voltages of the phases and with these shares of connected loads."""
        run, stuck, served = share[:, 0], share[:, 1], share[:, 2]
        of_air, out = np.maximum(volts, self.air.meet), np.empty((self.count, 12))
        g, b = out[:, 0:6:2], out[:, 1:6:2]
        (p, q), (gs, bs), square = self.air.power(of_air), self.static.admittance(volts), of_air ** 2
        self.taken, rating = (p, q, square), run * self.air_rating / square
        g[:] = rating * p * (1 + self.kpf * self.heard) + gs * (1 + self.pfrq * self.heard)
        b[:] = -rating * q * (1 + self.kqf * self.heard) - bs * (1 + self.qfrq * self.heard)
        y = out[:, :6].view(complex)
        y += served * self.electronic / np.maximum(volts, self.lowest_e) ** 2
        out[:, 6:9], out[:, 9:] = stuck * self.air_rating, on
        if not self.calm or self.moving:
            # The compensation of loads that are off goes with them. Its capacitors stay in the circuit.
            kinds = self.shares
            b -= self.compensation * (1 - (kinds[..., :3] * on[:, None]).sum(axis=-1) - kinds[..., 3] * (run + stuck)
                                      - kinds[..., 4] * served - kinds[..., 5])
        return out

    def differentiate(self, t, u, y, scale):
        """As in the base class, but for all loads and all variables at once."""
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
        self.made = self.given(t)
        return np.ascontiguousarray(_smaller(up, down).transpose(1, 2, 0))

    # -------------------------------------------------------------- after each sample
    @property
    def columns(self):
        return self.count * len(SIGNALS)

    def table(self):
        """The last samples of all signals, for each sample, load and signal."""
        return self.samples.reshape(len(self.samples), self.count, len(SIGNALS))

    def measure(self, now, coupling):
        """Keep the sample for :meth:`settle`, let the relays work and find what the next step needs."""
        x, v = self.split(coupling.here)
        self.values, self.when = self.ahead, now.t
        self.kept.append((now._row, x, v, self.values, self.share, self.heard))
        wave = x[:, WAVE].view(complex)
        volts = np.abs(wave)
        kept, first, last = self.lag_v  # contactors and some relays see the voltage with a lag
        seen = np.where(self.held[:, None], self.usual, volts) if self.holding else volts
        self.slow, self.seen = kept * self.slow + first * self.seen + last * seen, seen
        if now.step % self.every == 0:
            self.watch(now.t, seen, wave @ POSITIVE, coupling)
        if self.moving:  # the shares follow alike in every step
            self.share = self.aim + self.follows * (self.share - self.aim)
            self.on = self.on_aim + self.follows * (self.on - self.on_aim)
        self.ahead = self.admittances(np.maximum(2 * volts - self.before, 0.0), self.share, self.on)
        self.before, self.slope = volts, (self.ahead - self.values) / self.dt
        if len(self.kept) >= BATCH:
            self.settle()

    def watch(self, t, volts, one, coupling):
        """Look at the voltages of all phases and at their positive sequence."""
        turned = one * self.wave.conj()
        shift = np.where(np.abs(turned) > QUIET ** 2, np.minimum(np.maximum(
            np.angle(turned) / self.turn - 1, -FARTHEST), FARTHEST), self.heard[:, 0])
        self.follow(self.heard + self.lag_f * (shift[:, None] - self.heard))
        self.wave = one
        size = np.abs(one)
        if self.holding:
            if (self.held & (self.until <= t + EARLY * self.dt)).any():
                self.release(t + EARLY * self.dt)
                coupling.renew()
            size = np.where(self.held, self.usual[:, 0], size)
        heat = self.heating(*self.taken)[..., None]  # of running motors D
        if self.calm and (volts > self.fine).all():
            self.warmer(heat)
        else:
            self.protect(t, volts, size, heat)
            self.moving = max(np.abs(self.share - self.aim).max(), np.abs(self.on - self.on_aim).max()) > EARLY
            if not self.moving:
                self.share, self.on = self.aim, self.on_aim
        if self.made is not None and np.abs(self.values - self.made).max() > DRIFT:
            coupling.trust.ago = max(coupling.trust.ago, OFTEN)

    def protect(self, t, volts, size, heat):
        """Let relays, contactors and thermal switches decide which loads are connected.

        ``volts`` are the voltages of the phases, and ``size`` is that of the positive sequence. ``heat`` is what
        warms the air conditioners that run.
        """
        late = t + EARLY * self.dt

        def since(before, active):
            return np.where(active, np.minimum(before, t), NEVER)

        # Motors A to C: two undervoltage relays, whose loads can come back
        size = size[:, None, None]
        self.low_since = since(self.low_since, ~self.tripped & (size < self.trip_volts))
        self.high_since = since(self.high_since, self.tripped & (size > self.back_volts))
        self.tripped = (self.tripped | (late - self.low_since >= self.trip_s)) & (late - self.high_since < self.back_s)
        self.on_aim = 1 - (self.trip_share * self.tripped).sum(axis=-1)

        # Air conditioners stall, and a part of them restarts. A motor that has restarted does not stall again.
        self.stall_since = since(self.stall_since, volts < self.stall_volts)
        stall = late - self.stall_since >= np.abs(self.stall_s)
        if self.inverse.any():
            stall = np.where(self.inverse, self.dosed(volts), stall)
        self.stuck_a, self.stuck_b = self.stuck_a | stall, self.stuck_b | (stall & ~self.back_b)
        self.again_since = since(self.again_since, self.stuck_b & (volts > self.again_volts))
        again = late - self.again_since >= self.again_s
        self.stuck_b, self.back_b = self.stuck_b & ~again, self.back_b | again
        # Each contactor closes at a higher voltage than that at which it opens, and in between it stays as it is
        self.closed = np.minimum(np.maximum(self.closed, _ramp(self.slow, self.close2, self.close1)),
                                 _ramp(self.slow, self.open2, self.open1))
        self.relay_since = since(self.relay_since, self.slow[..., None] < self.relay_volts)
        self.cut = self.cut | (late - self.relay_since >= self.relay_s).any(axis=-1)
        # The currents heat the motors that do not restart and those that do
        low, stuck = volts < self.air.meet, np.stack([self.stuck_a, self.stuck_b], axis=-1)
        self.warmer(np.where(stuck | low[..., None], (volts ** 2 * self.air.g)[..., None], heat))
        self.cool = np.minimum(self.cool, 1 - _ramp(self.warm, self.warm1, self.warm2))
        parts = self.cool * np.stack([1 - self.restarts, self.restarts], axis=-1)
        left = self.closed * (1 - self.relayed * self.cut)
        connected, stalled = left * parts.sum(axis=-1), left * (parts * stuck).sum(axis=-1)
        locked = np.where(low, connected, stalled)

        # Electronic load: what comes back depends on the lowest voltage so far
        self.lowest = np.maximum(np.minimum(self.lowest, volts), self.off2)
        above = np.maximum(np.minimum(volts, self.off1) - self.lowest, 0.0)
        served = np.where(volts < self.off2, 0.0, np.minimum(
            (self.lowest - self.off2 + self.recovers * above) / np.maximum(self.off1 - self.off2, 1e-9), 1.0))
        self.aim = np.stack([connected - locked, locked, served, stalled], axis=1)
        self.calm = bool((self.aim[:, 0] == 1).all() and (served == 1).all() and (self.on_aim == 1).all()
                         and (volts > self.fine).all() and (self.closed == 1).all()
                         and (self.warm < self.warm1).all())

    def dosed(self, volts):
        """Whether air conditioners with the inverse-time characteristic have stalled."""
        haste = np.where(volts < STALLING[0][-1], self.w0 / (2 * math.pi) / np.interp(volts, *STALLING), 0.0)
        before, self.haste = self.haste, haste  # each is 0 or one over the time that it takes
        if before is not None:
            more = np.where(before > 0, self.look * (before + haste) / 2, 0.0)
            self.dose = np.where(haste > 0, self.dose + more, 0.0)
        return self.dose >= 1 - EARLY

    def heating(self, p, q, square):
        """Heat in air conditioners that run, as the square of their current times the resistance of a stalled one."""
        return (p ** 2 + q ** 2) / square * self.resistance

    def warmer(self, heat):
        """Follow the temperature of the motors D that do not restart and of those that do."""
        self.warm, self.heat = self.warm + self.lag_h[..., None] * ((self.heat + heat) / 2 - self.warm), heat

    def settle(self):
        """Calculate the results of the samples that wait for it."""
        if not self.kept:
            return
        (rows, *parts), self.kept = zip(*self.kept), []
        x, v, given, share, heard = (np.array(part) for part in parts)
        volts, wave, watts = v * self.per_volt, x[..., WAVE].view(complex), self.va[:, None]
        flux = x[..., FLUX].view(complex)
        i = (self.per_x[..., 0, :] * flux.reshape(*flux.shape[:-1], 3, 3)).sum(axis=-1)
        amps = self.current(given, i, volts - wave.real, wave, x[..., LOCKED])
        vector, square = volts @ VECTOR, np.abs(wave) ** 2
        out = np.empty((len(rows), self.count, len(SIGNALS)))
        out[..., 0] = np.abs(wave @ POSITIVE) * self.line_v
        out[..., 1] = 2 / 3 * (volts * amps).sum(axis=-1) * self.va
        out[..., 2] = (vector * (amps @ VECTOR).conj()).imag * self.va
        power = vector[..., None] * i.conj() * given[..., 9:] * self.ratings * watts
        for k, values in enumerate((power.real, power.imag, x[..., SPEED], given[..., 9:])):
            out[..., 3 + k:15:4] = values
        run, stuck, served, stalled = (share[:, :, k] for k in range(4))
        size = np.abs(wave)
        of_air = np.maximum(size, self.air.meet)
        kinds = zip(self.air.power(of_air), (self.kpf, self.kqf), (self.air.g, self.air.b),
                    self.static.admittance(size), (self.pfrq, self.qfrq))
        for k, (power, more, y, of_static, other) in enumerate(kinds):
            out[..., 15 + k] = (self.air_rating * square * (run * power * (1 + more * heard) / of_air ** 2 + stuck * y)
                                ).mean(axis=-1) * self.va
            out[..., 22 + k] = (square * of_static * (1 + other * heard)).mean(axis=-1) * self.va
        out[..., 17], out[..., 18] = (run + stuck).mean(axis=-1), stalled.mean(axis=-1)
        power = served * self.electronic * square / np.maximum(size, self.lowest_e) ** 2
        out[..., 19], out[..., 20] = power.real.mean(axis=-1) * self.va, -power.imag.mean(axis=-1) * self.va
        out[..., 21] = served.mean(axis=-1)
        self.table()[rows[0]:rows[-1] + 1] = out
