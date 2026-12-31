"""Check the composite load model against differential equations and against a phasor model.

Run python examples/validate_composite_load.py --out benchmark-run from the checkout. The first reference
writes the equations of the WECC specification as one system of differential equations with those of the grid. Its
motors are the block diagram that the specification gives for PSS/E, together with the transients of the stator. SciPy
solves the system with a tolerance of 1e-10 from one look of the relays to the next. The second reference has no
waveforms at all. It calculates with phasors, as PSS/E does, and follows a slow recovery of the voltage over many
seconds. Neither of them shares code with the package. docs/composite_load.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from math import acos, exp, inf, pi, sqrt, tan, tanh
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import qtransient as qt
from validate_grid_following import straight

STEPS = (100e-6, 50e-6, 20e-6, 10e-6)
LOOK = 200e-6  # distance of the instants at which relays look at the voltage
W = 2 * pi * 60.0
PHASES = "abc"
AXES = np.exp(2j * pi / 3 * np.arange(3))  # directions of the phases
#: Vectors in the coordinates alpha, beta and zero from the phases, and back
CLARKE = np.array([[2, -1, -1], [0, sqrt(3), -sqrt(3)], [1, 1, 1]]) / 3
BACK = np.linalg.inv(CLARKE)
#: Voltages behind a transformer Dyn1 from those before it. Its transpose does the same with the currents.
DELTA = np.array([[1, 0, -1], [-1, 1, 0], [0, -1, 1]]) / sqrt(3)
SPREAD, CONTACT = 2e-3, 1e-3  # s with which shares follow their relays, and speed below which a load torque fades
ON = straight((0, 1))
RATED_V, FEEDER_V = 115e3, 12.47e3


class Motors:
    """Motors A, B or C after figure 2 of the specification, in per unit of their rating.

    The states are the flux linkages behind the transient reactance and of the second cage. As voltages they are E'
    and Ek in the figure. The frame turns with the rated frequency.
    """

    def __init__(self, data, share, volts):
        self.d, self.leak, self.share = data, 0.8 * data.lpp_pu, share
        self.gap = data.lp_pu - self.leak
        near = next(s for s in np.linspace(1e-5, 0.3, 3000) if self.steady(s, volts)[0].real > data.lf)
        self.slip = brentq(lambda s: self.steady(s, volts)[0].real - data.lf, 1e-9, near, xtol=1e-15)
        self.power, torque, *self.states = self.steady(self.slip, volts)
        self.torque = torque / (1 - self.slip) ** data.etrq

    def behind(self, first, second):
        """Flux linkage behind the subtransient reactance."""
        d = self.d
        return ((d.lpp_pu - self.leak) * first + (d.lp_pu - d.lpp_pu) * second) / self.gap

    def cages(self, i, first, second):
        """How fast both states change for a rotor that stands still in this frame."""
        d = self.d
        apart = second - self.gap * i - first
        return ((-first + (d.ls_pu - d.lp_pu) * (i + (d.lp_pu - d.lpp_pu) / self.gap ** 2 * apart)) / d.tpo_s,
                -apart / d.tppo_s)

    def steady(self, slip, volts):
        """Power, torque and the flux linkages of stator and cages at a constant slip."""
        # Both states follow from the current: 1j W slip x = a x + b i
        a = np.array([self.cages(0, *unit) for unit in np.eye(2)]).T
        b = np.array(self.cages(1.0, 0.0, 0.0))
        first, second = np.linalg.solve(1j * W * slip * np.eye(2) - a, b)
        i = volts / (self.d.rs_pu + 1j * (self.d.lpp_pu + self.behind(first, second)))
        flux = i * (self.d.lpp_pu + self.behind(first, second))
        return volts * i.conjugate(), (flux.conjugate() * i).imag, flux, first * i, second * i

    def slopes(self, v, flux, first, second, speed):
        """Slopes of all states and the current."""
        i = (flux - self.behind(first, second)) / self.d.lpp_pu
        one, two = self.cages(i, first, second)
        turn = 1j * W * (1 - speed)
        load = self.torque * max(speed, 0.0) ** self.d.etrq * tanh(speed / CONTACT)
        return (W * (v - self.d.rs_pu * i - 1j * flux), one - turn * first, two - turn * second,
                ((flux.conjugate() * i).imag - load) / (2 * self.d.h_s), i)


class Air:
    """Air conditioners after pages 12 and 13 of the specification, in per unit of their rating."""

    def __init__(self, d):
        self.d, self.less = d, 1 + d.lfadj * (d.lfmd - 1)
        self.knee, self.stall = d.vbrk_pu * self.less, d.vstall_pu * self.less
        self.q0 = d.lfmd * tan(acos(d.comppf)) - d.kq1 * (1 - self.knee) ** d.nq1
        self.y = 1 / complex(d.rstall_pu, d.xstall_pu)
        self.meet = brentq(lambda v: self.y.real * v ** 2 - self.running(v).real, 0.4, self.knee, xtol=1e-14)

    def running(self, v, df=0.0):
        """P + j Q."""
        d = self.d
        if v > self.knee:
            p, q = d.lfmd + d.kp1 * (v - self.knee) ** d.np1, self.q0 + d.kq1 * (v - self.knee) ** d.nq1
        else:
            p, q = d.lfmd + d.kp2 * (self.knee - v) ** d.np2, self.q0 + d.kq2 * (self.knee - v) ** d.nq2
        return complex(p * (1 + d.cmpkpf * df), q * (1 + d.cmpkqf * df))


class Relays:
    """What decides which loads are connected. One object for all phases, asked at every look."""

    def __init__(self, d, air, volts, distance=LOOK):
        self.d, self.air, self.distance = d, air, distance
        self.out = [[False, False] for _ in range(3)]  # both shares of the motors A to C
        self.low, self.high = [[inf, inf] for _ in range(3)], [[inf, inf] for _ in range(3)]
        self.phase = [dict(low=inf, ready=inf, dose=0.0, haste=None, stuck=[False, False], again=False,
                           relay=[inf, inf], cut=False, contact=1.0, cool=[1.0, 1.0], least=volts) for _ in range(3)]

    @staticmethod
    def since(before, active, t):
        return (t if before == inf else before) if active else inf

    def motors(self, t, size):
        """Connected shares of the motors A to C by the voltage of the positive sequence."""
        shares = []
        for k, m in enumerate((self.d.motor_a, self.d.motor_b, self.d.motor_c)):
            levels = (m.vtr1_pu, m.ttr1_s, m.ftr1, m.vrc1_pu, m.trc1_s), (m.vtr2_pu, m.ttr2_s, m.ftr2, m.vrc2_pu,
                                                                          m.trc2_s)
            for j, (trip, delay, _, back, wait) in enumerate(levels):
                if not self.out[k][j]:
                    self.low[k][j] = self.since(self.low[k][j], size < trip, t)
                    if t - self.low[k][j] > delay - 1e-9:
                        self.out[k][j], self.high[k][j] = True, inf
                else:
                    self.high[k][j] = self.since(self.high[k][j], size > back, t)
                    if t - self.high[k][j] > wait - 1e-9:
                        self.out[k][j], self.low[k][j] = False, inf
            shares.append(1 - sum(level[2] for level, out in zip(levels, self.out[k]) if out))
        return shares

    def others(self, t, volts, slow, warm):
        """For each phase the shares of motors D that run, that take the current of a stalled one, of connected
        electronic load, and of motors D that have stalled for good."""
        d, found = self.d, []
        for v, late, heat, s in zip(volts, slow, warm, self.phase):
            if d.tstall_s < 0:
                haste = 60 / np.interp(v, (0.45, 0.49, 0.55, 0.565), (2, 3, 12, 15)) if v < 0.565 else 0.0
                s["dose"] = s["dose"] + self.distance * (haste + s["haste"]) / 2 if haste and s["haste"] else 0.0
                s["haste"], stalls = haste, s["dose"] >= 1
            else:
                s["low"] = self.since(s["low"], v < self.air.stall, t)
                stalls = t - s["low"] > d.tstall_s - 1e-9
            if stalls:
                s["stuck"] = [True, s["stuck"][1] or not s["again"]]
            s["ready"] = self.since(s["ready"], s["stuck"][1] and v > d.vrst_pu, t)
            if t - s["ready"] > d.trst_s - 1e-9:
                s["stuck"][1], s["again"] = False, True
            opening = min(max((late - d.vc2off_pu) / (d.vc1off_pu - d.vc2off_pu), 0.0), 1.0)
            closing = min(max((late - d.vc2on_pu) / (d.vc1on_pu - d.vc2on_pu), 0.0), 1.0)
            if s["contact"] > opening:
                s["contact"] = opening
            elif s["contact"] < closing:
                s["contact"] = closing
            for j, (trip, delay) in enumerate(((d.vtr1_pu, d.ttr1_s), (d.vtr2_pu, d.ttr2_s))):
                s["relay"][j] = self.since(s["relay"][j], late < trip, t)
                s["cut"] |= t - s["relay"][j] > delay - 1e-9
            for j in (0, 1):
                s["cool"][j] = min(s["cool"][j], max((d.th2t - max(heat[j], d.th1t)) / (d.th2t - d.th1t), 0.0))
            left = s["contact"] * (1 - d.fuvr * s["cut"])
            groups = [left * (1 - d.frst) * s["cool"][0], left * d.frst * s["cool"][1]]
            stuck = sum(group for group, stuck in zip(groups, s["stuck"]) if stuck)
            locked = sum(groups) if v < self.air.meet else stuck
            # Page 7 of the specification
            s["least"] = max(min(s["least"], v), d.vd2_pu)
            if v < d.vd2_pu:
                served = 0.0
            elif v < d.vd1_pu:
                served = (s["least"] - d.vd2_pu + d.frcel * (v - s["least"])) / (d.vd1_pu - d.vd2_pu)
            elif s["least"] >= d.vd1_pu:
                served = 1.0
            else:
                served = (s["least"] - d.vd2_pu + d.frcel * (d.vd1_pu - s["least"])) / (d.vd1_pu - d.vd2_pu)
            found.append((sum(groups) - locked, locked, served, stuck))
        return found


class Plant:
    """A composite load on a grid with resistance and reactance.

    ``p`` and ``q`` are its powers at the start in per unit of its base ``va``, at 1 per unit of voltage. ``z`` is the
    impedance of the grid on the same base, and ``size`` has the magnitude of the grid voltage of each phase as a
    function of time, over that at the start.
    """

    def __init__(self, data, *, end, size, p=1.0, q=0.2, z=0.01 + 0.1j, va=50e6):
        self.d, self.end, self.p, self.q, self.z, self.va = data, end, p, q, z, va
        self.size = (size,) * 3 if callable(size) else size
        self.emf = 1 + z * complex(p, -q)
        self.start()

    # --------------------------------------------------------------- the same case for the package
    def source(self, k):
        def wave(t):
            return volts * self.size[k](t) * np.cos(W * t + angle)
        volts, angle = sqrt(2 / 3) * RATED_V * abs(self.emf), float(np.angle(self.emf)) - 2 * pi / 3 * k
        wave.before_start = qt.sine(volts * self.size[k](0.0), 60, 90 + np.degrees(angle))
        return wave

    def circuit(self):
        net, ohm = qt.Circuit("composite load"), RATED_V ** 2 / self.va
        for k, phase in enumerate(PHASES):
            net.add_voltage_source(f"V{phase}", f"s{phase}", "0", self.source(k), r_series=self.z.real * ohm)
            net.add_inductor(f"L{phase}", f"s{phase}", phase, self.z.imag * ohm / W)
        return net.add_composite_load("LOAD", list(PHASES), p_w=self.p * self.va, q_var=self.q * self.va,
                                      rated_v=RATED_V, frequency_hz=60, model=self.d, feeder_v=FEEDER_V)

    def run(self, dt, end=None, **options):
        return qt.simulate(self.circuit(), dt, end or self.end, start="steady", **options)

    # ------------------------------------------------------------------------------ the operating point
    def start(self):
        """Tap, feeder and compensation as on pages 4 and 5 of the specification, in per unit."""
        d, i = self.d, complex(self.p, -self.q) / (1.0 if self.d.mva < 0 else 1.0)
        behind = 1 - 1j * d.xxf_pu * i
        self.tap = 1.0
        if d.ltc:
            aim = (d.vmin_pu + d.vmax_pu) / 2
            self.tap = 1 + d.step * round((aim / abs(behind) - 1) / d.step)
            self.tap = min(max(self.tap, d.tmin), d.tmax)
        low, i = behind * self.tap, i / self.tap
        feeder = complex(d.rfdr_pu, d.xfdr_pu)
        self.part = 1.0
        if abs(low - feeder * i) < 0.95:
            self.part = brentq(lambda part: abs(low - part * feeder * i) - 0.95, 0, 1, xtol=1e-15)
        self.volts = low - self.part * feeder * i  # at the end of the feeder, with the phase of the bus
        power, size = self.volts * i.conjugate(), abs(self.volts)
        self.feeder, self.amps = self.part * feeder, i

        given = np.array([d.fma, d.fmb, d.fmc, d.fmd, d.fel])
        self.shares = [*given, 1 - given.sum()]
        self.motors = [Motors(m, share * power.real / m.lf, size)
                       for m, share in zip((d.motor_a, d.motor_b, d.motor_c), given) if share]
        self.air, self.air_rating = Air(d), d.fmd * power.real / d.lfmd
        self.el = d.fel * power.real * complex(1, tan(acos(d.pfel)))
        self.ps = self.shares[-1] * power.real / self.static(size, d.p1c, d.p1e, d.p2c, d.p2e)
        self.qs = self.ps * tan(acos(d.pfs))
        reactive = (sum(m.share * m.power.imag for m in self.motors) + self.air_rating * self.air.running(size).imag
                    + self.el.imag + self.qs * self.static(size, d.q1c, d.q1e, d.q2c, d.q2e))
        self.b = (reactive - power.imag) / size ** 2

    @staticmethod
    def static(v, c1, e1, c2, e2):
        return c1 * v ** e1 + c2 * v ** e2 + 1 - c1 - c2

    def fixed(self, v, df, run, served, gone):
        """Current over voltage of all loads that are neither motors A to C nor stalled, as P - j Q over V squared.

        ``gone`` is the share of the load that is off. Its compensation goes with it.
        """
        d, low, bottom = self.d, max(v, self.air.meet), max(v, 0.5)
        y = run * self.air_rating * self.air.running(low, df).conjugate() / low ** 2
        y += served * self.el.conjugate() / max(v, d.vd2_pu) ** 2
        y += complex(self.ps * self.static(bottom, d.p1c, d.p1e, d.p2c, d.p2e) * (1 + d.pfrq * df),
                     -self.qs * self.static(bottom, d.q1c, d.q1e, d.q2c, d.q2e) * (1 + d.qfrq * df)) / bottom ** 2
        return y - 1j * gone * self.b

    def off(self, on, run, stuck, served):
        fa, fb, fc, fd, fe, fs = self.shares
        return 1 - (fa * on[0] + fb * on[1] + fc * on[2] + fd * (run + stuck) + fe * served + fs)

    # ------------------------------------------------------------------------- the differential equations
    def first(self):
        """All states at t = 0: currents of the feeder, voltages of the capacitors, motors, filters and the rest."""
        turn, size = np.exp(-1j * pi / 6), abs(self.volts)  # the transformer turns all voltages back by 30 degrees
        v, i = self.volts * turn, self.amps * turn
        phases = v * AXES.conj()
        y = [i.real, i.imag, 0.0, *phases.real]
        direction = v / size
        for m in self.motors:
            for x in m.states:
                y += [(x * direction).real, (x * direction).imag]
            y.append(1 - m.slip)
        y += [*phases.real, *phases.imag, *(phases * self.air.y).real]
        warm = abs(self.air.running(size)) ** 2 / size ** 2 * self.d.rstall_pu
        return np.array([*y, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, *[size] * 3, *[warm] * 6], dtype=float)

    def slopes(self, t, y, aims, df):
        """Derivatives of all states, the total current of the phases and the power of the loads."""
        d, count = self.d, len(self.motors)
        i, v = y[:3], y[3:6]
        vector = complex(*(CLARKE @ v)[:2])
        frame = np.exp(-1j * W * t)
        out, drawn, at = np.empty(len(y)), 0j, 6
        shares = y[6 + 7 * count + 9:]
        run, stuck, served, on, slow = (shares[k:k + 3] for k in (0, 3, 6, 9, 15))
        warm = shares[18:24].reshape(3, 2)
        alive = iter(on[[k for k, share in enumerate(self.shares[:3]) if share]])
        for m in self.motors:
            a, b, c, e, f, g, speed = y[at:at + 7]
            s1, s2, s3, faster, amps = m.slopes(vector * frame, complex(a, b), complex(c, e), complex(f, g), speed)
            out[at:at + 7] = s1.real, s1.imag, s2.real, s2.imag, s3.real, s3.imag, faster
            drawn += next(alive) * m.share * amps
            at += 7
        drawn *= frame.conjugate()
        real, quarter, locked = y[at:at + 3], y[at + 3:at + 6], y[at + 6:at + 9]
        sizes = np.hypot(real, quarter)
        load = BACK @ (drawn.real, drawn.imag, 0.0) + self.ps * (v - real) + stuck * self.air_rating * locked
        for k in range(3):
            admittance = self.fixed(sizes[k], df, run[k], served[k], self.off(on, run[k], stuck[k], served[k]))
            load[k] += admittance.real * real[k] - admittance.imag * quarter[k]
        out[at:at + 3] = W * (1 + df) * (sqrt(2) * (v - real) - quarter)
        out[at + 3:at + 6] = W * (1 + df) * real
        out[at + 6:at + 9] = W / d.xstall_pu * (v - d.rstall_pu * locked)
        # Grid, transformer and feeder. The delta side keeps the zero sequence away from the grid
        source = np.array([self.size[k](t) for k in range(3)]) * (self.emf * AXES.conj() / frame).real
        inside = CLARKE @ (DELTA @ source) * self.tap
        near = self.tap ** 2 * np.array([1, 1, 0])
        ohm = near * self.z.real + self.feeder.real
        henry = near * self.z.imag + self.tap ** 2 * d.xxf_pu + self.feeder.imag
        out[:3] = W * (inside - ohm * i - CLARKE @ v) / henry
        out[3:6] = W / self.b * (BACK @ i - load - v / 1e6)
        # Shares, the voltage that contactors see and the temperatures
        base = at + 9
        out[base:base + 15] = (aims - shares[:15]) / SPREAD
        out[base + 15:base + 18] = (sizes - slow) / (d.tv_s - sqrt(2) / W)
        for k in range(3):
            heavy = sizes[k] ** 2 * self.air.y.real
            above = max(sizes[k], self.air.meet)
            light = abs(self.air.running(above)) ** 2 / above ** 2 * d.rstall_pu
            for j in (0, 1):
                hot = self.relays.phase[k]["stuck"][j] or sizes[k] < self.air.meet
                out[base + 18 + 2 * k + j] = ((heavy if hot else light) - warm[k, j]) / d.tth_s
        return out, BACK @ i, load

    def solve(self, times, tolerance=1e-10):
        """What the package reports, at these times."""
        y, count = self.first(), len(self.motors)
        self.relays = Relays(self.d, self.air, abs(self.volts))
        at, looks, df, wave = 6 + 7 * count, round(times[-1] / LOOK), 0.0, None
        states, heard = np.empty((len(times), len(y))), np.empty(len(times))
        kinks = sorted({t for size in self.size for t in size.times})
        for look in range(looks):
            begin, end = look * LOOK, (look + 1) * LOOK
            real, quarter = y[at:at + 3], y[at + 3:at + 6]
            phasors = real + 1j * quarter
            sizes, one = np.abs(phasors), phasors @ AXES / 3
            if wave is not None and abs(one * wave) > 0.01:
                turned = float(np.angle(one * wave.conjugate())) / (W * LOOK) - 1
                df += (1 - exp(-LOOK / self.d.tf_s)) * (min(max(turned, -0.1), 0.1) - df)
            wave = one
            slow, warm = y[at + 24:at + 27], y[at + 27:at + 33].reshape(3, 2)
            motors = self.relays.motors(begin, abs(one))
            others = np.array(self.relays.others(begin, sizes, slow, warm))
            aims = np.r_[others[:, 0], others[:, 1], others[:, 2], motors, others[:, 3]]
            parts = [begin, *(t for t in kinks if begin + 1e-9 < t < end - 1e-9), end]
            for first, last in zip(parts, parts[1:]):
                s = solve_ivp(lambda t, y: self.slopes(min(max(t, first + 1e-12), last - 1e-12), y, aims, df)[0],
                              (first, last), y, method="DOP853", rtol=tolerance, atol=tolerance, dense_output=True)
                now = (times > first + 1e-10) & (times <= last + 1e-10)
                if now.any():
                    states[now], heard[now] = s.sol(times[now]).T, df
                y = s.y[:, -1]
        found = [self.slopes(t, y, np.zeros(15), df)[1:] for t, y, df in zip(times, states, heard)]
        amps, load = (np.array(part) for part in zip(*found))
        base_v, base_i = sqrt(2 / 3) * FEEDER_V, sqrt(2 / 3) * self.va / RATED_V
        shares = states[:, at + 9:at + 24]
        return {"amps": amps @ DELTA * self.tap * base_i, "volts": states[:, 3:6] * base_v,
                "power": 2 / 3 * (states[:, 3:6] * load).sum(axis=1) * self.va,
                "speed": states[:, 12:at:7], "on": shares[:, 9:12],
                "air": (shares[:, :3] + shares[:, 3:6]).mean(axis=1),
                "electronic": shares[:, 6:9].mean(axis=1), "stalled": shares[:, 12:].mean(axis=1)}


class Phasors(Plant):
    """The same load in a program that knows only phasors of the positive sequence, as those for transient stability.

    The currents of the grid, of the stators and of stalled air conditioners follow the voltage at once. A step has two
    stages, and the voltage of each of them is found by iteration.
    """

    def solve(self, times, dt=1e-3):
        d, air = self.d, self.air
        self.relays = Relays(d, air, abs(self.volts), dt)
        fluxes = np.array([m.states[1:] for m in self.motors]) * self.volts / abs(self.volts)
        speeds = np.array([1 - m.slip for m in self.motors])
        z = self.tap ** 2 * (self.z + 1j * d.xxf_pu) + self.feeder
        of_motors = [1 / complex(m.d.rs_pu, m.d.lpp_pu) for m in self.motors]
        alive = [k for k, share in enumerate(self.shares[:3]) if share]
        v = self.volts
        slow, warm = abs(v), np.full(2, abs(air.running(abs(v))) ** 2 / abs(v) ** 2 * d.rstall_pu)
        kept, lagged = np.exp(-dt / np.array([d.tth_s, d.tth_s])), exp(-dt / d.tv_s)
        out = np.empty((round(times[-1] / dt) + 1, 7))

        def network(t, fluxes, v):
            """Voltage at the end of the feeder and the currents of the motors."""
            behind = [1j * m.behind(*flux) for m, flux in zip(self.motors, fluxes)]
            shares = [on[k] * m.share * y for k, m, y in zip(alive, self.motors, of_motors)]
            given = self.size[0](t) * self.emf * self.tap / z + sum(y * e for y, e in zip(shares, behind))
            other = 1 / z + sum(shares) + stuck * self.air_rating * air.y + 1j * self.b
            for _ in range(200):
                old, v = v, given / (other + self.fixed(abs(v), 0.0, run, served, self.off(on, run, stuck, served)))
                if abs(v - old) < 1e-12:
                    return v, [y * (v - e) for y, e in zip(of_motors, behind)]
            raise ArithmeticError(f"no voltage at {t:g} s")

        def slopes(t, fluxes, speeds, v):
            v, amps = network(t, fluxes, v)
            faster = [m.slopes(v, i * m.d.lpp_pu + m.behind(*flux), *flux, speed)
                      for m, i, flux, speed in zip(self.motors, amps, fluxes, speeds)]
            return np.array([each[1:3] for each in faster]), np.array([each[3] for each in faster]), v

        for step in range(len(out)):
            t = step * dt
            on = self.relays.motors(t, abs(v))
            run, stuck, served, stalled = self.relays.others(t, [abs(v)], [slow], [warm])[0]
            v, amps = network(t, fluxes, v)
            out[step] = abs(v), run + stuck, stalled, *on, *speeds[:1]
            first, faster, v = slopes(t, fluxes, speeds, v)
            second, more, _ = slopes(t + dt / 2, fluxes + dt / 2 * first, speeds + dt / 2 * faster, v)
            fluxes, speeds = fluxes + dt * second, speeds + dt * more
            slow = abs(v) + lagged * (slow - abs(v))
            size = max(abs(v), air.meet)
            for j in (0, 1):
                hot = self.relays.phase[0]["stuck"][j] or abs(v) < air.meet
                heat = abs(v) ** 2 * air.y.real if hot else abs(air.running(size)) ** 2 / size ** 2 * d.rstall_pu
                warm[j] = heat + kept[j] * (warm[j] - heat)
        k = np.rint(times / dt).astype(int)
        return {"size": out[k, 0], "air": out[k, 1], "stalled": out[k, 2], "on": out[k, 3:6], "speed": out[k, 6]}


def found(run, times):
    """What the package gives at these times, like Plant.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    signal = lambda name: run.signals[f"LOAD.{name}"][k]
    return {"amps": np.column_stack([run.i(f"LOAD.{p}")[k] for p in PHASES]),
            "volts": np.column_stack([run.v(f"LOAD.end.{p}")[k] for p in PHASES]), "power": signal("p"),
            "speed": np.column_stack([signal(f"{m}.speed") for m in "ABC"]),
            "on": np.column_stack([signal(f"{m}.on") for m in "ABC"]), "air": signal("D.on"),
            "electronic": signal("E.on"), "stalled": signal("D.stalled")}


# ----------------------------------------------------------------------------------------- the cases
def sag(begin, end, depth, ramp=0.5e-3):
    """Magnitude of the voltage, which falls to ``depth`` between two times."""
    return straight((0, 1), (begin, 1), (begin + ramp, depth), (end, depth), (end + ramp, 1))


#: Faster relays and protection than usual, so that all of them have worked after 0.3 s
FAST = dict(vrst_pu=0.6, trst_s=0.05, tth_s=0.5)
CASES = {
    "sag to 80 %": Plant(qt.CMLD(), end=0.2, size=sag(0.02, 0.1, 0.8)),
    "sag to 30 %, motors stall": Plant(qt.CMLD(**FAST), end=0.3, size=sag(0.02, 0.1, 0.3)),
    # The contactors stay closed, and the depth of the sag decides when the motors stall
    "sag to 60 %, inverse-time curve": Plant(
        qt.CMLD(**FAST, tstall_s=-1, vc1off_pu=0.4, vc2off_pu=0.3, vc1on_pu=0.45, vc2on_pu=0.35, ttr1_s=9), end=0.4,
        size=sag(0.02, 0.25, 0.6)),
    "one phase at 10 %": Plant(qt.CMLD(**FAST), end=0.3, size=(sag(0.02, 0.1, 0.1), ON, ON)),
}
QUANTITIES = {"amps": ("current from the bus", "A"), "volts": ("voltage at the loads", "V"), "power": ("power", "W"),
              "speed": ("speed of motors A to C", "pu"), "on": ("motors A to C connected", "pu"),
              "air": ("motors D connected", "pu"), "stalled": ("motors D stalled", "pu"),
              "electronic": ("electronic load connected", "pu")}
#: 35 % air conditioners stall in a fault of five cycles. Only their thermal protection brings the voltage back.
SLOW = Phasors(qt.CMLD(fmd=0.35), end=20.0, size=sag(0.1, 0.1 + 5 / 60, 0.2), z=0.005 + 0.12j)
SETTLED, SLOW_STEP = 1.0, 100e-6  # s from which the slow recovery is compared, and time step for it


def rows(steps=STEPS):
    """Largest errors of the package against the differential equations."""
    out = []
    for name, case in CASES.items():
        times = LOOK * np.arange(1, round(case.end / LOOK) + 1)
        exact = case.solve(times)
        for dt in steps:
            ours = found(case.run(dt), times)
            out += [dict(case=name, reference="differential equations", quantity=quantity, unit=unit, dt_s=dt,
                         max_error=float(np.abs(ours[key] - exact[key]).max()), peak=float(np.abs(exact[key]).max()))
                    for key, (quantity, unit) in QUANTITIES.items()]
    return out


def recovery(case=SLOW, dt=SLOW_STEP):
    """Times, and the results of the package and of the phasor model for the slow recovery."""
    times = 0.02 * np.arange(1, round(case.end / 0.02) + 1)
    run = case.run(dt, keep=["LOAD"])
    k = np.rint(times / dt).astype(int)
    signal = lambda name: run.signals[f"LOAD.{name}"][k]
    ours = {"size": signal("v") / FEEDER_V, "air": signal("D.on"), "stalled": signal("D.stalled"),
            "on": np.column_stack([signal(f"{m}.on") for m in "ABC"]), "speed": signal("A.speed")}
    return times, ours, case.solve(times)


def slow_rows():
    """Largest differences from the phasor model once the first second is over."""
    times, ours, phasors = recovery()
    late, same = times > SETTLED, dict(case="slow recovery", reference="phasor model", dt_s=SLOW_STEP)
    out = [dict(**same, quantity=name, unit="pu", max_error=float(np.abs(ours[key] - phasors[key])[late].max()),
                peak=float(np.abs(phasors[key])[late].max()))
           for key, name in (("size", "voltage at the loads"), ("speed", "speed of motors A"),
                             ("air", "motors D connected"))]
    # The last time at which a relay lets motors A to C come back
    ends = [times[np.flatnonzero((np.diff(each["on"], axis=0) > 0.05).any(axis=1))[-1] + 1]
            for each in (ours, phasors)]
    return [*out, dict(**same, quantity="last motors come back", unit="s", max_error=float(abs(ends[0] - ends[1])),
                       peak=float(ends[1]))]


def study():
    """All rows. Raise an error if waveforms are not second order in the time step or relays work differently."""
    table = rows()
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in table):
        first, *_, last = (r for r in table if (r["case"], r["quantity"]) == key)
        # Second order would divide the error by the square of this ratio. Up to 0.02 % can stay, since the thermal
        # protection notices a stalled motor only at its next look.
        if last["max_error"] > 2e-4 * last["peak"] + first["max_error"] / (first["dt_s"] / last["dt_s"]) ** 1.5:
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    slow = slow_rows()
    for r in slow:
        if r["max_error"] > 0.01 * r["peak"]:
            raise ArithmeticError(f"{r['quantity']}: {r['max_error']:.3g} from the phasor model")
    return table + slow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = study()
    with (args.out / "composite_load.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:32s} {r['quantity']:26s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    print(f"Saved {args.out / 'composite_load.csv'}")


if __name__ == "__main__":
    main()
