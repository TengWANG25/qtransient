"""Check the data center against differential equations, a published pseudo-code and a phasor model.

Run python examples/validate_data_center.py --out benchmark-run from the checkout. The first reference writes the grid,
the transformer, the rectifiers with their phase-locked loop and both loads as one system of differential equations.
SciPy solves it with a tolerance of 1e-10, from one decision of the logic to the next, and finds the instants of these
decisions exactly. Some cases have drives with a bridge of six ideal diodes, and there it also finds the instant at
which each diode changes. The second one is the pseudo-code that PowerWorld has published for the logic of PERC1, for
random voltages. The third one is PERC1 with phasors, as programs for grid studies calculate it. None of them shares
code with the package. docs/data_center.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from cmath import exp as turn
from dataclasses import replace
from math import exp, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import qtransient as qt
from qtransient.perc import Connection

STEPS = (100e-6, 50e-6, 20e-6, 10e-6)
W, PHASES = 2 * pi * 60.0, "abc"
AXES = np.exp(2j * pi / 3 * np.arange(3))  # directions of the phases
BUS_V, LOW_V, POWER = 230e3, 480.0, 100e6
GRID_L, GRID_R, BESIDE_R = 0.05 * BUS_V ** 2 / POWER / W, 0.0025 * BUS_V ** 2 / POWER, BUS_V ** 2 / 50e6
BEGIN, END = 0.05, 0.13  # of the faults
FIRST = 11  # place of the first state of the loads
TOP = 3 * sqrt(3) / pi  # mean voltage behind a diode bridge over the peak voltage of a phase
NONE = 1e-9  # a diode stops when its current is that much below zero
CYCLES = 16  # until the harmonics of a diode bridge repeat in every cycle

IT = qt.PERC1(vcease_pu=0.7, tcease_s=0.02, vrecon_pu=0.9, trecon_s=0.05, tramp_s=0.1)
COOLING = qt.PERC1(vcease_pu=0.6, tcease_s=0.03, vrecon_pu=0.85, trecon_s=0.12, tramp_s=0.05, fcease=0.9, frecon=0.8,
                   qpratio=0.2, np=1.0, nq=2.0, ipmax_pu=1.2)
#: Everything that PERC1 has: droop, reactions to changes of the voltage and lead-lag blocks
RICH = replace(COOLING, vcease_pu=0.3, vrecon_pu=0.35, kdroop=5.0, dbfl_pu=-0.001, dbfh_pu=0.002, kvp=0.02, tvp_s=0.05,
               kvq=-0.01, tvq_s=0.03, tap_s=0.01, tbp_s=0.03, taq_s=0.04, tbq_s=0.02, tf_s=0.03, tv_s=0.015)
#: Drives with a diode bridge. The second ones have more reactance, less storage and stop only in part.
BRIDGE = qt.VFD(trecon_s=0.05, tramp_s=0.08)
SMALL = qt.VFD(reactor_pu=0.05, storage_s=0.01, vcease_pu=0.8, fcease=0.7, trecon_s=0.02, tramp_s=0.05, frecon=0.5)


def pulses(t):
    """IT equipment that computes in pulses of 8 Hz from 0.06 s on."""
    return 0.75 + 0.25 * sin(2 * pi * 8 * (t - 0.06)) if t >= 0.06 else 1.0


#: Name -> resistance to ground of each phase during the fault, data of the data center, and power of the IT equipment
CASES = {
    "voltage dip to 77 %": ((90.0,) * 3, qt.DataCenter(it=IT, cooling=COOLING), 1.0),
    "voltage dip to 35 %": ((10.0,) * 3, qt.DataCenter(it=IT, cooling=COOLING), 1.0),
    "one phase to ground": ((1.0, None, None), qt.DataCenter(it=IT, cooling=COOLING), 1.0),
    "droop, wash-outs, leads": ((40.0,) * 3, qt.DataCenter(it=IT, cooling=RICH, fit=0.3, fcooling=0.6), 1.0),
    "pulses of the IT load": ((None,) * 3, qt.DataCenter(it=IT, cooling=COOLING), pulses),
    "diode bridge, dip to 35 %": ((10.0,) * 3, qt.DataCenter(it=IT, cooling=BRIDGE), 1.0),
    "diode bridge, one phase to ground": ((1.0, None, None), qt.DataCenter(it=IT, cooling=BRIDGE), 1.0),
    "diode bridge, small capacitors": ((40.0,) * 3, qt.DataCenter(it=IT, cooling=SMALL, fit=0.4, fcooling=0.5), 1.0),
}


def solved(slopes, span, x, sizes, events):
    """Solve differential equations up to the first of the events. ``sizes`` tells what is large for each state."""
    return solve_ivp(slopes, span, x, method="DOP853", rtol=1e-10, atol=1e-10 * sizes, dense_output=True, events=events,
                     max_step=1e-3)


class Part:
    """One load after the block diagram of PERC1, in per unit of its rating. The logic works in continuous time."""

    def __init__(self, data, share, order):
        self.d, self.share, self.order = data, share, order if callable(order) else lambda t: order
        self.on, self.mode, self.since = 1.0, "on", None  # connected share, state of the logic, begin of its timer
        self.rating, self.factor = share / data.lfm, getattr(data, "qpratio", 0.0)

    def connected(self, t):
        d = self.d
        if self.mode == "ramp":
            return 1 - d.fcease + d.frecon * d.fcease * min((t - self.since) / d.tramp_s, 1.0)
        return self.on

    def wanted(self, t, level, df, size, wash, lag):
        """Current behind the limits, and what drives the wash-outs and the lead-lag blocks."""
        d = self.d
        beyond = min(df - d.dbfl_pu, 0) + max(df - d.dbfh_pu, 0)
        p = d.lfm * self.order(t) + d.kdroop * beyond + d.kvp / d.tvp_s * (size - wash[0])
        q = d.lfm * self.order(t) * d.qpratio + d.kvq / d.tvq_s * (size - wash[1])
        led = [x if not slow else fast / slow * x + (1 - fast / slow) * y for x, fast, slow, y in (
            (p, d.tap_s, d.tbp_s, lag[0]), (q, d.taq_s, d.tbq_s, lag[1]))]
        ip = np.clip(led[0] * (level / self.v0) ** d.np / level, d.ipmin_pu, d.ipmax_pu)
        iq = np.clip(led[1] * (level / self.v0) ** d.nq / level, d.iqmin_pu, d.iqmax_pu)
        return self.connected(t) * complex(ip, -iq), p, q


class Drives(Part):
    """Drives with six ideal diodes. The states are the currents of the phases and the DC voltage.

    They are in per unit of the peak values of a phase.
    """

    up, down = frozenset(), frozenset()  # phases whose diode to plus or from minus conducts
    motors, still = None, None  # power of the motors, and the states when it was found

    def minus(self, x, v):
        """Potential on the negative side of the DC link, at which the currents add up to zero."""
        on = [*self.up, *self.down]
        return (sum(v[k] for k in on) - len(self.up) * x[3]) / len(on)

    def slopes(self, t, x, v):
        d, out, dc = self.d, np.zeros(4), x[3] / TOP
        if self.up:
            low = self.minus(x, v)
            for k in self.up | self.down:
                out[k] = W / d.reactor_pu * (v[k] - d.resistance_pu * x[k] - low - (x[3] if k in self.up else 0.0))
        power = self.motors * self.order(t) * self.connected(t)
        given = min(power / max(dc, 1e-9), d.ipmax_pu * min(dc / 0.1, 1.0))  # current of the inverters
        out[3] = (sum(x[k] for k in self.up) - 1.5 / TOP * given) * TOP ** 2 / (3 * d.storage_s)
        return out

    def margins(self, x, v, stops=True):
        """What is positive until a diode changes, with its phase and the change."""
        if not self.up:
            return [(x[3] - max(v) + min(v), 0, "start")]
        low = self.minus(x, v)
        found = [(x[k] + NONE, k, "stop") for k in self.up] + [(NONE - x[k], k, "stop") for k in self.down]
        for k in {0, 1, 2} - self.up - self.down:
            found += [(low + x[3] - v[k], k, "up"), (v[k] - low, k, "down")]
        return found if stops else [each for each in found if each[2] != "stop"]

    def turn(self, x, v):
        """Change the diode whose instant has come, and those that have to follow at once."""
        margin, k, change = min(self.margins(x, v))
        while True:
            if change == "start":
                self.up, self.down = {int(np.argmax(v))}, {int(np.argmin(v))}
            elif change == "stop":
                self.up, self.down, x[k] = self.up - {k}, self.down - {k}, 0.0
                if not (self.up and self.down):
                    self.up, self.down, x[:3] = set(), set(), 0.0
            else:
                setattr(self, change, getattr(self, change) | {k})
            margin, k, change = min(self.margins(x, v, stops=False), default=(0.0, 0, ""))
            if margin >= 0:
                return

    def piece(self, slopes, beside, t, end, x, sizes, events=()):
        """Solve equations with this bridge until a diode changes, an event happens or the end comes.

        The last four states are those of the bridge, and ``beside`` tells the voltages before its reactors.
        """
        def change(t, x):
            return min(self.margins(x[-4:], beside(t, x)))[0]

        change.terminal, change.direction = True, -1
        found = solved(slopes, (t, end), x, sizes, [*events, change])
        if len(found.t_events[-1]):
            self.turn(found.y[-4:, -1], beside(found.t[-1], found.y[:, -1]))
        return found

    def alone(self, size):
        """Find the power of the motors and the power factor for the load factor at sines of this size."""
        def wave(t, x=None):
            return size * (turn(1j * W * t) * AXES.conj()).real

        def slopes(t, x):  # first the energies at the terminals
            v = size * turn(1j * W * t) * AXES.conj()
            return np.concatenate((v.real @ x[2:5, None] / 1.5, v.imag @ x[2:5, None] / 1.5,
                                   self.slopes(t, x[2:], v.real)))

        if self.still is None:
            self.motors, self.still = self.d.lfm, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.97 * TOP * size])
        x, cycle = self.still, 2 * pi / W
        for k in range(60):
            t, before, x[:2] = -cycle, x.copy(), 0.0
            while t < -1e-13:
                found = self.piece(slopes, wave, t, 0.0, x, np.ones(6))
                t, x = found.t[-1], found.y[:, -1]
            p, self.factor, self.still = x[0] / cycle, x[1] / x[0], x
            self.motors += self.d.lfm - p
            if max(abs(x[2:] - before[2:]).max(), abs(p - self.d.lfm)) < 1e-9:
                return


class Plant:
    """Grid, transformer, filter capacitors, phase-locked loop and both loads in SI units and as space vectors."""

    def __init__(self, ohms, model, order):
        self.model, self.ohms = model, ohms
        kind = Drives if isinstance(model.cooling, qt.VFD) else Part
        self.parts = [Part(model.it, model.fit, order), kind(model.cooling, model.fcooling, 1.0)]
        self.drives = self.parts[1] if kind is Drives else None
        self.electronic = self.parts[:1] if self.drives else self.parts
        self.va = POWER * (sum(part.rating for part in self.parts) + 1 - model.fit - model.fcooling)
        self.volts, self.amps, self.ohm = sqrt(2 / 3) * LOW_V, sqrt(2 / 3) * self.va / LOW_V, LOW_V ** 2 / self.va
        self.leak = model.xxf_pu * self.ohm / W
        self.kp, self.ki = sqrt(2) * 2 * pi * model.pll_hz, (2 * pi * model.pll_hz) ** 2
        self.start()

    def start(self):
        """Voltages, currents and the tap of the transformer in steady state, from a rated voltage at the bus."""
        model, x, share = self.model, self.model.xxf_pu, POWER / self.va
        steps = 1 + 0.00625 * np.arange(-16, 17)
        q = 0.0
        for _ in range(4 if self.drives else 1):  # the reactive power of a diode bridge depends on its voltage
            for _ in range(60):  # reactive power at the bus with which both loads get what they want
                i = complex(share, q).conjugate()
                taps = steps[np.argmin(abs(abs((1 - 1j * x * i) * steps) - 1))]
                end, through = (1 - 1j * x * i) * taps, i / taps
                self.useful = share - 0.002 * abs(end) ** 2  # without the losses
                wanted = sum(part.share * part.factor for part in self.parts) * self.useful
                q += wanted - (end * through.conjugate()).imag
            if self.drives:
                self.drives.alone(abs(end))
        ratings = sum(part.rating for part in self.electronic) * self.useful
        self.c, self.damping = model.capacitor_pu * ratings / self.ohm / W, model.damping_pu / ratings * self.ohm
        self.quick = model.current_loop_s * W / model.filter_x_pu * ratings / self.ohm  # rectifiers for quick changes
        self.filter = (self.quick + 1 / (self.damping + 1 / (1j * W * self.c))) * self.ohm
        self.tap, self.v0 = taps, abs(end)
        self.ratio = LOW_V / BUS_V * taps * turn(-1j * pi / 6)
        self.leak *= taps ** 2
        self.rest = ((1 - model.fit - model.fcooling) * self.useful / self.v0 ** 2 + 0.002) / self.ohm
        for part in self.parts:
            part.v0 = self.v0
        bus, low = sqrt(2 / 3) * BUS_V, end * self.volts * turn(-1j * pi / 6)  # as space vectors at t = 0
        taken = i * sqrt(2 / 3) * self.va / BUS_V
        self.grid = bus + (GRID_R + 1j * W * GRID_L) * (taken + bus / BESIDE_R)  # behind the impedance of the grid
        angle = np.angle(low)
        state = [*((taken + bus / BESIDE_R) * AXES.conj()).real, *self.split(through * self.amps * turn(-1j * pi / 6)),
                 *self.split(low / (1 + 1j * W * self.c * self.damping)), angle, 0.0, self.v0, 0.0]
        for part in self.electronic:
            i = part.wanted(0.0, self.v0, 0.0, self.v0, (self.v0,) * 2, (part.d.lfm, part.d.lfm * part.d.qpratio))[0]
            state += [self.v0, 0.0, 0.0, self.v0, self.v0, part.d.lfm, part.d.lfm * part.d.qpratio, *self.split(i) * 2]
        self.first = np.array(state + [0.0, 0.0, 0.0, 0.97 * TOP * self.v0] * bool(self.drives))
        if self.drives:  # the harmonics have to build up before the run begins
            t, self.drives.up, self.drives.down = -CYCLES * 2 * pi / W, set(), set()
            while t < -1e-13:
                found = self.piece(t, 0.0, self.first)
                t, self.first = found.t[-1], found.y[:, -1].copy()
            self.begun = self.drives.up, self.drives.down

    def piece(self, t, end, x, events=()):
        """Solve the equations until an event happens, a diode changes or the end comes."""
        if self.drives:
            return self.drives.piece(self.slopes, self.beside, t, end, x, self.sizes, events)
        return solved(self.slopes, (t, end), x, self.sizes, events)

    def beside(self, t, x):
        """Voltages of the phases at the loads in per unit."""
        return (self.read(t, x)[4] * AXES.conj()).real / self.volts

    @staticmethod
    def split(x):
        return x.real, x.imag

    def read(self, t, x):
        """Everything that follows from the states at once."""
        through, held = complex(*x[3:5]), complex(*x[5:7])
        frame = turn(1j * x[7])
        currents = [complex(*x[FIRST + 11 * k + 9:FIRST + 11 * k + 11]) for k in range(len(self.electronic))]
        drawn = sum(part.rating * self.useful * i for part, i in zip(self.electronic, currents)) * self.amps
        known = complex(*x[9:11])
        drawn -= self.filter * known * min(self.model.dc_pu / abs(known), 1.0) * self.amps
        if self.drives:  # their current in the frame of the loop, like the others
            currents.append(2 / 3 * complex(x[-4:-1] @ AXES) / frame)
            drawn += self.drives.rating * self.useful * self.amps * currents[-1]
        low = (through + held / self.damping - drawn * frame) / (1 / self.damping + self.rest + self.quick)
        side = through * self.ratio.conjugate()  # current on the side of the bus
        g = np.array([1 / BESIDE_R + (1 / ohm if ohm and BEGIN <= t < END else 0.0) for ohm in self.ohms])
        bus = (x[:3] - (side * AXES.conj()).real) / g
        return through, held, frame, currents, low, side, bus

    def slopes(self, t, x):
        through, held, frame, currents, low, side, bus = self.read(t, x)
        grid = (self.grid * turn(1j * W * t) * AXES.conj()).real
        v = low / frame / self.volts
        speed = self.kp * v.imag + x[8]
        out = np.empty_like(x)
        out[:3] = (grid - bus - GRID_R * x[:3]) / GRID_L
        out[3:5] = self.split((2 / 3 * (bus @ AXES) * self.ratio - low) / self.leak)
        out[5:7] = self.split((low - held) / self.damping / self.c)
        out[7:9] = W + speed, 0.0 if abs(x[8]) >= sqrt(self.ki) and x[8] * v.imag > 0 else self.ki * v.imag
        out[9:11] = self.split((v - complex(*x[9:11])) / (self.model.current_loop_s / 2))
        size, lets = abs(v), np.clip(x[9] / 0.1, 0, 1)  # share of the current at a very low voltage
        if self.drives:
            out[-4:] = self.drives.slopes(t, x[-4:], (low * AXES.conj()).real / self.volts)
        for k, part in enumerate(self.electronic):
            own, d = x[FIRST + 11 * k:FIRST + 11 * k + 11], part.d
            wave, sent = complex(*own[:2]), complex(*own[7:9])
            wanted, p, q = part.wanted(t, max(wave.real, 0.01), own[2], size, own[3:5], own[5:7])
            out[FIRST + 11 * k:FIRST + 11 * k + 11] = (
                *self.split((v - wave) / d.tv_s), ((speed / W if size >= 0.7 else 0.0) - own[2]) / d.tf_s,
                (size - own[3]) / d.tvp_s, (size - own[4]) / d.tvq_s, (p - own[5]) / d.tbp_s if d.tbp_s else 0.0,
                (q - own[6]) / d.tbq_s if d.tbq_s else 0.0, *self.split((wanted - sent) / d.tt_s),
                *self.split((lets * sent - currents[k]) / self.model.current_loop_s))
        return out

    def outputs(self, t, x):
        through, held, frame, currents, low, side, bus = self.read(t, x)
        powers = [1.5 * self.amps * part.rating * self.useful * low / frame * i.conjugate()
                  for part, i in zip(self.parts, currents)]
        speed = W + self.kp * (low / frame).imag / self.volts + x[8]
        return [(side * AXES.conj()).real[0], (low * AXES.conj()).real[1], speed / 2 / pi, *(
            value for power, part in zip(powers, self.parts) for value in (
                power.real, power.imag, part.connected(t))), x[-1] / TOP if self.drives else 0.0]

    def solve(self, times):
        """The outputs at these times."""
        out, x, t, stops = np.empty((len(times), 10)), self.first, 0.0, [BEGIN, END, 0.06, times[-1]]
        for part in self.parts:
            part.on, part.mode, part.since = 1.0, "on", None
        if self.drives:
            self.drives.up, self.drives.down = self.begun

        def level(k):
            """What the logic of a load looks at."""
            return (lambda t, x: x[-1] / TOP) if self.parts[k] is self.drives else lambda t, x: x[FIRST + 11 * k]
        while t < times[-1] - 1e-12:
            events, after = [], []
            until = min(stop for stop in stops if stop > t + 1e-12)
            for k, part in enumerate(self.parts):
                d = part.d
                if part.mode == "ramp":
                    until = min(until, part.since + d.tramp_s) if part.since + d.tramp_s > t + 1e-12 else until
                if part.mode in ("on", "ramp"):
                    edges = [(d.vcease_pu, -1, "low", k)]
                elif part.mode.startswith("low"):
                    until, edges = min(until, part.low + d.tcease_s), [(d.vcease_pu, 1, "fine", k)]
                elif part.mode == "ceased":
                    edges = [(d.vrecon_pu, 1, "back", k)]
                else:
                    until, edges = min(until, part.since + d.trecon_s), [(d.vrecon_pu, -1, "still", k)]
                for limit, direction, *say in edges:
                    event = lambda t, x, k=k, limit=limit: level(k)(t, x) - limit
                    event.terminal, event.direction = True, direction
                    events.append(event)
                    after.append(say)
            found = self.piece(t, until, x, events)
            here = (times >= t - 1e-12) & (times <= found.t[-1] + (1e-12 if found.t[-1] == times[-1] else -1e-12))
            for row in np.flatnonzero(here):
                out[row] = self.outputs(times[row], found.sol(times[row]))
            t, x = found.t[-1], found.y[:, -1]
            for hits, say in zip(found.t_events, after):
                if len(hits):
                    self.decide(*say, t)
            for part in self.parts:
                self.expire(part, t)
        return out

    def decide(self, what, k, t):
        part = self.parts[k]
        if what == "low":
            part.low, part.mode, part.held = t, "low " + part.mode, part.connected
            if part.mode == "low ramp":
                raise ValueError("no case has a second dip during a ramp")
        elif what == "fine":
            part.mode = part.mode[4:]
        elif what == "back":
            part.since, part.mode = t, "waits"
        else:
            part.mode = "ceased"

    @staticmethod
    def expire(part, t):
        d = part.d
        if part.mode == "low on" and t >= part.low + d.tcease_s - 1e-12:
            part.mode, part.on = "ceased", 1 - d.fcease
        elif part.mode == "waits" and t >= part.since + d.trecon_s - 1e-12:
            part.mode, part.since = "ramp", t
        elif part.mode == "ramp" and t >= part.since + d.tramp_s - 1e-12:
            part.mode, part.on = "on", 1 - d.fcease + d.frecon * d.fcease

    @property
    def sizes(self):
        """What is large and small among the states."""
        own = [1.0] * 11
        return np.array([sqrt(2 / 3) * self.va / BUS_V] * 3 + [self.amps] * 2 + [self.volts] * 2
                        + [1.0, 100.0, 1.0, 1.0] + own * len(self.electronic) + [1.0] * 4 * bool(self.drives))


class Published:
    """The logic of PERC1 as the pseudo-code on PowerWorld's page gives it, for one step after the other."""

    def __init__(self, data):
        self.d, self.mode, self.active, self.timer, self.start, self.on = data, "monitor", None, 0.0, 0.0, 1.0

    def step(self, t, v):
        d, back = self.d, 1 - self.d.fcease + self.d.frecon * self.d.fcease
        over = lambda since, seconds: t - since >= seconds - 1e-9
        if not d.fcease:
            return 1.0
        if self.mode == "ramp" and self.active != "delay":
            if over(self.start, d.tramp_s):
                self.on, self.mode = back, "monitor"
            else:
                self.on = 1 - d.fcease + d.frecon * d.fcease * (t - self.start) / d.tramp_s
        if self.mode != "ceased":
            if self.active != "delay":
                if v >= d.vcease_pu:
                    self.active = None
                elif self.active != "cease":
                    self.timer, self.active = t, "cease"
            if self.active == "cease" and over(self.timer, d.tcease_s):
                self.timer, self.active = t, "delay"
            if self.active == "delay" and over(self.timer, d.tdelay_s):
                self.active, self.mode, self.on = None, "ceased", 1 - d.fcease
            return self.on
        if v < d.vrecon_pu:
            self.active = None
        elif self.active != "recon":
            self.timer, self.active = t, "recon"
        if self.active == "recon" and over(self.timer, d.trecon_s):
            self.active = None
            if d.tramp_s:
                self.mode, self.start = "ramp", t
            else:
                self.mode, self.on = "monitor", back
        return self.on


class Phasors(Plant):
    """The same plant with phasors, as programs for grid studies calculate it, in per unit.

    The network follows at once, the rectifiers are currents in phase with the voltage, and the logic looks at the
    voltage every quarter of a millisecond.
    """

    STEP = 0.25e-3

    def solve(self, times, begin, end):
        ohm, shares = BUS_V ** 2 / self.va, [part.rating * self.useful for part in self.parts]
        grid, source = ohm / (GRID_R + 1j * W * GRID_L), self.grid / (sqrt(2 / 3) * BUS_V)
        logic, on = [Published(part.d) for part in self.parts], [1.0] * len(self.parts)
        level = [self.v0] * len(self.parts)
        sent = [self.asks(part, self.v0) for part in self.parts]
        out, h = np.empty((len(times), 4)), self.STEP

        def network(t, sent):
            """Voltage at the rectifiers for these currents."""
            beside = ohm / BESIDE_R + (ohm / self.ohms[0] if begin <= t < end else 0.0)
            z = self.tap ** 2 * (1j * self.model.xxf_pu + 1 / (grid + beside))
            z, open_v = np.array([z, self.tap * source * grid / (grid + beside)]) / (1 + z * self.rest * self.ohm)
            i = sum(a * b for a, b in zip(shares, sent))
            ahead = np.arcsin((z * i).imag / abs(open_v))
            return abs(open_v) * np.cos(ahead) - (z * i).real

        def slopes(t, level, sent):
            v = network(t, sent)
            return ([(v - x) / part.d.tv_s for x, part in zip(level, self.parts)],
                    [(share * self.asks(part, x) - y) / part.d.tt_s
                     for x, y, share, part in zip(level, sent, on, self.parts)])

        k = 0
        for n in range(round(times[-1] / h) + 1):
            t = n * h
            on = [each.step(t, x) for each, x in zip(logic, level)]
            while k < len(times) and times[k] <= t + 1e-9:
                v = network(t, sent)
                active = v * sum(a * b.real for a, b in zip(shares, sent)) + self.rest * self.ohm * v ** 2
                out[k] = v * LOW_V, self.va * active, *on
                k += 1
            inside, (first, second) = t + 1e-9, slopes(t + 1e-9, level, sent)  # Heun's method
            moved = [x + h * a for x, a in zip(level, first)], [y + h * b for y, b in zip(sent, second)]
            third, fourth = slopes(inside + h - 2e-9, *moved)
            level = [x + h / 2 * (a + b) for x, a, b in zip(level, first, third)]
            sent = [y + h / 2 * (a + b) for y, a, b in zip(sent, second, fourth)]
        return out

    @staticmethod
    def asks(part, level):
        """Current that a load asks for at this measured voltage."""
        d = part.d
        ip = np.clip(d.lfm * (level / part.v0) ** d.np / level, d.ipmin_pu, d.ipmax_pu)
        return complex(ip, -np.clip(d.lfm * d.qpratio * (level / part.v0) ** d.nq / level, d.iqmin_pu, d.iqmax_pu))


def simulate(ohms, model, order, dt, end, begin=BEGIN, clear=END, behind=None):
    """The same plant with qtransient. ``behind`` is the voltage behind the impedance of the grid, if it is known."""
    net, faults = qt.Circuit("campus"), []
    behind = behind or Plant(ohms, model, order).grid
    for k, phase in enumerate(PHASES):
        peak, angle = abs(behind), np.degrees(np.angle(behind))
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(peak, 60, angle + 90 - 120 * k),
                               r_series=GRID_R)
        net.add_inductor(f"L{phase}", f"grid {phase}", phase, GRID_L)
        net.add_resistor(f"R{phase}", phase, "0", BESIDE_R)
        if ohms[k]:
            net.add_switch(f"fault {phase}", phase, "0", on_ohm=ohms[k], closed=False)
            faults += [qt.SwitchEvent(begin, f"fault {phase}", True), qt.SwitchEvent(clear, f"fault {phase}", False)]
    net.add_data_center("DC", list(PHASES), p_w=POWER, rated_v=BUS_V, frequency_hz=60, model=model, it_load=order)
    return qt.simulate(net, dt, end, start="steady", events=faults)


QUANTITIES = (("current from the bus", "A"), ("voltage at the loads", "V"), ("frequency of the loop", "Hz"),
              ("power of the IT load", "W"), ("IT load connected", "pu"), ("power of the cooling", "W"),
              ("reactive power of the cooling", "var"), ("cooling connected", "pu"),
              ("DC voltage of the cooling", "pu"))


def quantities(model):
    """Only a diode bridge has a DC voltage."""
    return QUANTITIES if isinstance(model.cooling, qt.VFD) else QUANTITIES[:-1]


def rows(steps=STEPS, end=0.4):
    """Largest errors at samples 1 ms apart, for every case and time step."""
    out, times = [], np.arange(1, round(end / 1e-3) + 1) * 1e-3 + 0.5e-3
    times = times[times < end - 1e-9]
    for name, (ohms, model, order) in CASES.items():
        plant = Plant(ohms, model, order)
        exact = plant.solve(np.append(times, end))[:-1][:, [0, 1, 2, 3, 5, 6, 7, 8, 9]]
        for dt in steps:
            run = simulate(ohms, model, order, dt, end, behind=plant.grid)
            at, s = np.rint(times / dt).astype(int), run.signals
            own = np.column_stack([run.i("DC.a"), run.v("DC.low.b"), s["DC.hz"], s["DC.it.p"], s["DC.it.on"],
                                   *(s[f"DC.cooling.{each}"] for each in ("p", "q", "on", "v"))])[at]
            for k, (quantity, unit) in enumerate(quantities(model)):
                worst, peak = abs(own[:, k] - exact[:, k]).max(), abs(exact[:, k]).max()
                out.append(dict(case=name, reference="differential equations", quantity=quantity, unit=unit, dt_s=dt,
                                max_error=float(worst), peak=float(peak)))
    return out


def random_rows(runs=2000):
    """Both logics for the same random data and voltages, which a program for grid studies would see every 1/240 s."""
    rng, h, worst, changes = np.random.default_rng(1), 1 / 240, 0.0, 0
    seconds = lambda most: [0.0, rng.integers(1, 40) * h, rng.uniform(0, most)][rng.integers(3)]
    for _ in range(runs):
        low, v, aim, left = rng.uniform(0.3, 0.95), 1.0, 1.0, 0
        data = qt.PERC1(vcease_pu=low, vrecon_pu=rng.uniform(low, 1), tcease_s=seconds(0.1), tdelay_s=seconds(0.05),
                        trecon_s=seconds(0.2), tramp_s=seconds(0.5), fcease=rng.choice([1, 0.6, 0.9]),
                        frecon=rng.choice([1, 0.5, 0, 1.2]))
        ours, published, before = Connection(data), Published(data), 1.0
        for k in range(600):
            if not left:
                left, aim = rng.integers(1, 60), 1.0 if rng.random() < 0.55 else rng.uniform(0, 1.3)
            left, v = left - 1, v + (aim - v) * (1 - exp(-h / 0.02))
            ours.follow(k * h, v, v, 60.0)
            on = published.step(k * h, v)
            worst, changes, before = max(worst, abs(on - ours.share)), changes + (on != before), on
    return [dict(case=f"{runs} random runs", reference="pseudo-code of PowerWorld", quantity="connected share",
                 unit="pu", dt_s=h, max_error=float(worst), peak=1.0)]


SLOW = qt.DataCenter(it=replace(IT, trecon_s=0.5, tramp_s=1.0), cooling=replace(COOLING, trecon_s=0.8, tramp_s=0.5))


def phasor_rows(dt=50e-6, begin=0.1, clear=0.4, end=2.5, apart=0.1):
    """A long dip with phasors and with waveforms.

    The first ``apart`` seconds after the begin and the end of the dip do not count for voltage and power.
    """
    h, ohms = Phasors.STEP, (25.0,) * 3
    times = np.arange(1, round(end / h)) * h
    exact, run = Phasors(ohms, SLOW, 1.0).solve(times, begin, clear), simulate(ohms, SLOW, 1.0, dt, end, begin, clear)
    at, s = np.rint(times / dt).astype(int), run.signals
    ours = np.column_stack([s["DC.v"], s["DC.p"], s["DC.it.on"], s["DC.cooling.on"]])[at]
    calm = np.all([(times < change) | (times > change + apart) for change in (begin, clear)], axis=0)
    found = [(quantity, unit, abs(ours[calm, k] - exact[calm, k]).max(), exact[:, k].max()) for k, (quantity, unit) in
             enumerate((("voltage at the loads", "V"), ("power of both loads", "W")))]
    ceases, returns = ([times[np.argmax(change(np.diff(each[:, 2])))] for each in (ours, exact)] for change in (
        lambda x: x < -0.5, lambda x: x > 0))
    found += [("IT load ceases", "s", abs(np.subtract(*ceases)), ceases[1]),
              ("IT load begins to return", "s", abs(np.subtract(*returns)), returns[1])]
    return [dict(case="dip of 0.3 s", reference="phasor model", quantity=quantity, unit=unit, dt_s=dt,
                 max_error=float(error), peak=float(peak)) for quantity, unit, error, peak in found]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = rows() + random_rows() + phasor_rows()
    with (args.out / "data_center.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:26s} {r['quantity']:30s} dt {r['dt_s'] * 1e6:4.0f} us  error {r['max_error']:9.3g} of "
              f"{r['peak']:.4g} {r['unit']}")
    print(f"Saved {args.out / 'data_center.csv'}")


if __name__ == "__main__":
    main()
