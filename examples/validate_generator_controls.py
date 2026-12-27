"""Check saturation, exciters, governors and stabilizers against differential equations.

Run python examples/validate_generator_controls.py --out benchmark-run from the checkout. A
generator feeds a strong grid through a resistance and a reactance, and the voltage of the grid
sags. The reference describes the machine in the usual form of GENROU and GENSAL, by the voltages
behind its transient and subtransient reactances, and adds the flux linkages of the stator and the
line. The controls are their block diagrams. SciPy solves all of it with a tolerance of 1e-10,
without a fixed time step, and stops wherever a state reaches or leaves a limit. It shares no code
with the package. docs/generator_controls.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from math import cos, hypot, inf, log, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import qtransient as qt
from validate_grid_following import straight

STEPS = (100e-6, 50e-6, 20e-6)
GRID = 100e-6  # results are compared at instants that all steps share
W = 2 * pi * 60.0
PHASES = "abc"
MARGIN = 1e-10  # a state passes its limit by this much before it counts

#: Steam turbine: the machine of the two-area system in the book of Kundur, example 12.6. The saturation is our choice.
STEAM = dict(rated_va=900e6, rated_v=20e3, xd_pu=1.8, xq_pu=1.7, xd1_pu=0.3, xq1_pu=0.55, xd2_pu=0.25, xq2_pu=0.25,
             xl_pu=0.2, ra_pu=0.0025, td10_s=8.0, tq10_s=0.4, td20_s=0.03, tq20_s=0.05, inertia_s=3.0, s10=0.1, s12=0.4)
#: Hydro turbine with salient poles. Our choice of usual values
HYDRO = dict(rated_va=100e6, rated_v=13.8e3, xd_pu=1.05, xq_pu=0.7, xd1_pu=0.32, xd2_pu=0.24, xq2_pu=0.24, xl_pu=0.14,
             ra_pu=0.003, td10_s=6.0, td20_s=0.05, tq20_s=0.06, inertia_s=3.2, damping_pu=1.0, s10=0.15, s12=0.5)


# ------------------------------------------------------------- block diagrams of the controls
# Each function gets the control, its input and its states. It returns the slopes of the states, and a list with a
# state, its limits and its slope without them for every state that a limit stops.
def lead_lag(u, x, lead, lag):
    return (x + lead / lag * (u - x), (u - x) / lag) if lag else (u, 0.0)


def follows(u, x, seconds):
    return (u - x) / seconds if seconds else 0.0


def knee(c):
    """Voltage at which the saturation of an exciter begins, and its steepness."""
    share = sqrt(c.se1 * c.e1_pu / (c.se2 * c.e2_pu))
    start = c.e2_pu - (c.e1_pu - c.e2_pu) / (share - 1)
    return start, c.se2 * c.e2_pu / (c.e2_pu - start) ** 2


def bent(c, e):
    start, steep = knee(c)
    return steep * max(e - start, 0.0) ** 2


def sexs(c, error, volts, ifd, x, held):
    measured, lead, efd = x
    y, slope = lead_lag(error(measured, c.tr_s), lead, c.ta_tb * c.tb_s, c.tb_s)
    drive = (c.k * y - efd) / c.te_s
    return [follows(volts, measured, c.tr_s), slope, drive], [(2, c.emin_pu, c.emax_pu, drive)]


def exst1(c, error, volts, ifd, x, held):
    measured, lead, output, slow = x
    u = min(max(error(measured, c.tr_s) - c.kf * (output - slow) / c.tf_s, c.vimin_pu), c.vimax_pu)
    y, slope = lead_lag(u, lead, c.tc_s, c.tb_s)
    return [follows(volts, measured, c.tr_s), slope, (c.ka * y - output) / c.ta_s, (output - slow) / c.tf_s], []


def rotating(c, error, volts, ifd, x, held):
    measured, lead, regulator, efd, slow = x
    size = volts if type(c) is qt.ESDC2A else 1.0
    y, slope = lead_lag(error(measured, c.tr_s) - c.kf * (efd - slow) / c.tf_s, lead, c.tc_s, c.tb_s)
    low, high = c.vrmin_pu * size, c.vrmax_pu * size
    output = high if held > 0 else low if held < 0 else regulator
    drive, grows = (c.ka * y - output) / c.ta_s, (output - c.ke * efd - bent(c, efd)) / c.te_s
    return ([follows(volts, measured, c.tr_s), slope, drive, grows, (efd - slow) / c.tf_s],
            [(2, low, high, drive), (3, c.emin_pu, inf, grows)])


def alternator(c, error, volts, ifd, x, held):
    measured, lead, regulator, e, slow = x
    load = c.ke * e + bent(c, e) + c.kd * ifd
    y, slope = lead_lag(error(measured, c.tr_s) - c.kf * (load - slow) / c.tf_s, lead, c.tc_s, c.tb_s)
    drive = (c.ka * y - regulator) / c.ta_s
    grows = (min(max(regulator, c.vrmin_pu), c.vrmax_pu) - load) / c.te_s
    return ([follows(volts, measured, c.tr_s), slope, drive, grows, (load - slow) / c.tf_s],
            [(2, c.vamin_pu, c.vamax_pu, drive), (3, 0.0, inf, grows)])


def rectifier(load):
    """Voltage of a diode rectifier that carries this load, over its voltage without one (IEEE Std 421.5)."""
    parts = ((0.0, lambda i: 1.0), (0.433, lambda i: 1 - 0.577 * i), (0.75, lambda i: sqrt(0.75 - i * i)),
             (1.0, lambda i: 1.732 * (1 - i)))
    return next((part(load) for end, part in parts if load <= end), 0.0)


def field(c, volts, ifd, x):
    """Field voltage that an exciter gives."""
    if isinstance(c, qt.SEXS):
        return x[2] * (volts if c.bus_fed else 1.0)
    if isinstance(c, qt.EXST1):
        return min(max(x[2], c.vrmin_pu * volts - c.kc * ifd), c.vrmax_pu * volts - c.kc * ifd)
    return x[3] * rectifier(c.kc * ifd / max(x[3], 1e-9)) if isinstance(c, qt.ESAC1A) else x[3]


def excited(c, volts, efd):
    """States of an exciter in steady state, and the voltage error."""
    if isinstance(c, qt.SEXS):
        output = efd / (volts if c.bus_fed else 1.0)
        return [volts, output / c.k, output], output / c.k
    if isinstance(c, qt.EXST1):
        return [volts, efd / c.ka, efd, efd], efd / c.ka
    e, load = efd, 0.0
    if isinstance(c, qt.ESAC1A):
        for _ in range(200):  # the voltage of the alternator whose rectifier gives efd
            e = efd / rectifier(c.kc * efd / e)
        load = c.kd * efd
    load += c.ke * e + bent(c, e)
    return [volts, load / c.ka, load, e, load if isinstance(c, qt.ESAC1A) else e], load / c.ka


def tgov1(c, wanted, faster, x):
    valve, slow = x
    drive = (wanted - faster / c.r_pu - valve) / c.t1_s
    return [drive, (valve - slow) / c.t3_s], [(0, c.vmin_pu, c.vmax_pu, drive)]


def gast(c, wanted, faster, x):
    valve, turbine, exhaust = x
    drive = (min(wanted - faster / c.r_pu, c.at_pu + c.kt * (c.at_pu - exhaust)) - valve) / c.t1_s
    return [drive, (valve - turbine) / c.t2_s, (turbine - exhaust) / c.t3_s], [(0, c.vmin_pu, c.vmax_pu, drive)]


def hygov(c, wanted, faster, x):
    error, desired, gate, flow = x
    slope = (c.r_pu * (wanted / c.at + c.qnl_pu) - faster - c.r_pu * desired - error) / c.tf_s
    drive = min(max((error / c.tr_s + slope) / c.r_temp_pu, -c.velm_pu), c.velm_pu)
    return ([slope, drive, (desired - gate) / c.tg_s, (1 - (flow / gate) ** 2) / c.tw_s],
            [(1, c.gmin_pu, c.gmax_pu, drive)])


def ieeeg1(c, wanted, faster, x):
    valve, slow, *stages = x
    y, slope = lead_lag(c.k * faster, slow, c.t2_s, c.t1_s)
    drive = min(max((wanted - y - valve) / c.t3_s, c.uc_pu), c.uo_pu)
    flows = [valve, *stages]
    return ([drive, slope, *((flows[k] - flows[k + 1]) / t for k, t in enumerate((c.t4_s, c.t5_s, c.t6_s, c.t7_s)))],
            [(0, c.pmin_pu, c.pmax_pu, drive)])


def power(c, faster, x):
    """Power that a turbine gives."""
    if isinstance(c, qt.TGOV1):
        return x[1] + c.t2_s / c.t3_s * (x[0] - x[1]) - c.dt_pu * faster
    if isinstance(c, qt.GAST):
        return x[1] - c.dt_pu * faster
    if isinstance(c, qt.HYGOV):
        return c.at * (x[3] / x[2]) ** 2 * (x[3] - c.qnl_pu) - c.dt_pu * x[2] * faster
    return c.k1 * x[2] + c.k3 * x[3] + c.k5 * x[4] + c.k7 * x[5]


def turning(c, pm):
    """States of a governor and its turbine in steady state at rated speed. The reference is the power."""
    if isinstance(c, qt.HYGOV):
        gate = pm / c.at + c.qnl_pu
        return [0.0, gate, gate, gate], pm
    if isinstance(c, qt.IEEEG1):
        valve = pm / (c.k1 + c.k3 + c.k5 + c.k7)
        return [valve, 0.0, valve, valve, valve, valve], valve
    return [pm] * (2 if isinstance(c, qt.TGOV1) else 3), pm


def ieeest(c, u, x):
    """Two sections of second order, two lead-lag blocks and a washout. Return the slopes and the signal."""
    one, two, three, four, first, second, slow = x
    bend = (u - one - c.a1 * two) / c.a2
    y = one + c.a5 * two + c.a6 * bend
    more = (y - three - c.a3 * four) / c.a4
    a, da = lead_lag(three, first, c.t1_s, c.t2_s)
    b, db = lead_lag(a, second, c.t3_s, c.t4_s)
    signal = c.ks * c.t5_s / c.t6_s * (b - slow)
    return [two, bend, four, more, da, db, (b - slow) / c.t6_s], min(max(signal, c.lsmin_pu), c.lsmax_pu)


BLOCKS = {qt.SEXS: sexs, qt.EXST1: exst1, qt.ESDC1A: rotating, qt.ESDC2A: rotating, qt.ESAC1A: alternator,
          qt.TGOV1: tgov1, qt.GAST: gast, qt.HYGOV: hygov, qt.IEEEG1: ieeeg1}


# ----------------------------------------------------------------------------------- the generator
class Plant:
    """A generator with its controls that delivers p + jq at the voltage v, in per unit, to a grid behind r + jx.

    ``sag`` is the voltage of the grid as a share of the one at the start, as a function of time.
    """

    def __init__(self, data, saturation, sag, end, p=0.8, q=0.2, v=1.0, r=0.02, x=0.3, **controls):
        self.data, self.saturation, self.sag, self.end, self.r, self.x = data, saturation, sag, end, r, x
        self.exciter, self.governor, self.stabilizer = (
            controls.get(kind) for kind in ("exciter", "governor", "stabilizer"))
        self.p, self.q, self.v, self.controls = p, q, v, controls
        if saturation in ("GENROE", "GENSAE"):
            steep = log(data["s12"] / data["s10"]) / log(1.2)
            self.bend = lambda u: data["s10"] * u ** steep
        else:
            share = sqrt(data["s10"] / (1.2 * data["s12"]))
            start = 1.2 - 0.2 / (1 - share)
            steep = 1.2 * data["s12"] / (1.2 - start) ** 2
            self.bend = lambda u: steep * max(u - start, 0.0) ** 2 / u
        self.start = self.steady()
        self.stops = {}

    # ------------------------------------------------------------------------- the same for the package
    def circuit(self):
        data, volts = self.data, self.data["rated_v"] * sqrt(2 / 3)
        ohm = data["rated_v"] ** 2 / data["rated_va"]
        net = qt.Circuit("generator")
        for k, phase in enumerate(PHASES):
            turn = self.angle - 2 * pi / 3 * k
            wave = lambda t, turn=turn: volts * self.grid * self.sag(t) * sin(W * t + turn)
            wave.before_start = qt.sine(volts * self.grid, 60, np.degrees(turn))
            net.add_voltage_source(f"E{phase}", f"e{phase}", "0", wave, r_series=self.r * ohm)
            net.add_inductor(f"L{phase}", f"e{phase}", phase, self.x * ohm / W)
        return net.add_synchronous_generator(
            "G", list(PHASES), frequency_hz=60, poles=2, **data, saturation=self.saturation, **self.controls,
            p_w=self.p * data["rated_va"], v_pu=self.v)

    def run(self, dt, end=None, **options):
        return qt.simulate(self.circuit(), dt, end or self.end, start="steady", **options)

    # ------------------------------------------------------------------------------------- the reference
    def steady(self):
        """States at the start. The voltage at the terminals has the angle zero, and ``angle`` is that of the grid."""
        d, i = self.data, complex(self.p, -self.q) / self.v
        grid = self.v - complex(self.r, self.x) * i
        self.grid, self.angle = abs(grid), np.angle(grid)
        behind = self.v + complex(d["ra_pu"], d["xd2_pu"]) * i
        both = 0.0 if self.saturation == "GENSAL" else self.bend(abs(behind))
        share = (d["xq_pu"] - d["xl_pu"]) / (d["xd_pu"] - d["xl_pu"])
        xq = d["xq2_pu"] + (d["xq_pu"] - d["xq2_pu"]) / (1 + share * both)
        delta = np.angle(self.v + complex(d["ra_pu"], xq) * i)
        turned, inside = i * np.exp(-1j * delta), behind * np.exp(-1j * delta)
        i_d, i_q, psi_d, psi_q = -turned.imag, turned.real, inside.real, -inside.imag
        e_q = psi_d + (d["xd1_pu"] - d["xd2_pu"]) * i_d
        rotor = [e_q, e_q - (d["xd1_pu"] - d["xl_pu"]) * i_d]
        if "xq1_pu" in d:
            e_d = psi_q - (d["xq1_pu"] - d["xq2_pu"]) * i_q
            rotor += [e_d, e_d + (d["xq1_pu"] - d["xl_pu"]) * i_q]
        else:
            rotor += [psi_q]
        efd = (e_q * (1 + self.bend(e_q)) + (d["xd_pu"] - d["xd1_pu"]) * i_d if self.saturation == "GENSAL"
               else psi_d * (1 + both) + (d["xd_pu"] - d["xd2_pu"]) * i_d)
        pm = self.p + d["ra_pu"] * abs(i) ** 2
        linked = psi_d - (d["xd2_pu"] + self.x) * i_d, -psi_q - (d["xq2_pu"] + self.x) * i_q
        states = [*linked, delta, 1.0, *rotor]
        self.places = {"rotor": slice(4, len(states))}

        def place(name, values):
            self.places[name] = slice(len(states), len(states) + len(values))
            states.extend(values)

        self.efd, self.pm = efd, pm
        if self.exciter:
            own, error = excited(self.exciter, self.v, efd)
            self.aim = self.v + error
            place("exciter", own)
        if self.governor:
            own, self.wanted = turning(self.governor, pm)
            place("governor", own)
        if self.stabilizer:
            level = self.hears(0.0, self.v, self.p, pm)
            place("stabilizer", [level, 0.0, level, 0.0, level, level, level])
        return np.array(states)

    def hears(self, faster, volts, p, pm):
        return {"speed": faster, "voltage": volts, "power": p, "accelerating power": pm - p}[self.stabilizer.signal]

    def slopes(self, t, y):
        """Derivatives of all states, what the package reports, and the states with a limit."""
        d, (linked_d, linked_q, delta, speed) = self.data, y[:4]
        rotor = y[self.places["rotor"]]
        xl, xd, x1, x2 = (d[key] for key in ("xl_pu", "xd_pu", "xd1_pu", "xd2_pu"))
        psi_d = ((x2 - xl) * rotor[0] + (x1 - x2) * rotor[1]) / (x1 - xl)
        if len(rotor) == 4:
            xq1 = d["xq1_pu"]
            psi_q = ((x2 - xl) * rotor[2] + (xq1 - x2) * rotor[3]) / (xq1 - xl)
        else:
            psi_q = rotor[2]
        i_d, i_q = (psi_d - linked_d) / (x2 + self.x), (-psi_q - linked_q) / (x2 + self.x)
        saturated = self.bend(rotor[0]) * rotor[0] if self.saturation == "GENSAL" else 0.0
        both = 0.0 if self.saturation == "GENSAL" else self.bend(hypot(psi_d, psi_q))
        damper = rotor[0] - rotor[1] - (x1 - xl) * i_d
        ifd = (rotor[0] + (xd - x1) * i_d + (x1 - x2) * (xd - x1) / (x1 - xl) ** 2 * damper
               + saturated + both * psi_d)
        share = (d["xq_pu"] - xl) / (xd - xl)
        if len(rotor) == 4:
            other = rotor[2] - rotor[3] + (xq1 - xl) * i_q
            q_slopes = [(-rotor[2] + (d["xq_pu"] - xq1) * i_q - share * both * psi_q
                         - (xq1 - x2) * (d["xq_pu"] - xq1) / (xq1 - xl) ** 2 * other) / d["tq10_s"],
                        other / d["tq20_s"]]
            psi_q_slope = ((x2 - xl) * q_slopes[0] + (xq1 - x2) * q_slopes[1]) / (xq1 - xl)
        else:
            q_slopes = [(-psi_q + (d["xq_pu"] - x2) * i_q - share * both * psi_q) / d["tq20_s"]]
            psi_q_slope = q_slopes[0]

        # Flux linkages of the stator and the line, whose voltage is that of the grid
        size, turn = self.grid * self.sag(t), delta - self.angle
        loss = d["ra_pu"] + self.r
        d_slope = W * (size * sin(turn) + loss * i_d + speed * linked_q)
        q_slope = W * (size * cos(turn) + loss * i_q - speed * linked_d)
        volts, x = self.v, y[self.places["exciter"]] if self.exciter else None
        for _ in range(4):  # a field voltage that comes from the terminals acts on them, but very little
            efd = field(self.exciter, volts, ifd, x) if self.exciter else self.efd
            kd_slope = damper / d["td20_s"]
            eq_slope = (efd - ifd) / d["td10_s"]
            psi_d_slope = ((x2 - xl) * eq_slope + (x1 - x2) * kd_slope) / (x1 - xl)
            part = x2 / (x2 + self.x)
            u_d = (psi_d_slope - part * (psi_d_slope - d_slope)) / W - speed * (-psi_q - x2 * i_q) - d["ra_pu"] * i_d
            u_q = ((-psi_q_slope - part * (-psi_q_slope - q_slope)) / W + speed * (psi_d - x2 * i_d)
                   - d["ra_pu"] * i_q)
            volts = hypot(u_d, u_q)

        faster, limits, own = speed - 1, {}, []
        pm = power(self.governor, faster, y[self.places["governor"]]) if self.governor else self.pm
        torque = (psi_d - x2 * i_d) * i_q + (psi_q + x2 * i_q) * i_d
        accelerated = (pm / speed - d.get("damping_pu", 0.0) * faster - torque) / (2 * d["inertia_s"])
        more = 0.0
        if self.stabilizer:
            heard = self.hears(faster, volts, u_d * i_d + u_q * i_q, pm)
            signal_slopes, more = ieeest(self.stabilizer, heard, y[self.places["stabilizer"]])
        if self.exciter:
            error = lambda measured, seconds: self.aim + more - (measured if seconds else volts)
            slopes, limited = BLOCKS[type(self.exciter)](self.exciter, error, volts, ifd, x,
                                                         self.stops.get(("exciter", 2), 0))
            limits["exciter"] = limited
            own += slopes
        if self.governor:
            slopes, limits["governor"] = BLOCKS[type(self.governor)](self.governor, self.wanted, faster,
                                                                     y[self.places["governor"]])
            own += slopes
        if self.stabilizer:
            own += signal_slopes
        slopes = [d_slope, q_slope, W * faster, accelerated, eq_slope, kd_slope, *q_slopes, *own]
        found = {}
        for name, limited in limits.items():
            for k, low, high, drive in limited:
                found[name, k] = self.places[name].start + k, low, high, drive
                if self.stops.get((name, k)):
                    slopes[self.places[name].start + k] = 0.0
        amps = self.data["rated_va"] / self.data["rated_v"] * sqrt(2 / 3)
        shown = {"amps": amps * (complex(i_q, -i_d) * np.exp(1j * (W * t + delta - pi / 2))).real,
                 "volts": volts * d["rated_v"], "speed": 3600 * speed, "efd": efd, "ifd": ifd,
                 "power": pm * d["rated_va"]}
        return slopes, shown, found

    def watch(self, t, y):
        """Set which limits hold from now on. Return functions that fall to zero when this ends."""
        self.stops = {}
        found, events = self.slopes(t, y)[2], []
        for name, (k, low, high, drive) in found.items():
            side = 1 if y[k] >= high else -1 if y[k] <= low else 0
            if side:
                y[k] = high if side > 0 else low
                self.stops[name] = side
                if side * self.slopes(t, y)[2][name][3] <= 0:
                    self.stops[name] = side = 0
            if side:
                events.append(lambda t, y, name=name, side=side: side * self.slopes(t, y)[2][name][3] + MARGIN)
            else:
                events += [lambda t, y, name=name, k=k: self.slopes(t, y)[2][name][2] - y[k] + MARGIN,
                           lambda t, y, name=name, k=k: y[k] - self.slopes(t, y)[2][name][1] + MARGIN]
        for event in events:
            event.terminal, event.direction = True, -1
        return events

    def solve(self, times, tolerance=1e-10):
        """What the package reports, at these times."""
        kinks = sorted({0.0, times[-1], *(t for t in self.sag.times if t <= times[-1])})
        y, rows = self.start.copy(), []
        for begin, end in zip(kinks, kinks[1:]):
            t = begin
            while t < end:
                events = self.watch(t, y)
                s = solve_ivp(lambda t, y: self.slopes(t, y)[0], (t, end), y, method="DOP853", rtol=tolerance,
                              atol=tolerance, dense_output=True, events=events, max_step=2e-3)
                rows += [self.slopes(time, s.sol(time))[1] for time in times[(times > t) & (times <= s.t[-1])]]
                t, y = s.t[-1], s.y[:, -1].copy()
                for name, side in self.stops.items():  # a limit that moves takes its state along
                    k, low, high, _ = self.slopes(t, y)[2][name]
                    y[k] = high if side > 0 else low if side < 0 else y[k]
        return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def found(run, times):
    """What the package gives at these times, like Plant.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    names = dict(volts="v", speed="rpm", efd="efd", ifd="ifd", power="pm")
    return {"amps": run.i("G.a")[k], **{key: run.signals[f"G.{name}"][k] for key, name in names.items()}}


# ----------------------------------------------------------------------------------------- the cases
SAG = straight((0, 1), (0.05, 1), (0.055, 0.35), (0.2, 0.35), (0.205, 1))
SWELL = straight((0, 1), (0.05, 1), (0.055, 0.5), (0.15, 0.5), (0.155, 1.2), (0.4, 1.2), (0.405, 1))
DAMPER = dict(a1=0.061, a2=0.0017, a3=0.03, a4=0.0004, a5=0.05, a6=0.001, t1_s=0.2, t2_s=0.03, t3_s=0.1, t4_s=0.03,
              t5_s=5.0, t6_s=5.0)
CASES = {
    "GENROU, EXST1, IEEEG1, IEEEST": Plant(
        STEAM, "GENROU", SAG, 1.0,
        exciter=qt.EXST1(ka=100, ta_s=0.02, tb_s=1.0, tc_s=0.3, vrmin_pu=-4, vrmax_pu=5, kc=0.05, kf=0.01, tf_s=0.5,
                         vimin_pu=-0.2, vimax_pu=0.2, tr_s=0.02),
        governor=qt.IEEEG1(k=25, t1_s=0.1, t2_s=0.02, t3_s=0.1, uo_pu=0.6, uc_pu=-0.6, pmax_pu=0.83, t4_s=0.1, k1=0.3,
                           t5_s=0.5, k3=0.3, t6_s=0.2, k5=0.2, t7_s=0.3, k7=0.2),
        stabilizer=qt.IEEEST("speed", **DAMPER, ks=10.0)),
    "GENROE, ESAC1A, TGOV1, IEEEST": Plant(
        STEAM, "GENROE", SAG, 1.0,
        exciter=qt.ESAC1A(ka=200, ta_s=0.02, tb_s=0.5, tc_s=0.1, vamin_pu=-7, vamax_pu=7, te_s=0.2, vrmax_pu=6.5,
                          tr_s=0.01),
        governor=qt.TGOV1(t1_s=0.1, t2_s=0.3, t3_s=1.0, vmax_pu=0.85),
        stabilizer=qt.IEEEST("accelerating power", **DAMPER, ks=0.5, lsmax_pu=0.1, lsmin_pu=-0.1)),
    "GENSAL, ESDC2A, HYGOV": Plant(
        HYDRO, "GENSAL", SWELL, 1.0, p=0.85,
        exciter=qt.ESDC2A(ka=200, ta_s=0.02, tb_s=0.2, tc_s=0.1, te_s=0.3, kf=0.05, tf_s=0.7, vrmax_pu=4.0,
                          vrmin_pu=-2.0, tr_s=0.01),
        governor=qt.HYGOV(tr_s=1.0, tf_s=0.05, tg_s=0.1, r_temp_pu=0.2, tw_s=0.8, gmax_pu=0.8, velm_pu=0.15)),
    "GENSAE, ESDC1A, GAST": Plant(
        HYDRO, "GENSAE", SAG, 1.0, p=0.95,
        exciter=qt.ESDC1A(ka=100, ta_s=0.05, ke=0.2, te_s=0.4, vrmin_pu=-2.0, vrmax_pu=2.5),
        governor=qt.GAST(t1_s=0.1, t2_s=0.1, t3_s=0.5, kt=2.0, vmax_pu=1.02)),
    "GENROU, SEXS fed by the bus, IEEEST": Plant(
        STEAM, "GENROU", SAG, 1.0, p=0.6, exciter=qt.SEXS(k=150, tb_s=5, te_s=0.03, emin_pu=0, emax_pu=4, bus_fed=True),
        stabilizer=qt.IEEEST("power", **DAMPER, ks=-0.3, lsmax_pu=0.1, lsmin_pu=-0.1)),
}
QUANTITIES = {"amps": ("phase current", "A"), "volts": ("voltage", "V"), "speed": ("speed", "rpm"),
              "efd": ("field voltage", "per unit"), "ifd": ("field current", "per unit"),
              "power": ("turbine power", "W")}


def shown(case):
    """The quantities that change in this case."""
    return {key: value for key, value in QUANTITIES.items() if key != "power" or case.governor}


def rows(steps=STEPS):
    """Largest errors of the package against the differential equations."""
    out = []
    for name, case in CASES.items():
        times = GRID * np.arange(1, round(case.end / GRID) + 1)
        exact = case.solve(times)
        for dt in steps:
            ours = found(case.run(dt), times)
            out += [dict(case=name, reference="differential equations", quantity=quantity, unit=unit, dt_s=dt,
                         max_error=float(np.abs(ours[key] - exact[key]).max()), peak=float(np.abs(exact[key]).max()),
                         swing=float(np.ptp(exact[key]))) for key, (quantity, unit) in shown(case).items()]
    return out


def study():
    """All rows. Raise an error if a result does not approach the differential equations."""
    table = rows()
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in table):
        first, *_, last = (r for r in table if (r["case"], r["quantity"]) == key)
        if last["max_error"] > first["max_error"] / (first["dt_s"] / last["dt_s"]):
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = study()
    with (args.out / "generator_controls.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:36s} {r['quantity']:14s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g}, swing {r['swing']:9.4g} {r['unit']}")
    print(f"Saved {args.out / 'generator_controls.csv'}")


if __name__ == "__main__":
    main()
