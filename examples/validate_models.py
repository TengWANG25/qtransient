"""Check user-defined models against differential equations.

Run python examples/validate_models.py --out benchmark-run from the checkout. An
induction motor, servers that draw constant power and a surge arrester are written
here with the public interface for models. The reference puts network and model into
one system of differential equations, which SciPy solves with a tolerance of 1e-11
and without a fixed time step. It shares no code with the package. It describes the
motor by its currents in a rotating frame, while the model uses flux linkages in a
fixed one. The servers also run as a control that sets a current source, which acts
one step late. The first 50 ms of the motor start run with HHL as well, whose quantum
computer is simulated. Sparse LU is the reference there. docs/models.md explains the
cases. The motor that comes with the package has a script of its own,
validate_motor.py.
"""
from __future__ import annotations

import argparse
import cmath
import csv
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import qtransient as qt
from first_simulation import FARAD, HENRY, LENGTH_KM, OHM, PEAK, SOURCE_HENRY, SOURCE_OHM, pi_section

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
GRID = 100e-6  # results are compared at instants that all steps share
W = 2 * pi * 60
PHASES = "abc"
TURN = np.exp(2j * pi / 3 * np.arange(3))


def smooth(t, seconds):
    """Rise from 0 to 1 without a kink, so that nothing jumps at t = 0."""
    return 1 - exp(-(t / seconds) ** 2)


def solve(slopes, start, pieces, times, scale):
    """States at the given times. Every piece (end, further arguments) begins where the one before ended."""
    out, y, begin = np.zeros((times.size, len(start))), np.array(start, dtype=float), 0.0
    for end, *args in pieces:
        done = solve_ivp(slopes, (begin, end), y, args=args, method="DOP853", dense_output=True,
                         rtol=1e-11, atol=1e-11 * np.array(scale))
        inside = (times > begin) & (times <= end)
        if inside.any():
            out[inside] = done.sol(times[inside]).T
        y, begin = done.y[:, -1], end
    return out


#: The 50 hp motor of examples/motor_start.py in ohms, henries and kg m2. The rotor values refer to the stator.
MOTOR = dict(poles=4, r_s=0.087, r_r=0.228, l_s=(0.302 + 13.08) / W, l_r=(0.302 + 13.08) / W, l_m=13.08 / W,
             inertia=1.662)


def pump(speed):
    """Torque of a pump. It grows with the square of the speed and has 198 N m at 1705 rpm."""
    return 198.0 * (speed / (1705 * pi / 30)) ** 2


class InductionMotor(qt.Model):
    """Squirrel-cage motor with a linear core, in stationary coordinates.

    With the flux linkages and currents of both windings as space vectors

        d(flux_s)/dt = v - r_s i_s
        d(flux_r)/dt = j p w flux_r - r_r i_r
        J dw/dt = 3/2 p Im(conj(flux_s) i_s) - load(w)

    where p is the number of pole pairs and w the speed of the shaft in rad/s.
    """

    terminals = "a", "b", "c"

    def __init__(self, *, poles, r_s, r_r, l_s, l_r, l_m, inertia, load):
        self.pairs, self.inertia, self.load = poles / 2, inertia, load
        self.ohm = np.array([r_s, r_r])
        self.per_henry = np.linalg.inv([[l_s, l_m], [l_m, l_r]])
        self.states = dict(stator_alpha=0.0, rotor_alpha=0.0, stator_beta=0.0, rotor_beta=0.0, speed=0.0)

    def windings(self, x):
        """Flux linkages, currents and torque from the states."""
        flux = x[:2] + 1j * x[2:4]
        amps = self.per_henry @ flux
        return flux, amps, 1.5 * self.pairs * (flux[0].conjugate() * amps[0]).imag

    def currents(self, t, v, x):
        _, amps, _ = self.windings(x)
        return (amps[0] / TURN).real

    def derivatives(self, t, v, x):
        flux, amps, torque = self.windings(x)
        volts = np.array([2 / 3 * (v @ TURN), 1j * self.pairs * x[4] * flux[1]])
        slope = volts - self.ohm * amps
        return [*slope.real, *slope.imag, (torque - self.load(x[4])) / self.inertia]

    def outputs(self, t, v, x):
        return {"torque": self.windings(x)[2], "rpm": x[4] * 30 / pi}


class Motor:
    """The motor starts on a feeder. During the start phase a touches ground."""

    end = 0.3
    volts, ohm, henry, load = 460 * sqrt(2 / 3), 0.02, 0.1 / W, 5.0  # of each phase
    fault, fault_ohm = (150.0456e-3, 202.5321e-3), 0.05  # it ends close to a zero of its current
    quantities = {"amps": ("current of the motor", "A"), "bus": ("voltage at the motor", "V"),
                  "torque": ("torque", "N m"), "speed": ("speed", "rad/s")}

    def circuit(self):
        net = qt.Circuit("motor")
        for phase, angle in zip(PHASES, (0, -120, 120)):
            full = qt.sine(self.volts, 60, angle)
            net.add_voltage_source(f"V{phase}", f"s{phase}", "0", lambda t, full=full: smooth(t, 5e-3) * full(t),
                                   r_series=self.ohm)
            net.add_inductor(f"L{phase}", f"s{phase}", phase, self.henry)
            net.add_resistor(f"R{phase}", phase, "0", self.load)
        net.add_switch("fault", "a", "0", on_ohm=self.fault_ohm, closed=False)
        return net.add_model("M", list(PHASES), InductionMotor(**MOTOR, load=pump))

    def run(self, dt, end=None, **options):
        end = end or self.end
        events = [qt.SwitchEvent(t, "fault", closed) for t, closed in zip(self.fault, (True, False)) if t < end]
        return qt.simulate(self.circuit(), dt, end, events=events, **options)

    def found(self, run):
        return {"amps": np.array([run.i(f"M.{phase}") for phase in PHASES]),
                "bus": np.array([run.v(phase) for phase in PHASES]),
                "torque": run.signals["M.torque"], "speed": run.signals["M.speed"]}

    # The reference. Reactances in ohms at 60 Hz, as in the source of the data.
    reactance = W * np.array([[MOTOR["l_s"], MOTOR["l_m"]], [MOTOR["l_m"], MOTOR["l_r"]]])
    inverse = np.linalg.inv(reactance)
    pairs = MOTOR["poles"] // 2

    def bus(self, y, t, siemens):
        """Voltages at the motor and its currents from the currents of the feeder and of both windings."""
        stator = (complex(y[3], y[4]) * cmath.exp(1j * W * t) * TURN.conjugate()).real
        return (y[:3] - stator) / siemens, stator

    def torque(self, y):
        return 1.5 * self.pairs * self.reactance[0, 1] / W * (complex(y[3], y[4]) * complex(y[5], -y[6])).imag

    def slopes(self, t, y, siemens):
        volts, _ = self.bus(y, t, siemens)
        source = self.volts * smooth(t, 5e-3) * np.sin(W * t + np.array([0, -2, 2]) * pi / 3)
        feeder = (source - self.ohm * y[:3] - volts) / self.henry
        amps = np.array([complex(y[3], y[4]), complex(y[5], y[6])])
        flux = self.reactance @ amps  # times W, in volts
        slip = 1 - self.pairs * y[7] / W
        across = 2 / 3 * (volts @ TURN) * cmath.exp(-1j * W * t)
        windings = W * self.inverse @ (np.array([across, 0]) - np.array([MOTOR["r_s"], MOTOR["r_r"]]) * amps
                                       - 1j * np.array([1, slip]) * flux)
        return [*feeder, windings[0].real, windings[0].imag, windings[1].real, windings[1].imag,
                (self.torque(y) - pump(y[7])) / MOTOR["inertia"]]

    def exact(self, times):
        sound = np.full(3, 1 / self.load)
        faulted = sound + [1 / self.fault_ohm, 0, 0]
        pieces = [(self.fault[0], sound), (self.fault[1], faulted), (max(times[-1], self.fault[1] + 1e-9), sound)]
        states = solve(self.slopes, np.zeros(8), pieces, times, [100.0] * 7 + [10.0])
        shorted = (times > self.fault[0]) & (times <= self.fault[1])
        volts, amps = zip(*(self.bus(y, t, faulted if short else sound)
                            for y, t, short in zip(states, times, shorted)))
        return {"amps": np.array(amps).T, "bus": np.array(volts).T, "speed": states[:, 7],
                "torque": np.array([self.torque(y) for y in states])}


class Servers(qt.Model):
    """Load that draws the same power at any voltage above ``lowest``. Below it is a resistor."""

    def __init__(self, watts, lowest=200.0):
        self.watts, self.lowest = watts, lowest

    def currents(self, t, v, x):
        return self.watts * v / max(v, self.lowest) ** 2


class DataCentre:
    """Servers on a 380 V DC bus. Their power triples at 10 ms, and at 20 ms another branch is shorted for 0.5 ms."""

    end = 40e-3
    volts, ohm, henry, farad = 380.0, 0.05, 50e-6, 5e-3
    powers, step_at = (10e3, 30e3), 10e-3  # W, s
    fault, fault_ohm = (20.0123e-3, 20.5134e-3), 0.1
    quantities = {"bus": ("voltage of the bus", "V"), "amps": ("current of the servers", "A")}

    def circuit(self):
        net = qt.Circuit("DC bus")
        net.add_voltage_source("V", "in", "0", lambda t: self.volts * smooth(t, 2e-3), r_series=self.ohm)
        net.add_inductor("L", "in", "bus", self.henry)
        net.add_capacitor("C", "bus", "0", self.farad)
        return net.add_switch("fault", "bus", "0", on_ohm=self.fault_ohm, closed=False)

    def run(self, dt, end=None, late=False):
        """The model, or with ``late`` a control that sets a current source."""
        net, events = self.circuit(), [qt.SwitchEvent(t, "fault", on) for t, on in zip(self.fault, (True, False))]
        if late:
            net.add_current_source("servers", "bus", "0", 0.0)

            def control(now):
                watts = self.powers[now.t > self.step_at - dt / 2]
                now.source("servers", Servers(watts).currents(now.t, now.v("bus"), None))
        else:
            net.add_model("servers", "bus", Servers(self.powers[0]))

            def control(now):
                if now.step == round(self.step_at / dt):
                    now.set("servers.watts", self.powers[1])
        return qt.simulate(net, dt, end or self.end, control=control, events=events)

    def found(self, run):
        return {"bus": run.v("bus"), "amps": run.i("servers")}

    def slopes(self, t, y, watts, siemens):
        amps, volts = y
        drawn = watts * volts / max(volts, 200.0) ** 2
        return [(self.volts * smooth(t, 2e-3) - self.ohm * amps - volts) / self.henry,
                (amps - drawn - siemens * volts) / self.farad]

    def exact(self, times):
        (low, high), (on, off), short = self.powers, self.fault, 1 / self.fault_ohm
        pieces = (self.step_at, low, 0.0), (on, high, 0.0), (off, high, short), (max(times[-1], off + 1e-9), high, 0.0)
        volts = solve(self.slopes, [0, 0], pieces, times, [100.0, 380.0])[:, 1]
        watts = np.where(times > self.step_at, high, low)  # a sample still shows what was before a change
        return {"bus": volts, "amps": watts * volts / np.maximum(volts, 200.0) ** 2}


class Arrester(qt.Model):
    """Metal-oxide surge arrester. Its state is the energy that it has taken up."""

    states = {"joules": 0.0}

    def __init__(self, volts, amps=1e3, exponent=25):
        self.volts, self.amps, self.exponent = volts, amps, exponent

    def currents(self, t, v, x):
        share = v / self.volts
        return self.amps * share * abs(share) ** (self.exponent - 1)

    def derivatives(self, t, v, x):
        return v * self.currents(t, v, x)


class Line:
    """Phase a of examples/first_simulation.py with an arrester at the open end. The breaker closes at the peak.

    One section stands for the whole line, so that every time step resolves its fastest oscillation.
    """

    end, sections = 20e-3, 1
    closes, contact = 1.0027e-3, 1e-3  # s, ohm
    arrester = 1.8 * PEAK, 1e3, 25
    quantities = {"volts": ("voltage at the open end", "V"), "amps": ("current of the arrester", "A"),
                  "joules": ("energy in the arrester", "J")}
    km = LENGTH_KM / sections

    def source(self, t):
        return PEAK * np.cos(W * (t - self.closes))

    def circuit(self):
        net = qt.Circuit("line with an arrester")
        net.add_voltage_source("V", "source", "0", self.source)
        net.add_switch("breaker", "source", "closed", on_ohm=self.contact, closed=False)
        net.add_resistor("Rs", "closed", "s", SOURCE_OHM - self.contact)
        net.add_inductor("Ls", "s", "a0", SOURCE_HENRY)
        for k in range(self.sections):
            pi_section(net, f"a{k}", f"a{k + 1}", OHM * self.km, HENRY * self.km, FARAD * self.km)
        return net.add_model("A1", f"a{self.sections}", Arrester(*self.arrester))

    def run(self, dt, end=None, **options):
        return qt.simulate(self.circuit(), dt, end or self.end, events=[qt.SwitchEvent(self.closes, "breaker", True)],
                           **options)

    def found(self, run):
        return {"volts": run.v(f"a{self.sections}"), "amps": run.i("A1"), "joules": run.signals["A1.joules"]}

    def taken(self, volts):
        limit, amps, exponent = self.arrester
        return amps * np.sign(volts) * np.abs(volts / limit) ** exponent

    def slopes(self, t, y, closed):
        n = self.sections
        source, volts, amps = y[0], y[1:n + 2], y[n + 2:2 * n + 2]
        shunt = np.full(n + 1, FARAD * self.km)
        shunt[[0, n]] /= 2
        into = np.concatenate(([source], amps)) - np.concatenate((amps, [self.taken(volts[n])]))
        first = (self.source(t) - SOURCE_OHM * source - volts[0]) / SOURCE_HENRY if closed else 0.0
        along = (volts[:-1] - volts[1:] - OHM * self.km * amps) / (HENRY * self.km)
        return np.concatenate(([first], into / shunt, along, [volts[n] * self.taken(volts[n])]))

    def exact(self, times):
        scale = [100.0] + [PEAK] * (self.sections + 1) + [100.0] * self.sections + [1e4]
        pieces = (self.closes, False), (max(times[-1], self.closes + 1e-9), True)
        states = solve(self.slopes, np.zeros(len(scale)), pieces, times, scale)
        volts = states[:, self.sections + 1]
        return {"volts": volts, "amps": self.taken(volts), "joules": states[:, -1]}


CASES = {"motor": (Motor(), {}), "servers": (DataCentre(), {}), "servers, one step late": (DataCentre(), {"late": True}),
         "arrester": (Line(), {})}


def errors(name, reference, case, run, ours, exact, solves):
    """One row for each quantity with the largest error of a run."""
    return [dict(case=name, reference=reference, quantity=quantity, unit=unit, dt_s=float(run.t[1]),
                 max_error=float(np.abs(ours[key] - exact[key]).max()), peak=float(np.abs(exact[key]).max()),
                 solves=solves) for key, (quantity, unit) in case.quantities.items()]


def rows(steps=STEPS, cases=CASES, end=None):
    """Errors of the package against the differential equations."""
    out = []
    for name, (case, options) in cases.items():
        times = GRID * np.arange(1, round((end or case.end) / GRID) + 1)
        exact = case.exact(times)
        for dt in steps:
            run = case.run(dt, end, **options)
            at = np.rint(times / dt).astype(int)
            ours = {key: wave[..., at] for key, wave in case.found(run).items()}
            out += errors(name, "differential equations", case, run, ours, exact, run.solver["solves"])
    return out


def quantum(corrections=(0, 1, 2), dt=50e-6, end=50e-3):
    """Differences between the motor start with HHL and with sparse LU. A correction solves for what is left."""
    case, out = CASES["motor"][0], []
    exact = case.found(case.run(dt, end))
    for count in corrections:
        run = case.run(dt, end, solver=qt.HHLSolver(clock_qubits=8, refine_iters=count))
        name = f"motor, HHL with {count} correction{'s' * (count != 1)}"
        out += errors(name, "sparse LU", case, run, case.found(run), exact, run.solver["quantum_calls"])
    return out


def study():
    """All rows. Raise an error if a model is not second order in the time step."""
    found = rows()
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in found):
        first, _, last = [r for r in found if (r["case"], r["quantity"]) == key][-3:]
        # Second order would divide the error by the square of this ratio. A longer step does not resolve what is fast.
        if "late" not in key[0] and last["max_error"] > first["max_error"] / (first["dt_s"] / last["dt_s"]) ** 1.5:
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    return found + quantum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    found = study()
    with (args.out / "models.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(found[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in found)
    for r in found:
        print(f"{r['case']:30s} {r['quantity']:24s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    print(f"Saved {args.out / 'models.csv'}")


if __name__ == "__main__":
    main()
