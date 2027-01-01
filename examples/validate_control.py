"""Check events, controls and diodes against exact solutions and ngspice.

Run python examples/validate_control.py --out benchmark-run from the checkout.
Pass --ngspice PATH if the console executable is outside PATH. Without ngspice
the rectifier is left out. docs/control.md explains the eight cases.
"""
from __future__ import annotations

import argparse
import csv
from math import atan2, hypot, pi, radians, sin
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

import closed_loop_converter as converter
import fault_clearing as fault
from validate_inverter import exact_delta
import qtransient as qt
from qtransient.inverter import three_phase_inverter
from qtransient.switching import simulate_switched

STEPS = (40e-6, 20e-6, 10e-6, 5e-6)
CONVERTER_STEPS = (1e-6, 0.5e-6, 0.25e-6)
RECOVERY_STEPS = (4e-6, 2e-6, 1e-6)
CONSOLE = "ngspice_con" if sys.platform == "win32" else "ngspice"


def row(case, reference, quantity, unit, run, error, peak):
    return dict(case=case, reference=reference, quantity=quantity, unit=unit,
                dt_s=float(run.t[1] - run.t[0]), max_error=float(error), peak=float(peak),
                changes=len(run.events), solves=run.solver["solves"],
                factorizations=run.solver["factorizations"])


# ------------------------------------------------ known switching times, both exact
def fault_case(dt):
    """The 48 V feeder of examples/fault_clearing.py and the same run with backward Euler."""
    circuit, events = fault.feeder()
    run = qt.simulate(circuit, dt, fault.END, events=events)
    volts = fault.continuous(run.t)[1]
    old = simulate_switched(circuit, dt, fault.END, events, align_events=True)
    first_order = np.abs(old.v("out") - fault.continuous(old.t)[1]).max()
    return [row("fault", "matrix exponential", "load voltage", "V", run,
                np.abs(run.v("out") - volts).max(), np.abs(volts).max()) | dict(backward_euler=first_order)]


def inverter_case(dt):
    """The PWM inverter with a delta load and the same run with backward Euler."""
    circuit, gates = three_phase_inverter()
    run = qt.simulate(circuit, dt, 0.04, events=gates)
    old = simulate_switched(circuit, dt, 0.04, gates, align_events=True)
    windings = ("Lab", "Lbc", "Lca")
    error = [np.abs(np.column_stack([r.i(name) for name in windings]) - exact_delta(r.t)).max()
             for r in (run, old)]
    return [row("inverter", "closed form", "winding current", "A", run, error[0],
                np.abs(exact_delta(run.t)).max()) | dict(backward_euler=float(error[1]))]


# ------------------------------------------------------------ a diode, closed form
RECT_V, RECT_HZ, RECT_OHM, RECT_H, RECT_ON = 100.0, 60.0, 10.0, 30e-3, 1e-3


def rectifier_current(t):
    """Current of a half-wave rectifier with a series R-L load, and its first turn-off.

    The diode conducts from the zero crossing of the source until its current is
    zero again. The current is that of an R-L circuit switched on at that zero
    crossing. It ends before the next positive half wave, so all periods are equal.
    """
    r, w = RECT_OHM + RECT_ON, 2 * pi * RECT_HZ
    z, angle, tau = hypot(r, w * RECT_H), atan2(w * RECT_H, r), RECT_H / r

    def on(s):
        return RECT_V / z * (np.sin(w * s - angle) + sin(angle) * np.exp(-s / tau))

    off = brentq(on, 0.5 / RECT_HZ, 0.99 / RECT_HZ, xtol=1e-16)
    s = np.mod(t, 1 / RECT_HZ)
    return np.where(s < off, on(s), 0.0), off


def half_wave_circuit():
    net = qt.Circuit("half-wave rectifier")
    net.add_voltage_source("V", "s", "0", qt.sine(RECT_V, RECT_HZ))
    net.add_diode("D", "s", "a", on_ohm=RECT_ON, off_ohm=1e9)
    net.add_inductor("L", "a", "b", RECT_H)
    net.add_resistor("R", "b", "0", RECT_OHM)
    return net


def half_wave_case(dt):
    run = qt.simulate(half_wave_circuit(), dt, 0.08)
    amps, _ = rectifier_current(run.t)
    return [row("half wave", "closed form", "load current", "A", run,
                np.abs(run.i("L") - amps).max(), amps.max())]


# ------------------------------------- a relay and a breaker, closed form
FEEDER_V, FEEDER_HZ = 7200 * 2 ** 0.5, 60.0
FEEDER_OHM, FEEDER_H, BREAKER_OHM, FEEDER_LOAD, FEEDER_FAULT = 0.4, 4e-3, 1e-3, 60.0, 0.5
FAULT_AT, PICKUP, BREAKER_TIME = 50.2e-3, 1000.0, 2 / 60


def breaker_circuit():
    net = qt.Circuit("7.2 kV feeder")
    net.add_voltage_source("V", "source", "0", qt.sine(FEEDER_V, FEEDER_HZ), r_series=FEEDER_OHM)
    net.add_inductor("L", "source", "bus", FEEDER_H)
    net.add_switch("breaker", "bus", "feeder", on_ohm=BREAKER_OHM)
    net.add_resistor("load", "feeder", "0", FEEDER_LOAD)
    net.add_switch("fault", "feeder", "0", on_ohm=FEEDER_FAULT, closed=False)
    return net


def overcurrent_relay():
    """Trip two cycles after the current first exceeds the pickup value."""
    seen = []

    def relay(now):
        if not seen and abs(now.i("breaker")) > PICKUP:
            seen.append(now.t)
        if seen and now.t >= seen[0] + BREAKER_TIME:
            now.trip("breaker")

    return relay


def breaker_current(t, trip):
    """Breaker current, and the instant of its first zero after the time ``trip``."""
    w = 2 * pi * FEEDER_HZ

    def response(r, start, initial):
        z, angle, tau = hypot(r, w * FEEDER_H), atan2(w * FEEDER_H, r), FEEDER_H / r
        steady = lambda s: FEEDER_V / z * np.sin(w * s - angle)
        return lambda s: steady(s) + (initial - steady(start)) * np.exp(-(s - start) / tau)

    series = FEEDER_OHM + BREAKER_OHM
    before = response(series + FEEDER_LOAD, 0.0, 0.0)
    parallel = FEEDER_LOAD * FEEDER_FAULT / (FEEDER_LOAD + FEEDER_FAULT)
    during = response(series + parallel, FAULT_AT, before(FAULT_AT))
    grid = np.linspace(trip, trip + 1 / FEEDER_HZ, 200)
    k = int(np.flatnonzero(np.diff(np.sign(during(grid))))[0])
    opens = brentq(during, grid[k], grid[k + 1], xtol=1e-16)
    return np.where(t <= FAULT_AT, before(t), np.where(t <= opens, during(t), 0.0)), opens


def breaker_case(dt):
    run = qt.simulate(breaker_circuit(), dt, 0.12, control=overcurrent_relay(),
                      events=[qt.SwitchEvent(FAULT_AT, "fault", True)])
    amps = run.i("breaker")
    trip = run.t[np.abs(amps) > PICKUP][0] + BREAKER_TIME
    exact, opens = breaker_current(run.t, trip)
    opened = [e.time_s for e in run.events if e.resistor == "breaker"]
    if len(opened) != 1:
        raise ArithmeticError("the breaker should open once")
    return [row("breaker", "closed form", "breaker current", "A", run,
                np.abs(amps - exact).max(), np.abs(exact).max()),
            row("breaker", "closed form", "opening time", "s", run, abs(opened[0] - opens), opens)]


# ----------------------------- a planned opening, matrix exponentials between changes
BUS_V, BUS_HZ = 11.3e3, 60.0
BUS_OHM, BUS_H, BUS_F, BUS_LOAD, BUS_FAULT = 0.05, 1.7e-3, 0.1e-6, 1000.0, 0.01
SHORT_AT, OPEN_AT = 20e-3, 70.0007e-3


def bus_circuit():
    """The 13.8 kV bus of docs/control.md, whose breaker interrupts a fault."""
    net = qt.Circuit("13.8 kV bus")
    net.add_voltage_source("V", "source", "0", qt.sine(BUS_V, BUS_HZ), r_series=BUS_OHM)
    net.add_inductor("L", "source", "bus", BUS_H)
    net.add_capacitor("C", "bus", "0", BUS_F)
    net.add_resistor("load", "bus", "0", BUS_LOAD)
    net.add_switch("breaker", "bus", "feeder", on_ohm=BREAKER_OHM)
    net.add_switch("fault", "feeder", "0", on_ohm=BUS_FAULT, closed=False)
    return net


def bus_events(at_current_zero=True):
    return [qt.SwitchEvent(SHORT_AT, "fault", True),
            qt.SwitchEvent(OPEN_AT, "breaker", False, at_current_zero=at_current_zero)]


def bus_voltage(t, at_current_zero=True):
    """Voltage of the bus, and the instant at which the breaker opens.

    The state is [inductor current, voltage of the bus, source, source a quarter of a cycle later].
    """
    w = 2 * pi * BUS_HZ

    def system(siemens):
        """Eigenvalues and eigenvectors with this conductance at the bus."""
        return np.linalg.eig([[-BUS_OHM / BUS_H, -1 / BUS_H, 1 / BUS_H, 0],
                              [1 / BUS_F, -siemens / BUS_F, 0, 0], [0, 0, 0, w], [0, 0, -w, 0]])

    def go(modes, state, seconds):
        """State after these times, one per row."""
        values, vectors = modes
        return (np.exp(np.multiply.outer(seconds, values)) * np.linalg.solve(vectors, state) @ vectors.T).real

    healthy = system(1 / BUS_LOAD)
    short = system(1 / BUS_LOAD + 1 / (BREAKER_OHM + BUS_FAULT))
    admittance = 1 / BUS_LOAD + 1j * w * BUS_F
    volts = BUS_V / (1 + (BUS_OHM + 1j * w * BUS_H) * admittance)  # phasor in the steady state before the fault
    start = np.array([(volts * admittance).imag, volts.imag, 0.0, BUS_V])
    fault = go(healthy, start, SHORT_AT)
    opens = OPEN_AT
    if at_current_zero:  # the current of the breaker is zero when the voltage of the bus is
        during = lambda s: go(short, fault, s - SHORT_AT)[..., 1]
        grid = np.linspace(OPEN_AT, OPEN_AT + 1 / BUS_HZ, 200)
        k = int(np.flatnonzero(np.diff(np.sign(during(grid))))[0])
        opens = brentq(during, grid[k], grid[k + 1], xtol=1e-16)
    after = go(short, fault, opens - SHORT_AT)
    return np.where(t <= SHORT_AT, go(healthy, start, t)[:, 1], np.where(
        t <= opens, go(short, fault, np.maximum(t - SHORT_AT, 0))[:, 1],
        go(healthy, after, np.maximum(t - opens, 0))[:, 1])), opens


def recovery_case(dt):
    """The voltage that comes back when an event opens the breaker at a current zero."""
    run = qt.simulate(bus_circuit(), dt, 75e-3, start="steady", events=bus_events())
    exact, _ = bus_voltage(run.t)
    return [row("planned opening", "matrix exponential", "recovery voltage", "V", run,
                np.abs(run.v("bus") - exact).max(), np.abs(exact).max())]


# ------------------------- a digital controller, matrix exponentials between changes
class Exact:
    """The converter as a chain of linear circuits, without a time grid.

    The state is [inductor current, output voltage, 1]. The voltage u of the node
    between switch and diode follows from Kirchhoff's current law. Matrix
    exponentials carry the state from change to change, and a root search finds
    the instants at which the diode turns off.
    """

    LEAK = 1e-6  # S, the diode's off_ohm in parallel

    def __init__(self, load):
        self.g = {False: 1 / load, True: 1 / load + 1 / converter.LOAD}
        self.x, self.t = np.array([0.0, 0.0, 1.0]), 0.0
        self.closed = self.second = False
        self.pieces, self.turned_off = [], []

    def matrix(self, on):
        """dx/dt = A x, and the row that gives u from x."""
        gs = 1 / converter.ON_OHM if self.closed else 0.0
        gd = 1 / converter.ON_OHM if on else 0.0
        total = gs + gd + self.LEAK
        u = np.array([-1.0, 0.0, gs * converter.VIN - gd * converter.FORWARD_V]) / total
        a = np.array([u / converter.HENRY, [1 / converter.FARAD, -self.g[self.second] / converter.FARAD, 0],
                      [0, 0, 0]])
        a[0, 1] -= 1 / converter.HENRY
        return a, u

    def excess(self, x, on):
        """Diode voltage above its forward voltage."""
        return -self.matrix(on)[1] @ x - converter.FORWARD_V

    def run_to(self, end):
        """Go on to the next known change. On the way the diode can only turn off."""
        on = bool(self.excess(self.x, False) > 0)
        while end - self.t > 1e-15:
            a, _ = self.matrix(on)
            at = lambda s: expm(a * s) @ self.x
            span = end - self.t
            if on and self.excess(at(span), True) < 0:
                span, on = brentq(lambda s: self.excess(at(s), True), 0.0, span, xtol=1e-18), False
                self.turned_off.append(self.t + span)
            self.pieces.append((self.t, self.t + span, a, self.x))
            self.x, self.t = at(span), self.t + span

    def sample(self, t):
        """Inductor current and output voltage at sorted times."""
        out = np.zeros((len(t), 3))
        for start, stop, a, x in self.pieces:
            inside = slice(*np.searchsorted(t, (start - 1e-13, stop - 1e-13)))
            if inside.stop > inside.start:
                out[inside] = expm((t[inside] - start)[:, None, None] * a) @ x
        out[t > self.t - 1e-13] = self.x
        return out[:, 0], out[:, 1]


def exact_converter(load, end, step):
    """Run the same control law on the exact circuit."""
    exact, law = Exact(load), converter.pulse_law()
    for k in range(round(end / converter.PERIOD)):
        start = k * converter.PERIOD
        _, duty = law(exact.x[1], exact.x[0])
        on = start + (1 - duty) / 2 * converter.PERIOD
        changes = [(on, "closed", True), (on + duty * converter.PERIOD, "closed", False)]
        if start - 1e-13 <= step < start + converter.PERIOD - 1e-13:
            changes.append((step, "second", True))
        for at, name, value in sorted(changes):
            exact.run_to(at)
            setattr(exact, name, value)
        exact.run_to(start + converter.PERIOD)
    return exact


def converter_cases(load, name, end=converter.END, step=converter.STEP + 0.37e-6):
    """Full load, or a light load with intervals of zero inductor current.

    The load step falls between two samples of every grid.
    """
    exact = exact_converter(load, end, step)
    rows = []
    for dt in CONVERTER_STEPS:
        run = converter.simulate(dt, load, end, step)
        amps, volts = exact.sample(run.t)
        rows.append(row(name, "matrix exponential", "inductor current", "A", run,
                        np.abs(run.i("L") - amps).max(), amps.max()))
        rows.append(row(name, "matrix exponential", "output voltage", "V", run,
                        np.abs(run.v("out") - volts).max(), volts.max()))
    return rows


# ------------------------------------------------- six diodes, compared with ngspice
BRIDGE_V, BRIDGE_HZ, BRIDGE_RAMP, BRIDGE_END = 230 * 2 ** 0.5, 50, 5e-3, 0.1
BRIDGE_H, BRIDGE_F, BRIDGE_LOAD, BRIDGE_ON, BRIDGE_OFF = 1e-3, 1e-3, 10.0, 1e-3, 1e6
BRIDGE_TMAX = 0.5e-6


def bridge_circuit():
    """Three-phase diode rectifier. The sources rise within 5 ms, so nothing jumps at t = 0."""
    net = qt.Circuit("three-phase rectifier")
    for phase, angle in zip("abc", (0, -120, 120)):
        source = lambda t, a=radians(angle): (
            BRIDGE_V * min(t / BRIDGE_RAMP, 1) * sin(2 * pi * BRIDGE_HZ * t + a))
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", source)
        net.add_inductor(f"L{phase}", f"s{phase}", phase, BRIDGE_H)
        net.add_diode(f"Du{phase}", phase, "plus", on_ohm=BRIDGE_ON, off_ohm=BRIDGE_OFF)
        net.add_diode(f"Dl{phase}", "minus", phase, on_ohm=BRIDGE_ON, off_ohm=BRIDGE_OFF)
    net.add_capacitor("C", "plus", "minus", BRIDGE_F)
    net.add_resistor("load", "plus", "minus", BRIDGE_LOAD)
    return net


def bridge_deck():
    lines = ["Three-phase diode rectifier"]
    for phase, angle in zip("abc", (0, -120, 120)):
        lines += [f"B{phase} s{phase} 0 V = {BRIDGE_V:.16g}*min(time/{BRIDGE_RAMP:g},1)"
                  f"*sin(2*pi*{BRIDGE_HZ}*time+({radians(angle):.16g}))",
                  f"L{phase} s{phase} {phase} {BRIDGE_H:g} IC=0"]
        for name, x, y in ((f"u{phase}", phase, "plus"), (f"l{phase}", "minus", phase)):
            lines.append(f"B{name} {x} {y} I = V({x},{y}) > 0 ? "
                         f"V({x},{y})*{1 / BRIDGE_ON + 1 / BRIDGE_OFF:.16g} : V({x},{y})*{1 / BRIDGE_OFF:.16g}")
    lines.append(f"""C1 plus minus {BRIDGE_F:g} IC=0
Rload plus minus {BRIDGE_LOAD:g}
.options method=gear maxord=2 reltol=1e-3 abstol=1e-6 vntol=1e-4
.tran 5u {BRIDGE_END:g} 0 {BRIDGE_TMAX:g} uic
.control
set wr_singlescale
set numdgt=16
run
wrdata waves.txt v(plus,minus) i(La) i(Lb) i(Lc)
quit
.endc
.end
""")
    return "\n".join(lines)


def spice_waves(executable, out):
    """Write the deck, run it and return the version and the columns t, dc voltage, line currents."""
    executable = str(Path(executable).resolve())
    banner = subprocess.check_output([executable, "-v"], text=True, errors="replace",
                                     stderr=subprocess.STDOUT, timeout=15)
    match = re.search(r"ngspice-(\d[\d.+]*)", banner, re.I)
    if not match:
        raise RuntimeError("expected the ngspice console executable")
    deck = out / "rectifier.cir"
    deck.write_text(bridge_deck(), encoding="ascii")
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run([executable, "-n", "-b", str(deck.resolve())], cwd=folder,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors="replace", timeout=300)
        path = Path(folder) / "waves.txt"
        if done.returncode or not path.is_file():
            raise RuntimeError(f"ngspice failed\n{done.stdout[-1500:]}")
        data = np.loadtxt(path, ndmin=2)
    # ngspice can stop early and still return success.
    if (data.shape[1] != 5 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0)
            or abs(data[-1, 0] - BRIDGE_END) > 1e-9 or np.diff(data[:, 0]).max() > BRIDGE_TMAX * (1 + 1e-6)):
        raise ArithmeticError(f"ngspice stopped at {data[-1, 0]} s or left a gap")
    return match[1], data.T


def bridge_cases(executable, out):
    version, (when, dc, *lines) = spice_waves(executable, out)
    rows = []
    for dt in STEPS:
        run = qt.simulate(bridge_circuit(), dt, BRIDGE_END)
        volts = np.interp(run.t, when, dc)
        error = max(np.abs(run.i("L" + phase) - np.interp(run.t, when, i)).max()
                    for phase, i in zip("abc", lines))
        rows.append(row("rectifier", f"ngspice {version}", "dc voltage", "V", run,
                        np.abs(run.v("plus") - run.v("minus") - volts).max(), dc.max()))
        rows.append(row("rectifier", f"ngspice {version}", "line current", "A", run, error,
                        max(np.abs(i).max() for i in lines)))
    return rows


def study(executable=None, out=Path("benchmark-run")):
    """Return one row per case, quantity and time step."""
    rows = [r for case in (fault_case, inverter_case, half_wave_case, breaker_case)
            for dt in STEPS for r in case(dt)]
    rows += [r for dt in RECOVERY_STEPS for r in recovery_case(dt)]
    rows += converter_cases(converter.LOAD, "converter")
    rows += converter_cases(24.0, "converter, light load")
    if executable:
        rows += bridge_cases(executable, out)
    check(rows)
    return rows


def check(rows):
    """Stop if an error does not fall about fourfold with half the step."""
    traces = {}
    for r in rows:
        traces.setdefault((r["case"], r["quantity"]), []).append(r)
    for (case, quantity), trace in traces.items():
        first, last = trace[0], trace[-1]
        halvings = np.log2(first["dt_s"] / last["dt_s"])
        if not last["max_error"] <= first["max_error"] / 2 ** (1.75 * halvings):
            raise ArithmeticError(f"{case}, {quantity}: error {first['max_error']:.3g} at "
                                  f"{first['dt_s']:g} s, {last['max_error']:.3g} at {last['dt_s']:g} s")


def write_csv(path, rows):
    fields = [*rows[0]] + [k for k in ("backward_euler",) if k not in rows[0]]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngspice", help="path to the ngspice console executable")
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    exe = shutil.which(args.ngspice or CONSOLE)
    if args.ngspice and not exe:
        parser.error("no executable at the path given with --ngspice")
    args.out.mkdir(exist_ok=True, parents=True)
    rows = study(exe, args.out)
    path = args.out / "control.csv"
    write_csv(path, rows)
    for r in rows:
        old = f"  backward Euler {r['backward_euler']:.3g}" if "backward_euler" in r else ""
        print(f"{r['case']:22s} {r['quantity']:16s} dt {r['dt_s'] * 1e6:5g} µs  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}{old}")
    if not exe:
        print("ngspice was not found, so the rectifier was left out.")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
