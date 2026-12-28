"""Check the three-phase transformer against exact solutions.

Run python examples/validate_transformer.py --out benchmark-run from the
checkout. Each case is an energization followed by a ground fault between two
samples. The exact solution integrates the currents of the six windings with
matrix exponentials. Its equations are written down here from the nameplate and
share no code with the package. docs/transformer.md explains both cases.
"""
from __future__ import annotations

import argparse
import csv
from math import pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

STEPS = (80e-6, 40e-6, 20e-6, 10e-6)
HZ, W = 60.0, 2 * pi * 60.0
ANGLES = np.radians([0.0, -120.0, 120.0])
ONE = np.eye(3)
FORWARD = np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1.0]])  # windings a to b, b to c, c to a
BACKWARD = np.array([[1, 0, -1], [-1, 1, 0], [0, -1, 1.0]])  # windings a to c, b to a, c to b


def windings(rated_va, hv_v, lv_v, reactance, resistance, magnetizing, core_loss):
    """Resistance, inductance and core resistance of one winding per side, and their mutual inductance.

    Give hv_v and lv_v as rated voltages of one winding.
    """
    power = rated_va / 3
    base = np.array([hv_v ** 2, lv_v ** 2]) / power
    self_h = base / magnetizing / W
    mutual_h = (1 / magnetizing - reactance / 2) * hv_v * lv_v / power / W
    return resistance / 2 * base, self_h, mutual_h, 2 * base / core_loss if core_loss else base * np.inf


def periodic(z, count):
    """State of dx/dt = Z x at t = 0 if the first ``count`` entries follow the next two, sin wt and cos wt, for ever."""
    drive = z[:count, count:count + 2] @ [-1j, 1]
    x = np.linalg.solve(1j * W * np.eye(count) - z[:count, :count], drive).real
    return np.concatenate((x, [0.0, 1.0], np.zeros(len(z) - count - 2)))


def piecewise(t, change, before, after, start):
    """Solve dx/dt = Z x with Z = before until the time change and Z = after from then on."""
    def path(z, x, at):
        values, vectors = np.linalg.eig(z)
        return ((vectors * np.linalg.solve(vectors, x)) @ np.exp(np.outer(values, at))).real

    early = t <= change
    x = np.empty((len(start), t.size))
    x[:, early] = path(before, start, t[early])
    x[:, ~early] = path(after, path(before, start, [change])[:, 0], t[~early] - change)
    return x


# ----------------------- wye to delta, breakers close at t = 0, unbalanced load
SOURCE_V, SOURCE_OHM = 230e3 * sqrt(2 / 3), 4.0
STEP_DOWN = dict(rated_va=100e6, hv_v=230e3, lv_v=33e3, frequency_hz=HZ, reactance_pu=0.10,
                 resistance_pu=0.006, magnetizing_pu=0.005, core_loss_pu=0.002)
LOAD_OHM, FAULT_OHM, FAULT_AT, BREAKER_OHM = np.array([12.0, 15.0, 20.0]), 0.5, 33.337e-3, 1e-3


def wye_delta(steady=False):
    """The network and its changes. With ``steady`` the breakers are closed from the beginning."""
    net = qt.Circuit("230 kV to 33 kV")
    events = [qt.SwitchEvent(FAULT_AT, "fault", True)]
    for phase, angle, load in zip("abc", (0, -120, 120), LOAD_OHM):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(SOURCE_V, HZ, angle),
                               r_series=SOURCE_OHM - BREAKER_OHM)
        net.add_switch(f"B{phase}", f"s{phase}", f"h{phase}", on_ohm=BREAKER_OHM, closed=steady)
        if not steady:
            events.append(qt.SwitchEvent(0.0, f"B{phase}", True))
        net.add_resistor(f"R{phase}", f"l{phase}", "0", load)
    net.add_transformer("T1", ("ha", "hb", "hc"), ("la", "lb", "lc"), "YNd1", **STEP_DOWN)
    net.add_switch("fault", "la", "0", on_ohm=FAULT_OHM, closed=False)
    return net, events


def wye_delta_exact(t, steady=False):
    """Fault current, line currents on the high side and voltages on the low side.

    In a YNd1 transformer the high-voltage winding of phase a shares its core with
    the low-voltage winding from a to b.
    """
    r, own, mutual, core = windings(100e6, 230e3 / sqrt(3), 33e3, 0.10, 0.006, 0.005, 0.002)
    divide = 1 / (1 + SOURCE_OHM / core[0])
    store = np.block([[own[0] * ONE, mutual * ONE], [mutual * ONE, own[1] * ONE]])

    def system(fault):
        load = np.diag(1 / LOAD_OHM + [fault / FAULT_OHM, 0, 0]) + FORWARD.T @ FORWARD / core[1]
        volts = -np.linalg.solve(load, FORWARD.T)  # low-side node voltages from the winding currents
        drop = np.block([[(r[0] + divide * SOURCE_OHM) * ONE, 0 * ONE], [0 * ONE, r[1] * ONE - FORWARD @ volts]])
        z = np.zeros((8, 8))
        z[:6, :6] = -np.linalg.solve(store, drop)
        drive = divide * SOURCE_V * np.column_stack([np.cos(ANGLES), np.sin(ANGLES)])
        z[:6, 6:] = np.linalg.solve(store, np.vstack([drive, np.zeros((3, 2))]))
        z[6, 7], z[7, 6] = W, -W  # the last two states are sin wt and cos wt
        return z, volts

    (before, v0), (after, v1) = system(0), system(1)
    x = piecewise(t, FAULT_AT, before, after, periodic(before, 6) if steady else np.r_[np.zeros(6), 0.0, 1.0])
    low = np.where(t <= FAULT_AT, v0 @ x[3:6], v1 @ x[3:6])
    source = SOURCE_V * np.sin(W * t + ANGLES[:, None])
    core_amps = divide * (source - SOURCE_OHM * x[:3]) / core[0]
    high = x[:3] + np.where((t > 0) | steady, core_amps, 0)  # the first sample is taken before the breakers close
    return {"fault current": np.where(t > FAULT_AT, low[0] / FAULT_OHM, 0.0), "line current, high side": high,
            "phase voltage, low side": low}


# --------------------- delta to grounded wye, sources rise smoothly, bolted fault
GRID_V, GRID_OHM, GRID_H, RISE = 13.8e3 * sqrt(2 / 3), 0.05, 1e-3, 2e-3
BOARD_OHM, BOLTED_OHM, BOLTED_AT = 0.15, 1e-3, 33.013e-3


def rising(angle):
    """A sine source that starts from zero without a jump."""
    offset = np.sin(angle)
    return lambda t: GRID_V * (np.sin(W * t + angle) - offset * np.exp(-t / RISE))


def delta_wye(steady=False):
    """The network and its changes. With ``steady`` the sources are sines from the beginning."""
    net = qt.Circuit("13.8 kV to 480 V")
    for phase, angle in zip("abc", ANGLES):
        source = qt.sine(GRID_V, HZ, np.degrees(angle)) if steady else rising(angle)
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", source, r_series=GRID_OHM)
        net.add_inductor(f"L{phase}", f"s{phase}", f"h{phase}", GRID_H)
        net.add_resistor(f"R{phase}", f"l{phase}", "0", BOARD_OHM)
    net.add_transformer("T1", ("ha", "hb", "hc"), ("la", "lb", "lc"), "Dyn1", rated_va=2.5e6, hv_v=13.8e3,
                        lv_v=480, frequency_hz=HZ, reactance_pu=0.0575, resistance_pu=0.006)
    net.add_switch("fault", "la", "0", on_ohm=BOLTED_OHM, closed=False)
    return net, [qt.SwitchEvent(BOLTED_AT, "fault", True)]


def delta_wye_exact(t, steady=False):
    """The same three quantities. In a Dyn1 transformer the low-voltage winding of
    phase a shares its core with the high-voltage winding from a to c."""
    r, own, mutual, _ = windings(2.5e6, 13.8e3, 480 / sqrt(3), 0.0575, 0.006, 0.005, 0)
    ring = BACKWARD @ BACKWARD.T
    store = np.block([[own[0] * ONE + GRID_H * ring, mutual * ONE], [mutual * ONE, own[1] * ONE]])

    def system(fault):
        load = 1 / (1 / BOARD_OHM + np.array([fault / BOLTED_OHM, 0, 0]))
        drop = np.block([[r[0] * ONE + GRID_OHM * ring, 0 * ONE], [0 * ONE, r[1] * ONE + np.diag(load)]])
        z = np.zeros((9, 9))
        z[:6, :6] = -np.linalg.solve(store, drop)
        drive = GRID_V * np.column_stack([np.cos(ANGLES), np.sin(ANGLES), -np.sin(ANGLES)])
        z[:6, 6:] = np.linalg.solve(store, np.vstack([BACKWARD @ drive, np.zeros((3, 3))]))
        z[6, 7], z[7, 6], z[8, 8] = W, -W, -1 / RISE  # sin wt, cos wt and exp(-t / RISE)
        return z, load

    (before, r0), (after, r1) = system(0), system(1)
    x = piecewise(t, BOLTED_AT, before, after, periodic(before, 6) if steady else np.r_[np.zeros(6), 0.0, 1.0, 1.0])
    low = -np.where(t <= BOLTED_AT, r0[:, None], r1[:, None]) * x[3:6]
    return {"fault current": np.where(t > BOLTED_AT, low[0] / BOLTED_OHM, 0.0),
            "line current, high side": BACKWARD.T @ x[:3], "phase voltage, low side": low}


CASES = {"wye to delta, 230/33 kV": (wye_delta, wye_delta_exact),
         "delta to wye, 13.8 kV/480 V": (delta_wye, delta_wye_exact)}


def validate(steps=STEPS):
    """Yield the largest differences for both cases at every time step."""
    for case, (build, exact) in CASES.items():
        for dt in steps:
            net, events = build()
            run = qt.simulate(net, dt, 0.08, events=events)
            ours = {"fault current": run.i("fault"),
                    "line current, high side": np.array([run.i("T1.hv." + p) for p in "abc"]),
                    "phase voltage, low side": np.array([run.v("l" + p) for p in "abc"])}
            for quantity, values in exact(run.t).items():
                yield dict(case=case, quantity=quantity, unit="V" if "voltage" in quantity else "A", dt_s=dt,
                           max_error=float(np.abs(ours[quantity] - values).max()),
                           peak=float(np.abs(values).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks")
    args = parser.parse_args()
    rows = list(validate())
    for first, second in zip(rows, rows[3:]):
        if first["case"] == second["case"] and not 3 < first["max_error"] / second["max_error"] < 5:
            raise ArithmeticError(f"unexpected order of accuracy: {first} {second}")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "transformer.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    for row in rows:
        print(f"{row['case']:28s} {row['quantity']:24s} {row['dt_s'] * 1e6:3.0f} us  "
              f"{row['max_error']:.4g} of {row['peak']:.6g} {row['unit']}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
