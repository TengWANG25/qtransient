"""Check the travelling-wave line against a solution without a time step.

Run python examples/validate_line.py --out benchmark-run from the checkout. A
230 kV line is energized, hit by a ground fault, tripped and reclosed onto the
charge that stayed on it. The reference splits the time axis wherever a wave
front can arrive at an end of the line. Between two fronts all quantities are
smooth, and polynomials of degree 18 solve the equations to about ten digits.
It shares no code with the package. docs/line.md explains the case.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import heapq
from math import pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt

STEPS, GRID = (50e-6, 25e-6, 20e-6, 10e-6, 5e-6), 5e-6  # the reference is sampled every 5 us
HZ, W = 60.0, 2 * pi * 60.0
SOURCE_V, SOURCE_OHM, SOURCE_H, ANGLES = 230e3 * sqrt(2 / 3), 3.8, 0.1, (0.0, -120.0, 120.0)
# A wave needs 0.34 ms (positive sequence) or 0.46 ms (zero sequence) for the 100 km and meets 380 or 750 ohm.
# Both are whole numbers of steps at 20, 10 and 5 us.
KM, OHM, TRAVEL, SURGE = 100.0, (0.05, 0.35), (0.34e-3, 0.46e-3), (380.0, 750.0)
HENRY = [z * tau / KM for z, tau in zip(SURGE, TRAVEL)]
FARAD = [tau / z / KM for z, tau in zip(SURGE, TRAVEL)]
FAULT_OHM, BREAKER_OHM = 1.0, 1e-3
CLOSE, FAULT, TRIP, CLEAR, RECLOSE, END = 0.0, 20.0137e-3, 30e-3, 45e-3, 55.0137e-3, 75e-3


def network(steady=False):
    """The line with its source and breakers, and the changes at known times.

    With ``steady`` the breakers are closed from the beginning.
    """
    net = qt.Circuit("fault, trip and reclosing")
    for phase, angle in zip("abc", ANGLES):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(SOURCE_V, HZ, angle),
                               r_series=SOURCE_OHM - BREAKER_OHM)
        net.add_inductor(f"L{phase}", f"s{phase}", f"x{phase}", SOURCE_H)
        net.add_switch(f"B{phase}", f"x{phase}", f"k{phase}", on_ohm=BREAKER_OHM, closed=steady)
    net.add_line("line", ("ka", "kb", "kc"), ("ma", "mb", "mc"), length_km=KM,
                 r_ohm_per_km=OHM, l_h_per_km=HENRY, c_f_per_km=FARAD)
    net.add_switch("fault", "ma", "0", on_ohm=FAULT_OHM, closed=False)
    changes = [(at, f"B{phase}", True) for at in (CLOSE, RECLOSE)[steady:] for phase in "abc"]
    changes += [(FAULT, "fault", True), (CLEAR, "fault", False)]
    return net, [qt.SwitchEvent(*change) for change in changes]


def relay(now):
    """Trip all three poles at a set time. Each opens at its next current zero."""
    if abs(now.t - TRIP) < now.dt / 2:
        for phase in "abc":
            now.trip(f"B{phase}")


# ---------------------------------------------------------------- the reference
COUNT = 19
SPOTS = -np.cos(np.pi * np.arange(COUNT) / (COUNT - 1))  # Chebyshev points from -1 to 1
SHARE = np.r_[0.5, np.ones(COUNT - 2), 0.5] * (-1.0) ** np.arange(COUNT)
SLOPE = SHARE / SHARE[:, None] / (SPOTS[:, None] - SPOTS + np.eye(COUNT))
SLOPE -= np.diag(SLOPE.sum(axis=1))  # derivative at the points from the values there
MEAN = np.full((3, 3), 1 / 3)
PARTS = np.eye(3) - MEAN, MEAN  # the waves of the positive and of the zero sequence
TINY = 1e-13


def polynomial(values, at):
    """Evaluate at points from -1 to 1 the polynomial that has these values at SPOTS."""
    gap = np.atleast_1d(at)[:, None] - SPOTS
    hit = gap == 0
    basis = SHARE / np.where(hit, 1.0, gap)
    basis /= basis.sum(axis=1, keepdims=True)
    row = hit.any(axis=1)
    basis[row] = hit[row]
    return np.tensordot(basis, values, axes=1)


def before(times, z, h):
    """Voltages, currents into the line and waves w at both ends before t = 0, if the breakers are closed for ever.

    Phasors solve the equations of the source and of the waves. All phases do the same, one after the other.
    """
    late, unit = np.exp(-1j * W * TRAVEL[0]), np.eye(6)
    v, i, w = (unit[k:k + 2] for k in (0, 2, 4))  # rows that pick them at both ends from the unknowns
    j = -late * ((1 + h) / 2 * w[::-1] + (1 - h) / 2 * w)
    rows = np.vstack([v / z + j - i, v / z + h * i - w, [v[0] + (SOURCE_OHM + 1j * W * SOURCE_H) * i[0]], [i[1]]])
    phasors = np.linalg.solve(rows, [0, 0, 0, 0, -1j * SOURCE_V, 0])
    turns = np.exp(1j * (W * np.asarray(times)[:, None] + np.radians(ANGLES)))  # by time and phase
    return np.split((phasors[None, :, None] * turns[:, None]).real, 3, axis=1)


def exact(times, end=END, steady=False):
    """Voltages at both ends and currents into the start at these times, the opening times and the highest voltage.

    The state is the current of each source. At both ends v = Y^-1 (i - j) with the currents i into the
    line and j from the waves that left one travel time earlier.
    """
    z = [zc + KM * r / 4 for zc, r in zip(SURGE, OHM)]
    h = [(zc - KM * r / 4) / (zc + KM * r / 4) for zc, r in zip(SURGE, OHM)]
    admittance = PARTS[0] / z[0] + PARTS[1] / z[1]
    impedance = np.linalg.inv(admittance)
    plan = {CLOSE: "close", FAULT: "fault", TRIP: "trip", CLEAR: "clear", RECLOSE: "close"}
    ahead = list(plan)
    heapq.heapify(ahead)
    closed, tripping, fault = np.zeros(3), np.zeros(3, bool), 0.0
    out = {name: np.zeros((len(times), 3)) for name in ("start", "far end", "current")}
    begun, pieces, opened, highest = [], [], [], 0.0
    t, i0 = 0.0, np.zeros(3)
    if steady:  # the breakers have been closed for ever, and waves are on their way
        *_, w = before((SPOTS - 1) / 2 * max(TRAVEL), z[0], h[0])
        begun.append(-max(TRAVEL))
        pieces.append((-max(TRAVEL), 0.0, [w, 0 * w]))
        v, i, _ = before([0.0], z[0], h[0])
        closed[:], i0 = 1.0, i[0, 0]
        for name, values in zip(out, (v[0, 0], v[0, 1], i0)):
            out[name][times == 0] = values
    while t < end - TINY:
        for at, what in plan.items():
            if abs(at - t) < TINY:
                if what == "close":
                    closed[:], tripping[:] = 1.0, False
                elif what == "trip":
                    tripping[:] = True
                else:
                    fault = float(what == "fault")
        if ahead[0] <= t + TINY:  # whatever happens here sends waves to the other end and to the middle
            while ahead[0] <= t + TINY:
                heapq.heappop(ahead)
            for tau in TRAVEL:
                heapq.heappush(ahead, t + tau)
        stop = min(end, ahead[0])
        spots = t + (SPOTS + 1) / 2 * (stop - t)

        j = np.zeros((2, COUNT, 3))
        for s in (0, 1):
            then = spots - TRAVEL[s]
            k = bisect.bisect(begun, (then[0] + then[-1]) / 2) - 1
            if k >= 0:
                first, last, w = pieces[k]
                w = polynomial(w[s], np.clip(2 * (then - first) / (last - first) - 1, -1, 1))
                for side in (0, 1):
                    j[side] -= (1 + h[s]) / 2 * w[:, 1 - side] + (1 - h[s]) / 2 * w[:, side]

        source = SOURCE_V * np.sin(W * spots[:, None] + np.radians(ANGLES))
        decay = -np.diag(closed) @ (SOURCE_OHM * np.eye(3) + impedance) / SOURCE_H
        matrix = np.kron(SLOPE * 2 / (stop - t), np.eye(3)) - np.kron(np.eye(COUNT), decay)
        drive = ((source + j[0] @ impedance) * closed / SOURCE_H).ravel()
        matrix[:3], drive[:3] = np.eye(3, 3 * COUNT), i0
        i = np.linalg.solve(matrix, drive).reshape(COUNT, 3)

        # A tripped pole opens at the first zero of its current. End this piece there.
        cut, pole = 1.0, None
        for p in np.flatnonzero(tripping):
            after = np.flatnonzero(i[1:, p] * i[0, p] <= 0)
            if after.size:
                low, high = -1.0, SPOTS[after[0] + 1]
                for _ in range(60):
                    middle = (low + high) / 2
                    low, high = (middle, high) if polynomial(i[:, p], middle)[0] * i[0, p] > 0 else (low, middle)
                if high < cut:
                    cut, pole = high, p
        if pole is not None:
            share = (cut + 1) / 2
            shorter = (SPOTS + 1) * share - 1
            i, j = polynomial(i, shorter), np.stack([polynomial(part, shorter) for part in j])
            stop = t + share * (stop - t)

        v = [(i - j[0]) @ impedance, -j[1] @ np.linalg.inv(admittance + np.diag([fault / FAULT_OHM, 0, 0]))]
        into = [i, -v[1] * [fault / FAULT_OHM, 0, 0]]
        w = [np.stack([(v[side] / z[s] + h[s] * into[side]) @ PARTS[s] for side in (0, 1)], axis=1) for s in (0, 1)]
        begun.append(t)
        pieces.append((t, stop, w))
        highest = max(highest, np.abs(v[1]).max())
        inside = np.flatnonzero((times > t + TINY) & (times <= stop + TINY))
        for name, values in zip(out, (*v, i)):
            out[name][inside] = polynomial(values, np.clip(2 * (times[inside] - t) / (stop - t) - 1, -1, 1))
        i0, t = i[-1].copy(), stop
        if pole is not None:
            closed[pole], tripping[pole], i0[pole] = 0.0, False, 0.0
            opened.append(t)
            heapq.heappush(ahead, t)
    return out, opened, highest


def validate(steps=STEPS):
    """Yield one row per time step."""
    reference, opened, highest = exact(GRID * np.arange(round(END / GRID) + 1))
    for dt in steps:
        net, events = network()
        run = qt.simulate(net, dt, END, events=events, control=relay)
        every = round(dt / GRID)
        current, far = reference["current"][::every], reference["far end"][::every]
        our_current = np.array([run.i("line.start." + phase) for phase in "abc"]).T
        our_far = np.array([run.v("m" + phase) for phase in "abc"]).T
        ours = [event.time_s for event in run.events if not event.closed and event.resistor != "fault"]
        yield dict(dt_s=dt, steps_per_crossing=TRAVEL[0] / dt, steps_per_crossing_zero_sequence=TRAVEL[1] / dt,
                   current_error_a=np.abs(our_current - current).max(), current_a=np.abs(current).max(),
                   voltage_rms_error_v=sqrt(np.mean((our_far - far) ** 2)),
                   highest_voltage_v=np.abs(our_far).max(), exact_highest_voltage_v=highest,
                   opening_error_s=max(abs(a - b) for a, b in zip(ours, opened)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks")
    args = parser.parse_args()
    rows = list(validate())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "line.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" for k, v in row.items()})
            print(f"{row['dt_s'] * 1e6:3.0f} us, {row['steps_per_crossing']:.4g} and "
                  f"{row['steps_per_crossing_zero_sequence']:.4g} steps per crossing: current within "
                  f"{row['current_error_a']:.3g} A of {row['current_a']:.5g} A, highest voltage "
                  f"{row['highest_voltage_v'] / 1e3:.5g} kV instead of {row['exact_highest_voltage_v'] / 1e3:.5g} kV, "
                  f"poles open within {row['opening_error_s'] * 1e6:.2g} us")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
