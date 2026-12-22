"""start="pscad": the sample at t = 0 is the mean of two backward Euler half steps from rest."""

import csv
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import line_ladder

import qtransient as qt

R, C, DT = 10.0, 100e-6, 50e-6


def rc(source):
    ckt = qt.Circuit("RC")
    ckt.add_voltage_source("Vs", "src", "0", source)
    ckt.add_resistor("R1", "src", "n1", R)
    ckt.add_capacitor("C1", "n1", "0", C)
    return ckt


def be_half_steps_by_hand(e1, e2):
    """Capacitor voltage and current after two backward Euler half steps from rest, averaged."""
    h = DT / 2
    a = h / (R * C)
    v1 = a * e1 / (1 + a)
    v2 = (v1 + a * e2) / (1 + a)
    i1 = C * v1 / h
    i2 = C * (v2 - v1) / h
    return 0.5 * (v1 + v2), 0.5 * (i1 + i2)


@pytest.mark.parametrize(
    "source, e1, e2",
    [
        (qt.constant(2.0), 2.0, 2.0),  # already on before t = 0
        (qt.sine(2.0, 60.0, phase_deg=90.0), 2.0, 1.0),  # closes at its peak at t = 0
        (qt.step(2.0), 2.0, 1.0),  # switches on at t = 0
        (qt.step(2.0, t_on=-1.0), 2.0, 2.0),  # switched on before t = 0
        (lambda t: 2.0, 2.0, 1.0),  # a plain callable counts as off before t = 0
    ],
)
def test_pscad_start_is_mean_of_two_backward_euler_half_steps(source, e1, e2):
    res = qt.simulate(rc(source), DT, 10 * DT, start="pscad")
    v0, i0 = be_half_steps_by_hand(e1, e2)
    assert res.v("n1")[0] == pytest.approx(v0, rel=1e-12)
    assert res.i("C1")[0] == pytest.approx(i0, rel=1e-12)
    # the step after t = 0 is an ordinary trapezoidal step from that state
    g = 2 * C / DT
    i_hist = -i0 - g * v0
    v1 = (source(DT) / R - i_hist) / (1 / R + g)
    assert res.v("n1")[1] == pytest.approx(v1, rel=1e-12)


def test_rest_start_is_the_default_and_starts_at_zero():
    a = qt.simulate(rc(qt.constant(2.0)), DT, 10 * DT)
    b = qt.simulate(rc(qt.constant(2.0)), DT, 10 * DT, start="rest")
    assert np.all(a.voltages[0] == 0.0)
    assert np.array_equal(a.voltages, b.voltages)


def test_start_must_be_rest_or_pscad():
    with pytest.raises(ValueError, match="start"):
        qt.simulate(rc(1.0), DT, 10 * DT, start="cold")


def test_pscad_start_with_hhl_matches_lu():
    ckt = line_ladder()
    ref = qt.simulate(ckt, 20e-6, 2e-3, start="pscad")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = qt.simulate(ckt, 20e-6, 2e-3, solver=qt.HHLSolver(clock_qubits=8, refine_iters=3), start="pscad")
    assert np.max(np.abs(ref.voltages[0])) > 0.1  # the t = 0 sample is not zero
    assert res.max_error(ref) < 1e-6


# Against PSCAD/EMTDC 5.0.2 output (examples/pscad/results, made by run_pscad_benchmark.py)
PSCAD = Path(__file__).resolve().parents[1] / "examples" / "pscad" / "results"
LINE = [
    ("L", "L1", "n1", "n2", 5e-3),
    ("C", "C1", "n2", "0", 20e-6),
    ("R", "R2", "n2", "n3", 2.0),
    ("L", "L2", "n3", "n4", 5e-3),
    ("C", "C2", "n4", "0", 20e-6),
    ("R", "Rload", "n4", "0", 50.0),
]
RLC = [("L", "L1", "n1", "n2", 1e-3), ("C", "C1", "n2", "0", 100e-6)]
PSCAD_CASES = {  # name: (elements, dt, source); PSCAD's DC source is on from the start, so a constant
    "rlc_step": (RLC, 10e-6, qt.constant(1.0)),
    "line_dc": (LINE, 20e-6, qt.constant(1.0)),
    "line_ph90_dt50": (LINE, 50e-6, qt.sine(1.0, 60.0, phase_deg=90.0)),
    **{f"line_ph{ph}": (LINE, 20e-6, qt.sine(1.0, 60.0, phase_deg=ph)) for ph in (0, 30, 60, 90, 135, 225)},
}


def load_pscad(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r]
    header = [h.strip().strip('"') for h in rows[0]]
    data = np.array([[float(x) if x.strip() else np.nan for x in r] for r in rows[1:]])
    return {h: data[:, k] for k, h in enumerate(header)}


@pytest.mark.parametrize("name", sorted(PSCAD_CASES))
def test_pscad_start_reproduces_pscad(name):
    path = PSCAD / f"pscad_{name}.csv"
    if not path.exists():
        pytest.skip(f"{path.name} is not in examples/pscad/results")
    elements, dt, source = PSCAD_CASES[name]
    ps = load_pscad(path)
    ckt = qt.Circuit(name)
    ckt.add_voltage_source("Vs", "src", "0", source)
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    for kind, el, a, b, val in elements:
        {"R": ckt.add_resistor, "L": ckt.add_inductor, "C": ckt.add_capacitor}[kind](el, a, b, val)
    res = qt.simulate(ckt, dt, ps["TIME"][-1], start="pscad")
    assert np.allclose(res.t, ps["TIME"], rtol=0, atol=1e-12)
    for node in ("n1", "n2", "n4"):
        if f"V_{node}" in ps:  # every sample, t = 0 included
            assert np.max(np.abs(res.v(node) - ps[f"V_{node}"])) < 1e-9
    # PSCAD's source current lags its node voltages by one sample
    assert np.nanmax(np.abs(res.i("L1")[:-1] - ps["Is"][1:])) < 1e-9


def test_pscad_start_with_coupled_windings():
    """Two backward Euler half steps of a coupled pair, then one trapezoidal step, by hand."""
    r1, r2, l1, l2, m, dt = 2.0, 5.0, 3e-3, 2e-3, 1.5e-3, 20e-6
    ckt = qt.Circuit("coupled")
    ckt.add_voltage_source("Vs", "src", "0", qt.constant(1.0))
    ckt.add_resistor("R1", "src", "n1", r1)
    ckt.add_inductor("L1", "n1", "0", l1)
    ckt.add_inductor("L2", "n2", "0", l2)
    ckt.add_resistor("R2", "n2", "0", r2)
    ckt.add_mutual_inductance("L1", "L2", m)
    res = qt.simulate(ckt, dt, 5 * dt, start="pscad")

    induct = np.array([[l1, m], [m, l2]])
    resist = np.diag([r1, r2])
    source = np.array([1.0, 0.0])  # the constant source is already on: both halves see 1 V

    def volts(i):
        return source - resist @ i

    # backward Euler, h = dt/2: L (i - i_prev) / h = v(i)
    h = dt / 2
    i_prev, samples = np.zeros(2), []
    for _ in range(2):
        i_prev = np.linalg.solve(induct / h + resist, induct @ i_prev / h + source)
        samples.append((volts(i_prev), i_prev))
    v0 = 0.5 * (samples[0][0] + samples[1][0])
    i0 = 0.5 * (samples[0][1] + samples[1][1])
    assert [res.v("n1")[0], res.v("n2")[0]] == pytest.approx(v0, rel=1e-12)
    assert [res.i("L1")[0], res.i("L2")[0]] == pytest.approx(i0, rel=1e-12)

    # trapezoidal: L (i1 - i0) = dt/2 (v(i1) + v0)
    i1 = np.linalg.solve(induct + dt / 2 * resist, induct @ i0 + dt / 2 * (source + v0))
    assert [res.v("n1")[1], res.v("n2")[1]] == pytest.approx(volts(i1), rel=1e-11)
    assert [res.i("L1")[1], res.i("L2")[1]] == pytest.approx(i1, rel=1e-11)


def test_pscad_start_rejects_the_rest_start_accuracy_bound():
    target = qt.VoltageTolerance("n1", 1e-3)
    with pytest.raises(ValueError, match="start='rest'"):
        qt.simulate(rc(1.0), DT, 10 * DT, accuracy=target, start="pscad")
