"""Nodal snapshots with known forcing and trapezoidal branch histories."""

import numpy as np
import pytest
from conftest import series_rlc
from scipy.sparse import csr_array
from scipy.sparse.linalg import spsolve

import qtransient as qt
from qtransient.probe import voltage_probe


def test_two_node_rc_initial_and_second_solve():
    c = qt.Circuit().add_resistor("Rab", "a", "b", 1.0)
    for node in ("a", "b"):
        c.add_resistor("R" + node, node, "0", 2.0)
        c.add_capacitor("C" + node, node, "0", 25e-6)
    c.add_current_source("I", "b", "0", 1.0)

    p = voltage_probe(c, 100e-6, step=1, node="b")
    assert (p.node, p.step, p.time_s) == ("b", 1, 100e-6)
    assert p.unknown_nodes == ("a", "b") and p.component == 1
    assert isinstance(p.matrix, csr_array)
    np.testing.assert_array_equal(p.matrix.toarray(), [[2, -1], [-1, 2]])
    np.testing.assert_array_equal(p.rhs, [0, -1])
    assert p.reference_v == pytest.approx(-2 / 3)

    # Each capacitor adds 2 G_C v(1) to the next injection, with G_C = 0.5 S.
    q = voltage_probe(c, 100e-6, step=2, node="b")
    np.testing.assert_allclose(q.rhs, [-1 / 3, -5 / 3])
    assert q.reference_v == pytest.approx(-11 / 9)


def test_reduced_system_with_dynamic_history_matches_lu_trajectory():
    c = series_rlc()
    ref = qt.simulate(c, 1e-5, 1e-3)
    p = voltage_probe(c, 1e-5, step=np.int64(37), node="n2")
    assert p.unknown_nodes == ("n1", "n2")  # "src" is a known voltage
    assert p.time_s == ref.t[37]
    v = spsolve(p.matrix.tocsc(), p.rhs)
    np.testing.assert_allclose(v, [ref.v(n)[37] for n in p.unknown_nodes])
    assert v[p.component] == pytest.approx(p.reference_v)


def test_sources_sampled_once_per_step_and_zero_rhs_retained():
    calls = []

    def waveform(t):
        calls.append(t)
        return 4.0 if len(calls) < 3 else 0.0

    c = qt.Circuit().add_voltage_source("V", "out", "0", waveform, r_series=2)
    p = voltage_probe(c, 0.1, step=3, node="out")
    assert calls == pytest.approx([0.1, 0.2, 0.3])
    assert p.reference_v == 0.0
    np.testing.assert_array_equal(p.rhs, [0])


@pytest.mark.parametrize("node", ["src", "0", "missing"])
def test_probe_requires_an_unknown_node(node):
    with pytest.raises(ValueError, match="unknown node"):
        voltage_probe(series_rlc(), 1e-5, step=1, node=node)


@pytest.mark.parametrize("step", [0, -1, True, 1.5])
def test_probe_requires_a_positive_step_number(step):
    with pytest.raises(ValueError, match="step"):
        voltage_probe(series_rlc(), 1e-5, step=step, node="n1")


@pytest.mark.parametrize("dt", [0, -1, True, np.nan, np.inf])
def test_probe_requires_a_valid_time_step(dt):
    with pytest.raises(ValueError, match="dt"):
        voltage_probe(series_rlc(), dt, step=1, node="n1")
