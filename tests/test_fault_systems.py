"""Check the recorded steps against a separate dense nodal calculation."""

import numpy as np
import pytest

import qtransient as qt
from qtransient.fault_systems import _corridor
from qtransient.switching import switched_voltage_gain


@pytest.fixture(scope="module", params=[1.0, 10.0])
def systems(request):
    return qt.fault_systems(fault_ohm=request.param)


def test_reassemble_from_rest(systems):
    """Stamp by hand and carry the capacitor voltages and inductor currents through both events."""
    pre, fault, post = systems
    assert [s.phase for s in systems] == ["pre-fault", "fault-on", "post-fault"]
    assert [s.solves for s in systems] == [4000, 3850, 4150]
    assert [s.time_s for s in systems] == pytest.approx([0.04, 0.04001, 0.07851])
    dt = 1e-5
    assert all(s.dt_s == dt and s.nodes == pre.nodes and s.unknowns == 13 for s in systems)
    assert np.array_equal(pre.reference_v, fault.previous_v)

    e = dict(zip(pre.nodes, np.eye(13)))
    conductance = np.outer(e["grid"], e["grid"]) / 3.8 + np.outer(e["load"], e["load"]) * 150 / 230**2
    ends = np.zeros_like(conductance)
    branches = [e["grid"] - e["send"]]
    capacitance = np.zeros(13)
    for line in ("A", "B"):
        middle = e[f"{line} mid"]
        for bus in ("send", "load"):
            terminal, internal = e[f"{line} {bus}"], e[f"rl {line} {bus}"]
            outer, inner = e[bus] - terminal, terminal - internal
            conductance += (np.outer(outer, outer) + np.outer(inner, inner)) / 1.25
            if line == "A":
                ends += np.outer(outer, outer) / 1.25
            capacitance += (terminal + middle) * 222.5e-9
            branches.append(internal - middle)
    incidence = np.array(branches)
    slope = incidence * (dt / np.array([0.1] + [0.064725] * 4))[:, None]
    normal = conductance + np.diag(capacitance / dt) + incidence.T @ slope
    shunt = np.outer(e["A mid"], e["A mid"]) / fault.fault_ohm
    source = 230e3 * np.sqrt(2 / 3) * np.sin(2 * np.pi * 60 * dt * np.arange(12001)) / 3.8
    v, current = np.zeros(13), np.zeros(5)
    for s, matrix, first, last, sample in [(pre, normal, 1, 4000, 4000),
                                           (fault, normal + shunt, 4001, 7850, 4001),
                                           (post, normal - ends, 7851, 12000, 7851)]:
        np.testing.assert_allclose(s.A, matrix, atol=1e-15, rtol=1e-14)
        inverse = np.linalg.inv(matrix)
        for k in range(first, last + 1):
            rhs = e["grid"] * source[k] + (capacitance / dt) * v - incidence.T @ current
            previous, v = v, inverse @ rhs
            current += slope @ v
            if k == sample:
                np.testing.assert_allclose(s.previous_v, previous, atol=1e-6, rtol=0)
                np.testing.assert_allclose(s.reference_v, v, atol=1e-6, rtol=0)
                np.testing.assert_allclose(s.rhs_a, rhs, atol=1e-7, rtol=0)
                np.testing.assert_allclose(s.b, rhs - matrix @ previous, atol=1e-7, rtol=0)


def test_voltage_correction_and_residual_limit(systems):
    net, events = _corridor(systems[0].fault_ohm)
    peak = 230e3 * np.sqrt(2 / 3)
    gain = max(switched_voltage_gain(net, 10e-6, 0.12, events, name).peak_ohm for name in net.nodes)
    for s in systems:
        assert isinstance(s, qt.FaultSystem) and isinstance(s, qt.LinearSystem)
        assert s.unit == "A" and s.limit * gain == pytest.approx(peak * 1e-3)
        assert all(not v.flags.writeable for v in (s.A, s.b, s.rhs_a, s.previous_v, s.reference_v))
        assert s.imbalance(s.reference_v - s.previous_v) < 1e-5 * s.limit
        step = np.linalg.solve(s.A, s.b)
        np.testing.assert_allclose(s.previous_v + step, s.reference_v, atol=1e-7, rtol=0)


def test_compares_with_gmres_and_simulated_hhl(systems):
    plain = qt.score(lambda A, b: b, systems)
    diagonal = qt.score(lambda A, b: b / np.diag(A), systems)
    assert plain.solved == diagonal.solved == qt.score("lu", systems).solved == 3
    for s, a, b in zip(systems, plain.rows, diagonal.rows):
        assert s.gmres == min(a["calls"], b["calls"])
    hhl = qt.score(qt.DiagonalScaling(qt.HHLSolver(14, mode="analytic")), systems, max_calls=10)
    assert hhl.solved == 3
    assert all(row["runs"] > 0 and row["uses"] > 0 for row in hhl.rows)
    assert len(qt.linear_systems()) == 14


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, True, "1", 1j, 5e-324, 1e22, 10**400])
def test_invalid_resistance(bad):
    with pytest.raises(ValueError, match="fault_ohm"):
        qt.fault_systems(fault_ohm=bad)
