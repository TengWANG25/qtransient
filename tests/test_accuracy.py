"""Accuracy budgets, correction limits and the history comparison API."""

import numpy as np
import pytest
from conftest import line_ladder, series_rlc

import qtransient as qt


def test_line_budget_and_setup_costs():
    c = line_ladder()
    dt, end = 20e-6, 20e-3
    ref = qt.simulate(c, dt, end)
    gain = qt.voltage_gain(c, dt, end, "n4")
    target = qt.VoltageTolerance("n4", 1e-3)
    run = qt.simulate(c, dt, end, qt.HHLSolver(8), accuracy=target)
    a = run.accuracy
    assert a.met and not a.unmet_steps.size
    assert a.gain.peak_ohm == pytest.approx(gain.peak_ohm)
    assert run.residual_inf_a.max() <= gain.residual_limit_a(target.atol_v)
    assert run.max_error(ref, "n4") <= a.error_bound_v <= target.atol_v
    assert a.refinements.shape == run.t.shape and a.refinements[0] == 0
    assert np.unique(a.refinements[1:]).size > 1
    assert run.solver["quantum_calls"] == 1000 + a.refinements.sum()
    assert run.wall_time >= sum(run.solver[k] for k in ("gain_time_s", "solve_time_s", "prepare_time_s"))
    assert ref.accuracy is None and ref.solver["gain_time_s"] == 0


def test_adaptive_vqls_with_warm_starts():
    c = line_ladder()
    target = qt.VoltageTolerance("n4", 1e-5, on_failure="raise")
    ref = qt.simulate(c, 20e-6, 160e-6)
    run = qt.simulate(c, 20e-6, 160e-6, qt.VQLSSolver(seed=1, tol=1e-3), accuracy=target)
    assert run.accuracy.met
    assert run.max_error(ref, "n4") <= run.accuracy.error_bound_v + 1e-12
    assert run.solver["quantum_calls"] == 8 + run.accuracy.refinements.sum()


def test_limit_failure_modes_and_no_nested_corrections():
    c = line_ladder()
    policy = qt.VoltageTolerance("n4", 1e-10, 0)
    with pytest.warns(RuntimeWarning, match="unconfirmed"):
        run = qt.simulate(c, 20e-6, 100e-6, qt.HHLSolver(5), accuracy=policy)
    assert not run.accuracy.met
    np.testing.assert_array_equal(run.accuracy.unmet_steps,
                                  np.flatnonzero(run.residual_inf_a > run.accuracy.residual_limit_a))
    assert run.accuracy.refinements.sum() == 0
    strict = qt.VoltageTolerance("n4", 1e-10, 0, on_failure="raise")
    with pytest.raises(RuntimeError, match="exceeds"):
        qt.simulate(c, 20e-6, 100e-6, qt.HHLSolver(5), accuracy=strict)
    with pytest.raises(ValueError, match="refine_iters"):
        qt.simulate(c, 20e-6, 100e-6, qt.HHLSolver(5, refine_iters=1), accuracy=policy)


def test_no_progress_does_not_replace_better_voltage():
    class Overshoot(qt.LUSolver):
        def solve(self, b):
            return 3 * super().solve(b)

    c = qt.Circuit().add_current_source("I", "0", "n", 1).add_resistor("R", "n", "0", 1)
    with pytest.warns(RuntimeWarning, match="unconfirmed"):
        x = qt.simulate(c, 1, 1, Overshoot(), accuracy=qt.VoltageTolerance("n", 0.01))
    assert x.v("n")[1] == 3
    assert x.accuracy.refinements[1] == 1


def test_history_replay_matches_independent_trajectories():
    c = line_ladder()
    r = qt.compare_histories(c, 20e-6, 20e-3, qt.HHLSolver(5), "n4")
    assert r.isolated_v[0] == 0
    assert r.isolated_v[1] == pytest.approx(r.feedback.v("n4")[1])
    assert r.max_isolated_error_v == pytest.approx(0.00145429683, rel=1e-6)
    assert r.max_feedback_error_v == pytest.approx(0.183898679, rel=1e-6)
    assert r.isolated_solver["quantum_calls"] == r.feedback.solver["quantum_calls"] == 1000
    np.testing.assert_allclose(r.feedback.v("n4"), qt.simulate(c, 20e-6, 20e-3, qt.HHLSolver(5)).v("n4"))


def test_replay_samples_each_source_once_and_keeps_original_callable():
    counts = []
    def source(t):
        counts.append(t)
        return len(counts) * 0.3

    c = qt.Circuit().add_resistor("R", "a", "0", 1)
    c.add_voltage_source("V", "k", "0", source).add_inductor("L", "k", "a", 0.2)
    r = qt.compare_histories(c, 0.1, 0.5, "lu", "a")
    assert len(counts) == 5 and c.element("V").waveform is source
    assert r.max_isolated_error_v == r.max_feedback_error_v == 0


@pytest.mark.parametrize("node", ["src", "0", "absent"])
def test_invalid_probe_nodes(node):
    with pytest.raises(ValueError, match="unknown node"):
        qt.voltage_gain(series_rlc(), 1e-5, 0.001, node)


@pytest.mark.parametrize("kwargs", [dict(atol_v=0), dict(atol_v=np.nan), dict(atol_v=np.inf),
                                    dict(max_refinements=-1), dict(max_refinements=1.5),
                                    dict(on_failure="ignore")])
def test_invalid_target(kwargs):
    settings = dict(atol_v=0.01)
    settings.update(kwargs)
    with pytest.raises(ValueError):
        qt.VoltageTolerance("n", **settings)


def test_nonfinite_solver_and_small_time_grids():
    class Invalid(qt.LUSolver):
        def solve(self, b):
            return b * np.nan

    c = series_rlc()
    with pytest.raises(ArithmeticError, match="nonfinite"):
        qt.simulate(c, 1e-5, 1e-3, Invalid())
    a = qt.simulate(c, 1e-9, 1e-8)
    b = qt.simulate(c, 1.1e-9, 1.1e-8)
    with pytest.raises(ValueError, match="time grids"):
        a.max_error(b)
