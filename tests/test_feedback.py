"""Finite-shot readout and the feedback-controlled refinement loop."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

import qtransient as qt
from qtransient.emt import _compile
from qtransient.linsolve.feedback import budget_with_step_cost, optimal_copies, solver_state
from qtransient.linsolve.readout import exact, tomography_rows


def line_circuit() -> qt.Circuit:
    ckt = qt.Circuit("two-section line")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=90.0))
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    ckt.add_resistor("R2", "n2", "n3", 2.0)
    ckt.add_inductor("L2", "n3", "n4", 5e-3)
    ckt.add_capacitor("C2", "n4", "0", 20e-6)
    ckt.add_resistor("Rload", "n4", "0", 50.0)
    return ckt


def test_tomography_unit_norm_seeded_and_converging():
    rng = np.random.default_rng(3)
    x = rng.normal(size=8)
    x /= np.linalg.norm(x)
    a = qt.tomography(x, 1000, rng=5)
    assert np.isclose(np.linalg.norm(a), 1.0)
    assert np.array_equal(a, qt.tomography(x, 1000, rng=5))
    err = [np.mean([np.linalg.norm(qt.tomography(x, n, rng) - x) ** 2 for _ in range(200)]) for n in (100, 10**4, 10**6)]
    assert err[0] > err[1] > err[2]
    assert err[2] < 1e-4


def test_tomography_recovers_signs_with_many_copies():
    x = np.array([0.5, -0.5, 0.3, -0.6, 0.2])
    x /= np.linalg.norm(x)
    est = qt.tomography(x, 10**6, rng=1)
    assert np.array_equal(np.sign(est), np.sign(x))


def test_tomography_rejects_bad_input():
    with pytest.raises(ValueError):
        qt.tomography(np.ones(4), 1)
    with pytest.raises(ValueError):
        qt.tomography(np.zeros(4), 10)


def _line_hhl(clock_qubits=5):
    net = _compile(line_circuit(), 20e-6)
    hhl = qt.HHLSolver(clock_qubits=clock_qubits)
    hhl.prepare(net.g_uu)
    return hhl


def test_residual_never_grows_even_with_two_copies():
    hhl = _line_hhl()
    A = hhl.encoding.matrix
    b = np.array([1.0, -0.3, 0.2, 0.7])
    out = qt.refine(A, b, solver_state(hhl), qt.FixedShots(2), tol=1e-12, max_steps=200, rng=0)
    rr = out.rel_residual
    assert np.all(rr[1:] <= rr[:-1] * (1 + 1e-12))


def test_exact_readout_converges_in_few_steps():
    hhl = _line_hhl(6)
    b = np.array([1.0, -0.3, 0.2, 0.7])
    out = qt.refine(hhl.encoding.matrix, b, solver_state(hhl), qt.FixedShots(2), tol=1e-10, readout=exact)
    assert out.converged and out.steps <= 8
    assert np.allclose(hhl.encoding.matrix @ out.x, b, atol=1e-9)


def test_optimal_copies_matches_the_stationary_condition():
    # theta1 = 0: N = e * theta2 (contraction exp(-1/2))
    assert optimal_copies(0.0, 50.0) / 50.0 == pytest.approx(math.e, rel=0.03)
    # theta1 > 0: s = theta2 / N solves -ln(theta1 + s) = s / (theta1 + s)
    th1, th2 = 0.05, 50.0
    s = brentq(lambda s: -math.log(th1 + s) - s / (th1 + s), 1e-9, 1 - th1 - 1e-9)
    assert optimal_copies(th1, th2) == pytest.approx(th2 / s, rel=0.03)


def test_integral_controller_finds_the_optimum_on_a_model_plant():
    th2 = 80.0
    ctl = qt.IntegralShots(first=4, gain=0.5)
    for _ in range(60):
        n = ctl.next_copies()
        ctl.update(n, math.sqrt(th2 / n))
    assert ctl.next_copies() == pytest.approx(math.e * th2, rel=0.05)


def test_kalman_controller_learns_the_model():
    th1, th2 = 0.02, 300.0
    ctl = qt.KalmanShots(dim=4, dither=0.25, estimate_floor=True)
    for _ in range(60):
        n = ctl.next_copies()
        ctl.update(n, math.sqrt(th1 + th2 / n))
    # theta1 is only weakly excited, so it converges slowly; the copies it picks
    # and their cost are what matter
    assert 0.0 <= ctl.theta[0] < 0.05
    assert ctl.theta[1] == pytest.approx(th2, rel=0.1)
    n_opt = optimal_copies(th1, th2)
    n_now = ctl.describe()["budget_now"]
    assert n_now == pytest.approx(n_opt, rel=0.1)

    def cost(n):
        return n / (-0.5 * math.log(th1 + th2 / n))

    assert cost(n_now) / cost(n_opt) < 1.01


def test_kalman_controller_with_fixed_floor():
    th2 = 120.0
    ctl = qt.KalmanShots(dim=4)
    for _ in range(40):
        n = ctl.next_copies()
        ctl.update(n, math.sqrt(th2 / n))
    assert ctl.theta[0] == 0.0
    assert ctl.theta[1] == pytest.approx(th2, rel=0.05)
    assert ctl.describe()["budget_now"] == pytest.approx(math.e * th2, rel=0.05)


def test_kalman_controller_boosts_when_the_residual_stalls():
    ctl = qt.KalmanShots(dim=4, first=10)
    assert ctl.next_copies() == 10
    ctl.update(10, 0.99)
    assert ctl.next_copies() == 40
    assert ctl.theta is None


def test_feedback_solver_in_simulate_matches_lu():
    ckt = line_circuit()
    ref = qt.simulate(ckt, 20e-6, 2e-3)
    fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), qt.KalmanShots(dim=4), tol=1e-8, seed=0)
    res = qt.simulate(ckt, 20e-6, 2e-3, solver=fb)
    info = res.solver
    assert info["unconverged"] == 0
    assert info["copies"] > 0 and info["expected_shots"] > info["copies"]
    assert res.max_error(ref) < 1e-6


def test_feedback_solver_needs_a_quantum_solver():
    with pytest.raises(TypeError):
        qt.FeedbackSolver(qt.LUSolver(), qt.FixedShots(10))


def test_run_budget_charges_runs_and_draws_copies():
    hhl = _line_hhl()
    b = np.array([1.0, -0.3, 0.2, 0.7])
    out = qt.refine(hhl.encoding.matrix, b, solver_state(hhl), qt.FixedShots(200, unit="runs"), tol=1e-10,
                    max_steps=500, rng=0)
    assert out.converged
    assert np.all(out.runs == 200) and out.total_runs == 200 * out.steps
    mean = float(np.sum(200 * out.success_probability))
    assert abs(out.copies.sum() - mean) < 5 * math.sqrt(mean)
    rr = out.rel_residual
    assert np.all(rr[1:] <= rr[:-1] * (1 + 1e-12))


def test_step_with_too_few_copies_changes_nothing():
    def state(rhat):
        return rhat / np.linalg.norm(rhat), 1e-9

    out = qt.refine(np.diag([1.0, 2.0]), np.array([1.0, 1.0]), state, qt.FixedShots(3, unit="runs"), tol=1e-12,
                    max_steps=5, rng=0)
    assert np.all(out.copies == 0)
    assert np.allclose(out.rel_residual, 1.0)
    assert out.total_runs == 15


def test_equal_runs_beat_equal_copies_by_p_g_over_p_h():
    # rho^2 = theta2 / copies, post-selection probability alternating between two values
    th2, ps = 50.0, np.array([0.2, 0.6])
    p_g = math.exp(np.mean(np.log(ps)))
    p_h = 1.0 / np.mean(1.0 / ps)

    def runs_per_unit_ln_r_same_copies(n):
        return np.mean(n / ps) / (0.5 * math.log(n / th2))

    def runs_per_unit_ln_r_same_runs(m):
        return m / np.mean(0.5 * np.log(m * ps / th2))

    grid = np.geomspace(1.01, 1e3, 20000)
    best_copies = min(runs_per_unit_ln_r_same_copies(th2 * g) for g in grid)
    best_runs = min(runs_per_unit_ln_r_same_runs(th2 / ps.min() * g) for g in grid)
    assert best_copies / best_runs == pytest.approx(p_g / p_h, rel=1e-3)


def _run_plant(ctl, th2, ps, steps):
    budgets = []
    for k in range(steps):
        m = ctl.next_budget()
        n = m * ps[k % len(ps)]
        ctl.update(m, math.sqrt(min(1.0, th2 / n)), copies=n, runs=m)
        budgets.append(m)
    return budgets


def test_integral_controller_on_runs_settles_at_the_run_optimum():
    th2, ps = 50.0, [0.2, 0.6]
    p_g = math.sqrt(ps[0] * ps[1])
    b = _run_plant(qt.IntegralShots(first=10, unit="runs"), th2, ps, 400)
    # the budget swings with p from step to step, around the optimum on average
    assert math.sqrt(b[-1] * b[-2]) == pytest.approx(math.e * th2 / p_g, rel=0.05)


def test_seeking_controller_finds_the_run_optimum_without_a_model():
    th2, ps = 50.0, [0.2, 0.6]
    p_g = math.sqrt(ps[0] * ps[1])
    ctl = qt.SeekingShots(first=10, unit="runs")
    _run_plant(ctl, th2, ps, 4000)
    centers = np.array(ctl.centers[-50:])
    assert math.exp(np.mean(np.log(centers))) == pytest.approx(math.e * th2 / p_g, rel=0.3)


def test_seeking_controller_jumps_when_nothing_moves():
    ctl = qt.SeekingShots(first=10, block=2, unit="runs")
    for _ in range(4):
        ctl.update(ctl.next_budget(), 1.0, copies=0, runs=ctl.next_budget())
    assert ctl.describe()["budget_now"] == 20


def test_kalman_controller_on_runs_learns_theta2_and_p():
    th2, ps = 50.0, [0.2, 0.6]
    ctl = qt.KalmanShots(dim=4, unit="runs", dither=0.0)
    budgets = []
    for k in range(300):
        m = ctl.next_budget()
        n = m * ps[k % 2]
        ctl.update(m, math.sqrt(min(1.0, th2 / n)), copies=n, runs=m)
        budgets.append(m)
    p_g = math.sqrt(ps[0] * ps[1])
    assert ctl.theta[1] == pytest.approx(th2, rel=0.02)
    assert ctl.describe()["p_geometric_mean"] == pytest.approx(p_g, rel=0.15)
    assert math.sqrt(budgets[-1] * budgets[-2]) == pytest.approx(math.e * th2 / p_g, rel=0.05)


def test_bad_unit_is_rejected():
    with pytest.raises(ValueError):
        qt.FixedShots(10, unit="shots")


# ------------------------------------------------------------------- step time
def test_time_model_counts_steps_and_runs():
    tm = qt.TimeModel(step_seconds=2.0, run_seconds=350e-6)
    assert tm.step_cost == pytest.approx(2.0 / 350e-6)
    assert tm.seconds(3, 1000) == pytest.approx(6.0 + 0.35)
    ibm = qt.TimeModel.ibm_estimate()
    assert ibm.step_seconds == 2.0 and ibm.run_seconds == pytest.approx(350e-6)
    with pytest.raises(ValueError):
        qt.TimeModel(1.0, 0.0)
    hhl = _line_hhl()
    b = np.array([1.0, -0.3, 0.2, 0.7])
    out = qt.refine(hhl.encoding.matrix, b, solver_state(hhl), qt.FixedShots(200, unit="runs"), tol=1e-10,
                    max_steps=500, rng=0)
    assert out.seconds(tm) == pytest.approx(out.steps * (2.0 + 200 * 350e-6))


def test_step_cost_optimum_has_a_closed_form():
    th2, p, c = 50.0, 0.3, 4000.0
    b0 = math.e * th2 / p
    m_star = budget_with_step_cost(b0, c)

    def dlog_cost(log_m):  # d ln[(M + c) / L] / d ln M with L = 0.5 ln(p M / th2)
        m = math.exp(log_m)
        return m / (m + c) - 0.5 / (0.5 * math.log(p * m / th2))

    assert math.exp(brentq(dlog_cost, math.log(b0 * 1.0001), math.log(1e9))) == pytest.approx(m_star, rel=1e-9)
    # the contraction there is exp(-(1 + c / M) / 2)
    assert 0.5 * math.log(th2 / (p * m_star)) == pytest.approx(-0.5 * (1 + c / m_star), rel=1e-9)
    # the grid search, with the step cost given in copies (c p), agrees
    assert optimal_copies(0.0, th2, overhead=c * p) / p == pytest.approx(m_star, rel=0.03)
    assert budget_with_step_cost(b0, 0.0) == b0
    assert budget_with_step_cost(b0, 1e-3) == pytest.approx(b0, rel=1e-5)


def test_integral_controller_with_step_cost_settles_at_the_time_optimum():
    # c / M* = W(c / B0) > 3 here: the plain law (gain not divided by 1 + c / N) would oscillate
    th2, ps, c = 50.0, [0.3], 40000.0
    m_star = budget_with_step_cost(math.e * th2 / ps[0], c)
    assert c / m_star > 3
    b = _run_plant(qt.IntegralShots(first=10, unit="runs", step_cost=c), th2, ps, 60)
    assert b[-1] == pytest.approx(m_star, rel=0.01)
    assert b[-2] == pytest.approx(m_star, rel=0.01)


def test_integral_controller_with_two_success_rates_and_step_cost():
    th2, ps, c = 50.0, [0.2, 0.6], 2000.0
    p_g = math.sqrt(ps[0] * ps[1])
    m_star = budget_with_step_cost(math.e * th2 / p_g, c)
    b = _run_plant(qt.IntegralShots(first=10, unit="runs", step_cost=c), th2, ps, 400)
    assert math.sqrt(b[-1] * b[-2]) == pytest.approx(m_star, rel=0.05)


def test_seeking_controller_with_step_cost_finds_the_time_optimum():
    th2, ps, c = 50.0, [0.2, 0.6], 2000.0
    p_g = math.sqrt(ps[0] * ps[1])
    m_star = budget_with_step_cost(math.e * th2 / p_g, c)
    ctl = qt.SeekingShots(first=10, unit="runs", step_cost=c)
    _run_plant(ctl, th2, ps, 4000)
    centers = np.array(ctl.centers[-50:])
    assert math.exp(np.mean(np.log(centers))) == pytest.approx(m_star, rel=0.3)


def test_kalman_controller_with_step_cost_finds_the_time_optimum():
    th2, ps, c = 50.0, [0.2, 0.6], 2000.0
    p_g = math.sqrt(ps[0] * ps[1])
    m_star = budget_with_step_cost(math.e * th2 / p_g, c)
    ctl = qt.KalmanShots(dim=4, unit="runs", dither=0.0, step_cost=c)
    b = _run_plant(ctl, th2, ps, 300)
    # the law's grid has 2.3 % spacing and p_g comes from an exponential average
    assert math.sqrt(b[-1] * b[-2]) == pytest.approx(m_star, rel=0.15)


def test_kalman_overhead_is_the_v07_name_of_step_cost():
    assert qt.KalmanShots(dim=4, overhead=30.0).step_cost == 30.0
    assert qt.KalmanShots(dim=4, step_cost=30.0).overhead == 30.0
    with pytest.raises(ValueError):
        qt.KalmanShots(dim=4, overhead=1.0, step_cost=1.0)
    with pytest.raises(ValueError):
        qt.IntegralShots(first=10, step_cost=-1.0)


def test_feedback_solver_reports_seconds():
    ckt = line_circuit()
    tm = qt.TimeModel(step_seconds=2.0, run_seconds=350e-6)
    fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5),
                           qt.IntegralShots(first=11, unit="runs", step_cost=tm.step_cost), tol=1e-8, seed=0,
                           time_model=tm)
    res = qt.simulate(ckt, 20e-6, 1e-3, solver=fb)
    info = res.solver
    assert info["unconverged"] == 0
    assert info["seconds"] == pytest.approx(2.0 * info["quantum_calls"] + 350e-6 * info["hhl_runs"])
    assert info["step_cost"] == pytest.approx(tm.step_cost)
    assert "seconds" not in qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), qt.FixedShots(10)).info()


# ------------------------------------------------------------- deadline pacing
def _paced_plant(ctl, k, tol=1e-8, max_steps=400, p=1.0):
    """Plant where each step contracts by (1 + k * copies)^(-1/2): a smaller budget costs fewer runs
    per unit of ln ||r||, so the cheapest plan uses every step it is allowed."""
    ctl.begin(1.0, tol, max_steps)
    res, runs, steps = 1.0, 0.0, 0
    while res > tol and steps < max_steps:
        m = ctl.next_budget()
        n = m * p
        ratio = (1.0 + k * n) ** -0.5
        ctl.update(m, ratio, copies=n, runs=m)
        res *= ratio
        runs += m
        steps += 1
    return res <= tol, steps, runs


def test_deadline_controller_paces_itself_to_the_step_limit():
    k, S, R0 = 1e-3, 400, math.log(1e8)
    # cheapest plan within S steps: the same contraction exp(-R0 / S) at every step
    m_opt = (math.exp(2 * R0 / S) - 1) / k
    ok, steps, runs = _paced_plant(qt.DeadlineShots(first=10), k, max_steps=S)
    assert ok and steps <= S
    assert runs / (S * m_opt) < 1.15
    ok_i, _, runs_i = _paced_plant(qt.IntegralShots(first=10), k, max_steps=S)
    assert ok_i and runs_i / runs > 1.4


def test_deadline_controller_learns_the_success_rate_for_its_floor():
    ctl = qt.DeadlineShots(first=10, min_copies=50, unit="runs")
    ctl.begin(1.0, 1e-8, 10**6)  # a step limit so loose that only the floor holds the budget up
    for _ in range(80):
        m = ctl.next_budget()
        ctl.update(m, 0.5, copies=0.01 * m, runs=m)
    assert ctl.success_rate == pytest.approx(0.01, rel=1e-9)
    assert ctl.next_budget() == pytest.approx(5000, rel=0.01)
    assert ctl.describe()["min_copies"] == 50


def test_deadline_controller_with_step_cost_and_no_deadline():
    # without begin() the target is step_cost / (2 N); on rho^2 = th2 / N that settles where
    # 0.5 ln(N / th2) = c / (2 N)
    th2, c = 20.0, 4000.0
    ctl = qt.DeadlineShots(first=50, step_cost=c)
    for _ in range(200):
        n = ctl.next_budget()
        ctl.update(n, math.sqrt(min(1.0, th2 / n)))
    n = ctl.next_budget()
    assert brentq(lambda v: math.log(v / th2) - c / v, th2 * 1.01, 1e6) == pytest.approx(n, rel=0.02)


def test_refine_tells_the_controller_its_deadline():
    hhl = _line_hhl()
    b = np.array([1.0, -0.3, 0.2, 0.7])
    ctl = qt.DeadlineShots(first=11, unit="runs")
    out = qt.refine(hhl.encoding.matrix, b, solver_state(hhl), ctl, tol=1e-10, max_steps=300, rng=0)
    assert out.converged and out.steps <= 300
    assert ctl.target is not None and ctl.success_rate is not None
    assert ctl.floor() == 0.0  # no floor unless min_copies is set
    with pytest.raises(ValueError):
        qt.DeadlineShots(first=10, margin=-0.1)
    with pytest.raises(ValueError):
        qt.DeadlineShots(first=10, min_copies=-1)


def test_feedback_solver_with_deadline_controller_matches_lu():
    ckt = line_circuit()
    ref = qt.simulate(ckt, 20e-6, 2e-3)
    fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), qt.DeadlineShots(first=11, unit="runs"), tol=1e-8,
                           seed=0, max_steps=3000)
    res = qt.simulate(ckt, 20e-6, 2e-3, solver=fb)
    assert res.solver["unconverged"] == 0
    assert res.max_error(ref) < 1e-6


# --------------------------------------------------- model predictive control
def _grid_system(nx=4, ny=4):
    """DC power flow of a synthetic grid: padded matrix and right-hand side, prepared HHL solver, its state."""
    from qtransient import powerflow as pf
    from qtransient.powerflow.network import bus_types, make_bdc, make_sbus

    case = pf.grid_case(nx, ny)
    _, pv, pq = bus_types(case)
    free = np.r_[pv, pq]
    B, _ = make_bdc(case)
    A = B[free][:, free].toarray()
    hhl = qt.HHLSolver(clock_qubits=max(5, math.ceil(math.log2(np.linalg.cond(A) + 1))), max_qubits=6)
    hhl.prepare(A)
    b = np.zeros(hhl.encoding.dim)
    b[: len(free)] = make_sbus(case).real[free]
    return hhl.encoding.matrix, b, hhl, solver_state(hhl)


def test_tomography_rows_matches_tomography():
    x = np.random.default_rng(0).normal(size=7)
    x /= np.linalg.norm(x)
    for n in (2, 3, 1001):
        one = tomography_rows(x[None], np.array([n]), np.random.default_rng(4))[0]
        assert np.allclose(one, qt.tomography(x, n, np.random.default_rng(4)))
    rows = tomography_rows(np.array([x, -x, x]), np.array([2, 50, 10**7]), np.random.default_rng(1))
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0)
    assert np.allclose(rows[2], x, atol=1e-2)


@pytest.mark.parametrize("make", [qt.HHLSolver, qt.SignedHHLSolver])
def test_inverse_gain_gives_the_success_probability(make):
    A = np.array([[3.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, 1.0]])
    solver = make(clock_qubits=11)
    with pytest.raises(RuntimeError):
        solver.inverse_gain
    solver.prepare(A)
    b = np.array([0.6, 0.0, -0.8, 0.0])
    _, p = solver_state(solver)(b)
    assert p == pytest.approx((solver.inverse_gain * np.linalg.norm(np.linalg.solve(A, b[:3]))) ** 2, rel=0.01)


def test_simulated_refinement_predicts_the_steps_of_the_real_loop():
    A, b, hhl, state = _grid_system()
    n = hhl.encoding.n
    x = np.linalg.solve(A, b)[:n]
    for budget in (3000, 30000):
        real = [qt.refine(A, b, state, qt.FixedShots(budget, unit="runs"), tol=1e-6, max_steps=3000, rng=k).steps
                for k in range(24)]
        simulated = qt.simulate_refinement(A[:n, :n], x, budget, hhl.inverse_gain, tol=1e-6, max_steps=3000,
                                           repeats=24, rng=0)
        assert np.mean(simulated) == pytest.approx(np.mean(real), rel=0.2)
    assert np.all(np.isnan(qt.simulate_refinement(A[:n, :n], x, 3000, hhl.inverse_gain, tol=1e-6, max_steps=2, rng=0)))
    # without a gain every run succeeds, so runs and copies mean the same
    same = [qt.simulate_refinement(A[:n, :n], x, 500, unit=u, tol=1e-6, max_steps=3000, rng=3)
            for u in ("runs", "copies")]
    assert np.array_equal(*same)
    # known starting points, several solves at once
    both = qt.simulate_refinement(A[:n, :n], np.array([x, x]), 30000, hhl.inverse_gain,
                                  x0=np.array([0.999 * x, x]), tol=1e-6, max_steps=3000, repeats=6, rng=0)
    assert both.shape == (2, 6) and np.all(both[0] > 0) and np.all(both[1] == 0)
    assert both[0].mean() < 0.8 * np.mean(simulated)  # half of the digits are there already
    with pytest.raises(ValueError):
        qt.simulate_refinement(A[:n, :n], 0 * x, 100)
    with pytest.raises(ValueError):
        qt.simulate_refinement(A[:n, :n], x, 100, unit="shots")


def _predictive(hhl, **kwargs):
    return qt.PredictiveShots(first=round(math.e * hhl.encoding.dim), solver=hhl, unit="runs", precision=0.15, **kwargs)


def test_predictive_controller_beats_the_deadline_rule_where_small_budgets_are_dear():
    A, b, hhl, state = _grid_system(8, 8)
    limit = dict(tol=1e-8, max_steps=3000)
    mine, paced, plans = [], [], []
    for seed in range(3):
        ctl = _predictive(hhl)
        out = qt.refine(A, b, state, ctl, rng=seed, **limit)
        assert out.converged and np.linalg.norm(b - A @ out.x) <= 1.01e-8 * np.linalg.norm(b)
        mine.append(out.total_runs)
        plans.append(ctl.plan)
        paced.append(qt.refine(A, b, state, qt.DeadlineShots(round(math.e * 64), unit="runs"), rng=seed,
                               **limit).total_runs)
    assert np.mean(mine) < 0.75 * np.mean(paced)
    for plan in plans:
        budgets, steps, cost = zip(*plan.tried)
        assert plan.budget in budgets and plan.pace == pytest.approx(math.log(1e8) / plan.steps)
        assert np.allclose(np.array(budgets[1:]) / budgets[:-1], 2.0, rtol=0.02)
        assert cost[budgets.index(plan.budget)] <= 1.5 * min(cost)
        assert plan.steps <= 3000 / 1.25


def test_predictive_controller_starts_over_and_keeps_its_plan_for_the_same_matrix():
    A, b, hhl, state = _grid_system()
    ctl = _predictive(hhl)
    ctl.begin(1.0, 1e-8, 3000)
    ctl._used, ctl.log_n = 5, math.log(10**7)  # five steps at a budget far above any sensible plan
    rng = np.random.default_rng(0)
    near = np.linalg.solve(A, b)
    assert ctl.observe(A, b, 0.0 * near, 0.5, rng) is False and ctl.plan is None  # no digits yet
    assert ctl.observe(A, b, near, 0.2, rng) is True
    plan = ctl.plan
    assert plan.budget < 10**7 and ctl.next_budget() == plan.budget
    ctl.begin(1e-3, 1e-8, 3000)
    assert ctl.observe(A, b, near, 1e-3, rng) is False and ctl.plan is plan
    ctl.begin(1e-3, 1e-8, 3000)
    ctl.observe(2.0 * A, b, near, 1e-3, rng)  # another matrix: plan again
    assert ctl.plan is not plan

    class StartOver(qt.FixedShots):
        asked = 0

        def observe(self, A, b, x, rel_residual, rng):
            self.asked += 1
            return self.asked == 4

    out = qt.refine(A, b, state, StartOver(10**5, unit="runs"), tol=1e-6, max_steps=3000, rng=0)
    assert out.converged and out.restarted_after == 3 and out.steps == out.runs.size > 3
    assert out.rel_residual[4] > out.rel_residual[3]
    assert np.linalg.norm(b - A @ out.x) <= 1.01e-6 * np.linalg.norm(b)


def test_predictive_controller_without_a_plan_in_time_goes_on_as_deadline():
    A, b, hhl, _ = _grid_system()
    ctl = _predictive(hhl, copies_max=2000)
    ctl.begin(1.0, 1e-8, 20)
    assert ctl.observe(A, b, np.linalg.solve(A, b), 0.2, np.random.default_rng(0)) is False
    assert ctl.plan is None and "planned_budget" not in ctl.describe()
    assert ctl.observe(A, b, np.linalg.solve(A, b), 0.1, None) is False  # it does not try again
    before = ctl.next_budget()
    ctl.update(before, 0.999, copies=5, runs=before)  # far too slow for 20 steps
    assert ctl.next_budget() > before


def test_predictive_controller_makes_up_for_a_wrong_success_rate():
    A, b, hhl, state = _grid_system()

    class Optimist:
        encoding = hhl.encoding
        inverse_gain = 6.0 * hhl.inverse_gain  # success rates up to 36 times too high

    ctl = qt.PredictiveShots(first=43, solver=Optimist(), unit="runs", precision=0.15)
    out = qt.refine(A, b, state, ctl, tol=1e-8, max_steps=300, rng=1)
    assert out.converged
    assert out.runs.max() > ctl.plan.budget  # the plan alone would have been too slow
    alone = qt.refine(A, b, state, qt.FixedShots(ctl.plan.budget, unit="runs"), tol=1e-8, max_steps=300, rng=1)
    assert not alone.converged


def test_predictive_controller_rejects_bad_settings():
    hhl = _line_hhl()
    for bad in (dict(digits=1.0), dict(precision=0.0), dict(first_steps=0), dict(polish=-1), dict(max_repeats=3)):
        with pytest.raises(ValueError):
            qt.PredictiveShots(first=10, solver=hhl, **bad)


def test_feedback_solver_with_predictive_controller_matches_lu():
    ckt = line_circuit()
    ref = qt.simulate(ckt, 20e-6, 2e-3)
    hhl = qt.HHLSolver(clock_qubits=5)
    fb = qt.FeedbackSolver(hhl, qt.PredictiveShots(first=11, solver=hhl, unit="runs"), tol=1e-8, seed=0, max_steps=3000)
    res = qt.simulate(ckt, 20e-6, 2e-3, solver=fb)
    info = res.solver
    assert info["unconverged"] == 0 and info["controller"] == "predictive"
    assert info["planned_budget"] >= 2 and info["simulation_products"] > 0
    assert res.max_error(ref) < 1e-6
    # 100 solves: the plan was made again after 8, 16, 32 and 64 of them
    ctl = fb.controller
    assert ctl._solves == 100 and ctl._next_plan == 128 and len(ctl._finished) == 8
    assert ctl.plan.pace < math.log(1e8) / ctl.plan.steps  # those solves started closer than x = 0
