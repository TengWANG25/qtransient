"""Public 1.x call signatures and cross-module behavior, independent of Git history."""

from dataclasses import MISSING, fields
from inspect import Parameter, signature

import numpy as np
import pytest

import qtransient as qt
from qtransient import linsolve, powerflow as pf


SOLVERS = """
LinearSolver LUSolver HHLSolver VQLSSolver SignedHHLSolver DiagonalScaling
DilationSolver SchurSolver get_solver
"""
ROOT = """
Circuit Element simulate SimulationResult VoltageGain VoltageReport VoltageTolerance
voltage_gain HistoryComparison compare_histories BenchmarkReport benchmark
constant sine step inverter powerflow __version__
"""
POWER_FLOW = """
Case PowerFlowResult from_ppc load_matpower grid_case bus_types make_b_xb
make_bdc make_sbus make_ybus dc_power_flow ac_power_flow newton_power_flow
"""


def test_public_imports():
    for module, expected in [(qt, ROOT + SOLVERS), (linsolve, SOLVERS + "QuantumLinearSolver"),
                             (pf, POWER_FLOW)]:
        exports = set(module.__all__)
        assert len(exports) == len(module.__all__)
        assert set(expected.split()) <= exports
        assert all(hasattr(module, name) for name in exports)
    for name in SOLVERS.split():
        assert getattr(qt, name) is getattr(linsolve, name)
    assert qt.powerflow is pf
    # The first exciter and governor were defined in this module until 1.0.0rc8.
    from qtransient.generator import SEXS, TGOV1
    assert (SEXS, TGOV1) == (qt.SEXS, qt.TGOV1)


def check_call(func, required="", *, kwonly=None, var_kw=None, **defaults):
    """Allow trailing optional parameters. Ignore annotations and Python-specific reprs."""
    sig = signature(func)
    params = sig.parameters
    names = required.split() + list(defaults)
    assert list(params)[:len(names)] == names, func
    for name in names:
        assert params[name].kind == Parameter.POSITIONAL_OR_KEYWORD, (func, name)
    for name in required.split():
        assert params[name].default is Parameter.empty, (func, name)
    for name in kwonly or {}:
        assert params[name].kind == Parameter.KEYWORD_ONLY, (func, name)
    for name, expected in {**defaults, **(kwonly or {})}.items():
        if expected is MISSING:  # dataclass default factory
            field = next(f for f in fields(func) if f.name == name)
            assert field.default_factory is not MISSING, (func, name)
        else:
            assert params[name].default == expected, (func, name)
    if var_kw:
        assert params[var_kw].kind == Parameter.VAR_KEYWORD, func
    # A new mandatory positional or keyword-only parameter would break existing callers.
    sig.bind(*([None] * len(required.split())))


def test_circuit_and_analysis_signatures():
    check_call(qt.Circuit, name="circuit")
    check_call(qt.Element, "name kind n1 n2", value=None, waveform=None, r_series=None)
    check_call(qt.Circuit.add_resistor, "self name n1 n2 resistance")
    check_call(qt.Circuit.add_inductor, "self name n1 n2 inductance")
    check_call(qt.Circuit.add_mutual_inductance, "self first second mutual_h")
    check_call(qt.Circuit.add_capacitor, "self name n1 n2 capacitance")
    check_call(qt.Circuit.add_voltage_source, "self name pos neg waveform", r_series=None)
    check_call(qt.Circuit.add_current_source, "self name pos neg waveform")
    check_call(qt.Circuit.element, "self name")
    check_call(qt.Circuit.summary, "self")
    check_call(qt.constant, "value")
    check_call(qt.step, "amplitude", t_on=0.)
    check_call(qt.sine, "amplitude freq", phase_deg=0.)
    check_call(qt.simulate, "circuit dt t_end", solver="lu",
               kwonly=dict(accuracy=None, start="rest", control=None, events=(), keep=None))
    check_call(qt.voltage_gain, "circuit dt t_end node")
    check_call(qt.compare_histories, "circuit dt t_end solver node")
    check_call(qt.benchmark, "circuit dt t_end node solvers",
               kwonly=dict(current=None, accuracy=None, count_gates=False))


def test_result_and_policy_signatures():
    check_call(qt.SimulationResult, "t nodes voltages currents residual", solver=MISSING,
               wall_time=0., residual_inf_a=MISSING, accuracy=None, signals=MISSING, events=MISSING, keep=None)
    check_call(qt.SimulationResult.v, "self node")
    check_call(qt.SimulationResult.vdiff, "self n1 n2")
    check_call(qt.SimulationResult.i, "self element")
    check_call(qt.SimulationResult.max_error, "self reference", nodes=None)
    check_call(qt.VoltageGain, "node dt lag_ohm")
    check_call(qt.VoltageGain.residual_limit_a, "self atol_v")
    check_call(qt.VoltageTolerance, "node atol_v", max_refinements=4, on_failure="warn")
    check_call(qt.VoltageReport, "target gain residual_limit_a error_bound_v refinements unmet_steps")
    check_call(qt.HistoryComparison, "node reference isolated_v feedback isolated_solver")
    check_call(qt.BenchmarkReport, "rows metadata")
    check_call(qt.BenchmarkReport.to_csv, "self path")
    check_call(qt.BenchmarkReport.to_json, "self path")


def test_solver_signatures():
    check_call(qt.get_solver, spec="lu", var_kw="kwargs")
    check_call(qt.LUSolver)
    common = dict(refine_iters=0, refine_tol=1e-12, max_qubits=5)
    check_call(linsolve.QuantumLinearSolver, **common)
    for cls, clock in [(qt.HHLSolver, 6), (qt.SignedHHLSolver, 7)]:
        check_call(cls, clock_qubits=clock, mode="analytic", refine_iters=0,
                   refine_tol=1e-12, rotation_constant=None, max_qubits=5)
        check_call(cls.build_circuit, "self", b=None, flat=False)
        check_call(cls.resource_counts, "self", b=None, optimization_level=1)
        check_call(cls.inverse_profile, "self lam")
        check_call(cls.rotation_amplitudes, "self")
    check_call(qt.VQLSSolver, reps=3, tol=1e-6, maxiter=200, restarts=5, warm_start=True,
               estimator=None, seed=None, **common)
    check_call(qt.VQLSSolver.ansatz_circuit, "self")
    check_call(qt.VQLSSolver.state, "self theta")
    check_call(qt.VQLSSolver.cost, "self theta bhat")
    check_call(qt.DiagonalScaling, "solver")
    check_call(qt.DilationSolver, "solver")
    check_call(qt.SchurSolver, "solver", kwonly=dict(size=16, indices=None))
    for name in SOLVERS.split() + ["QuantumLinearSolver"]:
        if name != "get_solver":
            cls = getattr(linsolve, name)
            assert issubclass(cls, qt.LinearSolver)
            check_call(cls.prepare, "self A")
            check_call(cls.solve, "self b")
            check_call(cls.info, "self")


def test_power_flow_signatures():
    check_call(pf.Case, "name base_mva bus gen branch")
    check_call(pf.PowerFlowResult, "case method bus vm va converged iterations solver",
               mismatch=MISSING, losses_mw=None, wall_time=0.)
    check_call(pf.from_ppc, "ppc", name="case")
    check_call(pf.load_matpower, "path")
    check_call(pf.grid_case, "rows columns")
    for build in (pf.bus_types, pf.make_b_xb, pf.make_bdc, pf.make_sbus):
        check_call(build, "case")
    check_call(pf.make_ybus, "case", bus=None, branch=None)
    check_call(pf.dc_power_flow, "case", solver="lu", tol=1e-8)
    check_call(pf.ac_power_flow, "case", solver="lu", solver_q=None, tol=1e-8,
               max_iter=100, flat_start=False)
    check_call(pf.newton_power_flow, "case",
               kwonly=dict(tol=1e-8, max_iter=20, flat_start=False, solver="lu"))


@pytest.fixture
def divider():
    c = qt.Circuit("divider")
    c.add_voltage_source("V", "s", "0", qt.step(6)).add_resistor("series", "s", "n", 2)
    c.add_resistor("load", "n", "gnd", 2).add_current_source("I", "ground", "n", qt.constant(1))
    return c


def test_fixed_grid_units_signs_and_result_access(divider):
    result = qt.simulate(divider, 1e-3, 2.6e-3)
    assert isinstance(result, qt.SimulationResult)
    assert result.solver["name"] == "lu" and result.accuracy is None
    assert result.nodes == divider.nodes == ["s", "n"]
    assert divider.element("series") == qt.Element("series", "R", "s", "n", 2.)
    assert result.voltages.shape == (4, 2)
    np.testing.assert_allclose(result.t, [0., .001, .002, .003])
    # (6 - v) / 2 + 1 = v / 2. The positive current enters the second source terminal.
    np.testing.assert_allclose(result.v("n"), [0., 4., 4., 4.])
    np.testing.assert_allclose(result.v("GND"), np.zeros(4))
    np.testing.assert_allclose(result.vdiff("s", "n"), [0., 2., 2., 2.])
    for element, amps in [("V", 1.), ("series", 1.), ("I", 1.), ("load", 2.)]:
        np.testing.assert_allclose(result.i(element), [0., amps, amps, amps])
    for trace in (result.residual, result.residual_inf_a):
        np.testing.assert_allclose(trace, np.zeros(4), atol=1e-13)
    with pytest.raises(KeyError):
        result.v("absent")
    with pytest.raises(KeyError):
        result.i("absent")
    with pytest.raises(ValueError):
        result.max_error(qt.simulate(divider, 1e-3, 2e-3))


def test_voltage_diagnostics_and_history_contract(divider):
    target = qt.VoltageTolerance("n", 1e-3, on_failure="raise")
    run = qt.simulate(divider, .001, .003, "hhl", accuracy=target)
    report = run.accuracy
    assert isinstance(report, qt.VoltageReport) and report.met
    assert isinstance(report.gain, qt.VoltageGain)
    assert report.gain.peak_ohm == pytest.approx(1.)
    assert report.residual_limit_a == pytest.approx(.001)
    assert report.refinements.shape == run.t.shape and report.unmet_steps.size == 0
    replay = qt.compare_histories(divider, .001, .003, "hhl", "n")
    assert isinstance(replay, qt.HistoryComparison)
    assert run.max_error(replay.reference, "n") <= report.error_bound_v + 1e-12
    assert replay.max_isolated_error_v < 1e-12 and replay.max_feedback_error_v < 1e-12


def test_solver_extension_and_factory(divider):
    class Custom(qt.LinearSolver):
        name = "custom"

        def __init__(self):
            self.preparations = self.solves = 0

        def prepare(self, A):
            self.preparations += 1
            self.g = A[0, 0]

        def solve(self, b):
            self.solves += 1
            return b / self.g

    for name, cls in [("lu", qt.LUSolver), ("hhl", qt.HHLSolver),
                      ("signed_hhl", qt.SignedHHLSolver), ("vqls", qt.VQLSSolver)]:
        assert isinstance(qt.get_solver(name), cls)
    solver = Custom()
    assert qt.get_solver(solver) is solver
    run = qt.simulate(divider, .001, .003, solver)
    assert (solver.preparations, solver.solves) == (1, 3)
    assert run.solver["name"] == "custom"
    assert run.max_error(qt.simulate(divider, .001, .003)) < 1e-12


def test_benchmark_schema_one(divider):
    report = qt.benchmark(divider, .001, .003, "n", {"test": "hhl"}, current="load")
    assert isinstance(report, qt.BenchmarkReport)
    assert report.metadata["schema"] == 1
    assert report.metadata["qtransient"] == qt.__version__
    assert [r["label"] for r in report.rows] == ["reference", "test"]
    assert [r["solver"] for r in report.rows] == ["lu", "hhl"]
    for row in report.rows:
        assert row["dt_s"] == .001 and row["steps"] == 3
        assert row["max_error_v"] < 1e-12 and row["max_error_a"] < 1e-12
        assert row["max_residual_a"] < 1e-12
        assert row["target_v"] is None and row["target_met"] is None


def test_external_bus_order_and_units():
    # A 10 MW load on a 100 MVA base, fed across a lossless line with x = 0.1 pu.
    case = pf.from_ppc(dict(baseMVA=100, bus=[
        [20, 1, 10, 0, 0, 0, 1, 1, 0, 230, 1, 1.1, .9],
        [10, 3, 0, 0, 0, 0, 1, 1, 10, 230, 1, 1.1, .9]],
        gen=[[10, 10, 0, 90, -90, 1, 100, 1, 60, 0]],
        branch=[[10, 20, 0, .1, 0, 0, 0, 0, 0, 0, 1]]))
    assert case.n_bus == 2
    dc = pf.dc_power_flow(case)
    np.testing.assert_allclose(dc.va, [10 - np.rad2deg(.01), 10.])
    np.testing.assert_allclose(dc.vm, [1., 1.])
    assert dc.losses_mw is None and dc.mismatch.shape == (1,)
    # Relative to the slack phasor, Im(v) = -0.01 and zero Q gives |v|^2 = Re(v).
    v = .5 + np.sqrt(.25 - .01**2) - .01j
    for solution in (dc, pf.ac_power_flow(case), pf.newton_power_flow(case)):
        assert isinstance(solution, pf.PowerFlowResult)
        assert solution.converged and solution.mismatch[-1] < 1e-8
        np.testing.assert_array_equal(solution.bus, [20, 10])
        if solution is not dc:
            np.testing.assert_allclose(solution.vm, [abs(v), 1.], rtol=0, atol=1e-8)
            np.testing.assert_allclose(solution.va, [10 + np.angle(v, deg=True), 10.],
                                       rtol=0, atol=1e-6)
            assert abs(solution.losses_mw) < 1e-10
