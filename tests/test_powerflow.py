"""Power flow against PYPOWER (a Python port of MATPOWER) and solver-backend checks."""

import warnings

import numpy as np
import pytest

import qtransient as qt
from qtransient import powerflow as pf

TOY3 = """
function mpc = toy3
% three-bus test system written for this test suite
mpc.version = '2';
mpc.baseMVA = 100;
%% bus data
%	bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
mpc.bus = [
	1	3	0	0	0	0	1	1.02	0	230	1	1.1	0.9;
	2	2	50	20	0	0	1	1.01	0	230	1	1.1	0.9;
	3	1	120	45	0	10	1	1	0	230	1	1.1	0.9;
];
%% generator data
mpc.gen = [
	1	0	0	Inf	-Inf	1.02	100	1	300	0;
	2	80	0	100	-100	1.01	100	1	200	0;
];
%% branch data
mpc.branch = [
	1	2	0.01	0.08	0.02	0	0	0	0	0	1;
	1	3	0.02	0.1	0.03	0	0	0	0	0	1;
	2	3	0.015	0.09	0.025	0	0	0	0.98	0	1;
];
"""


@pytest.fixture
def toy3(tmp_path):
    path = tmp_path / "toy3.m"
    path.write_text(TOY3)
    return pf.load_matpower(path)


def pypower_case(name):
    api = pytest.importorskip("pypower.api")
    return getattr(api, name)()


def pypower_solution(name, dc=False):
    api = pytest.importorskip("pypower.api")
    from pypower_dc import rundcpf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt = api.ppoption(VERBOSE=0, OUT_ALL=0, PF_TOL=1e-10)
        run = rundcpf if dc else api.runpf
        res, ok = run(getattr(api, name)(), opt)
    assert ok
    return res


def test_matpower_parser(toy3):
    assert toy3.name == "toy3"
    assert toy3.base_mva == 100.0
    assert toy3.bus.shape == (3, 13) and toy3.gen.shape == (2, 10) and toy3.branch.shape == (3, 11)
    assert np.isinf(toy3.gen[0, 3]) and toy3.gen[0, 4] == -np.inf
    assert toy3.branch[2, 8] == 0.98


@pytest.mark.parametrize("write", [
    "mpc.bus(:, [PD, QD]) = mpc.bus(:, [PD, QD]) / 1e3;",
    "mpc.branch(:, [BR_R BR_X]) = mpc.branch(:, [BR_R BR_X]) / (Vbase^2 / Sbase);",
    "mpc.gen(1, 2) ...\n  = 0;",
    "mpc.baseMVA = 10;",
    "mpc.branch = mpc.branch(1:2,:);",
])
def test_matpower_rejects_unevaluated_writes(tmp_path, write):
    path = tmp_path / "modified.m"
    path.write_text(TOY3 + write)
    with pytest.raises(ValueError, match="from_ppc"):
        pf.load_matpower(path)


def test_matpower_accepts_comments_and_unrelated_fields(tmp_path):
    path = tmp_path / "extra.m"
    path.write_text(TOY3 + "% mpc.bus(:, 3) = 0;\nmpc.gencost = mpc.gen(:, 2);")
    np.testing.assert_array_equal(pf.load_matpower(path).bus[:, 2], [0, 50, 120])


@pytest.mark.parametrize("tol", [0, -1, np.inf, np.nan])
def test_power_flow_requires_finite_positive_tolerance(toy3, tol):
    for solve in (pf.dc_power_flow, pf.ac_power_flow):
        with pytest.raises(ValueError, match="tol"):
            solve(toy3, tol=tol)


def test_dc_mismatch_includes_shunts_and_phase_shift(toy3):
    toy3.bus[1, 4] = 12.0  # MW shunt at bus 2
    toy3.branch[1, 9] = 5.0  # transformer phase shift in degrees
    toy3.bus[0, 8] = 25.0
    res = pf.dc_power_flow(toy3, qt.HHLSolver(clock_qubits=3))
    B, p_shift = pf.make_bdc(toy3)
    p = pf.make_sbus(toy3).real - toy3.bus[:, 4] / toy3.base_mva
    residual = B @ np.deg2rad(res.va) + p_shift - p
    expected = np.max(np.abs(residual[1:]))  # omit the balancing slack
    assert res.mismatch.shape == (1,)
    assert res.mismatch[0] == pytest.approx(expected, abs=1e-12)
    assert not res.converged
    loose = pf.dc_power_flow(toy3, qt.HHLSolver(clock_qubits=3), tol=2 * expected)
    assert loose.converged
    np.testing.assert_allclose(loose.va, res.va)


def test_dc_preserves_multiple_reference_angles(toy3):
    toy3.bus[1, 1] = 3
    toy3.bus[:2, 8] = [30, 35]
    res = pf.dc_power_flow(toy3)
    assert res.converged
    np.testing.assert_array_equal(res.va[:2], [30, 35])
    B, _ = pf.make_bdc(toy3)
    assert (B @ np.deg2rad(res.va))[2] == pytest.approx(-1.2)


def test_dc_all_buses_fixed(toy3):
    toy3.bus[:, 1] = 3
    toy3.gen = np.vstack([toy3.gen, toy3.gen[0]])
    toy3.gen[-1, 0] = 3
    res = pf.dc_power_flow(toy3, "hhl")
    assert res.converged and res.iterations == 0
    np.testing.assert_array_equal(res.va, toy3.bus[:, 8])
    np.testing.assert_array_equal(res.mismatch, [0.0])


def test_toy_case_ac_and_dc(toy3):
    ac = pf.ac_power_flow(toy3, tol=1e-10)
    assert ac.converged and ac.mismatch[-1] < 1e-10
    assert ac.vm[0] == pytest.approx(1.02) and ac.vm[1] == pytest.approx(1.01)
    # DC: compare with a direct dense solve of the same equations
    ref, pv, pq = pf.bus_types(toy3)
    pvpq = np.r_[pv, pq]
    B, _ = pf.make_bdc(toy3)
    p = pf.make_sbus(toy3).real
    theta = np.linalg.solve(B[pvpq][:, pvpq].toarray(), p[pvpq])
    np.testing.assert_allclose(np.deg2rad(pf.dc_power_flow(toy3).va[pvpq]), theta, atol=1e-12)


@pytest.mark.parametrize("name", ["case14", "case118"])
def test_ac_matches_pypower(name):
    case = pf.from_ppc(pypower_case(name), name)
    ref = pypower_solution(name)
    res = pf.ac_power_flow(case, tol=1e-10)
    assert res.converged
    np.testing.assert_allclose(res.vm, ref["bus"][:, 7], atol=1e-9)
    np.testing.assert_allclose(res.va, ref["bus"][:, 8], atol=1e-7)
    losses = ref["gen"][:, 1].sum() - ref["bus"][:, 2].sum()
    assert res.losses_mw == pytest.approx(losses, abs=1e-6)


@pytest.mark.parametrize("name", ["case14", "case118"])
def test_dc_matches_pypower(name):
    case = pf.from_ppc(pypower_case(name), name)
    ref = pypower_solution(name, dc=True)
    np.testing.assert_allclose(pf.dc_power_flow(case).va, ref["bus"][:, 8], atol=1e-9)


def test_case118_fast_decoupled_with_hhl_reaches_the_lu_solution():
    case = pf.from_ppc(pypower_case("case118"), "case118")
    lu = pf.ac_power_flow(case)
    hhl = pf.ac_power_flow(case, solver=qt.HHLSolver(clock_qubits=12, max_qubits=7))
    assert hhl.converged
    assert np.max(np.abs(hhl.vm - lu.vm)) < 1e-8
    assert np.max(np.abs(hhl.va - lu.va)) < 1e-6
    assert hhl.solver["P"]["system_qubits"] == 7 and hhl.solver["Q"]["system_qubits"] == 6


def test_case118_dc_with_hhl_needs_refinement():
    case = pf.from_ppc(pypower_case("case118"), "case118")
    lu = pf.dc_power_flow(case)
    one_shot = pf.dc_power_flow(case, qt.HHLSolver(clock_qubits=12, max_qubits=7))
    refined = pf.dc_power_flow(case, qt.HHLSolver(clock_qubits=12, refine_iters=3, max_qubits=7))
    fourth = pf.dc_power_flow(case, qt.HHLSolver(clock_qubits=12, refine_iters=4, max_qubits=7))
    assert lu.converged and fourth.converged
    assert not one_shot.converged and not refined.converged
    assert fourth.mismatch[0] < 1e-8 < refined.mismatch[0] < one_shot.mismatch[0]
    assert np.max(np.abs(refined.va - lu.va)) < 1e-4
    assert np.max(np.abs(one_shot.va - lu.va)) > 100 * np.max(np.abs(refined.va - lu.va))


@pytest.mark.parametrize("name", ["case14", "case57", "case118", "case300"])
def test_sparse_newton_vs_pypower(name):
    case = pf.from_ppc(pypower_case(name), name)
    before = case.bus.copy()
    ref = pypower_solution(name)
    run = pf.newton_power_flow(case, tol=1e-10)
    assert run.converged and run.mismatch[-1] < 1e-10
    assert len(run.mismatch) == run.iterations + 1
    assert np.all(np.diff(run.mismatch) < 0.)
    np.testing.assert_allclose(run.vm, ref["bus"][:, 7], atol=1e-9, rtol=0)
    delta = (run.va - ref["bus"][:, 8] + 180) % 360 - 180
    np.testing.assert_allclose(delta, 0, atol=1e-7)
    np.testing.assert_array_equal(case.bus, before)


@pytest.mark.parametrize("method", [pf.newton_power_flow, pf.ac_power_flow, pf.dc_power_flow])
def test_isolated_bus_is_disconnected(method):
    api = pytest.importorskip("pypower.api")
    from pypower_dc import rundcpf

    ppc = api.case14()
    ppc["bus"][-1, 1] = 4
    ppc["bus"][-1, 4] = 20.
    ppc["bus"][-1, 7] = 0.
    case = pf.from_ppc(ppc)
    assert not np.any(pf.make_ybus(case).toarray()[-1])
    assert not np.any(pf.make_bdc(case)[0].toarray()[-1])
    assert pf.make_sbus(case)[-1] == 0.
    opts = api.ppoption(VERBOSE=0, OUT_ALL=0, PF_TOL=1e-10)
    other = rundcpf if method is pf.dc_power_flow else api.runpf
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PendingDeprecationWarning, module="pypower.dcpf")
        ref, ok = other(ppc, opts)
    r = method(case, tol=1e-10)
    assert ok and r.converged
    np.testing.assert_allclose(r.va[:-1], ref["bus"][:-1, 8], rtol=0, atol=1e-7)
    if method is not pf.dc_power_flow:
        np.testing.assert_allclose(r.vm[:-1], ref["bus"][:-1, 7], rtol=0, atol=1e-9)


def test_newton_stopping_and_flat_start(toy3):
    with pytest.raises(ValueError):
        pf.newton_power_flow(toy3, max_iter=-1)
    with pytest.raises(ValueError):
        pf.newton_power_flow(toy3, tol=np.nan)
    run = pf.newton_power_flow(toy3, max_iter=0)
    assert not run.converged and run.iterations == 0
    flat = pf.newton_power_flow(toy3, flat_start=True, tol=1e-11)
    other = pf.ac_power_flow(toy3, tol=1e-11)
    assert flat.converged and other.converged
    np.testing.assert_allclose(flat.vm, other.vm, atol=1e-10)
    np.testing.assert_allclose(flat.va, other.va, atol=1e-8)
    assert flat.losses_mw == pytest.approx(other.losses_mw)


def test_diagonal_scaling_in_power_flow(toy3):
    scaled = qt.DiagonalScaling(qt.LUSolver())
    run = pf.ac_power_flow(toy3, solver=scaled)
    ref = pf.ac_power_flow(toy3)
    assert run.converged
    np.testing.assert_allclose(run.vm, ref.vm)
    np.testing.assert_allclose(run.va, ref.va)
    assert run.solver["Q"]["preconditioner"] == "diagonal"
    dc = pf.dc_power_flow(toy3, solver=scaled)
    np.testing.assert_allclose(dc.va, pf.dc_power_flow(toy3).va)


def test_case118_dc_hhl_is_independent_of_angle_origin():
    case = pf.from_ppc(pypower_case("case118"), "case118")
    solver = qt.HHLSolver(clock_qubits=12, max_qubits=7)
    result = pf.dc_power_flow(case, solver)
    case.bus[:, 8] -= 30
    shifted = pf.dc_power_flow(case, solver)
    np.testing.assert_allclose(shifted.va, result.va - 30, atol=1e-11, rtol=0)
    np.testing.assert_allclose(shifted.mismatch, result.mismatch, atol=1e-12, rtol=0)


def test_separate_solver_for_b_double_prime():
    case = pf.from_ppc(pypower_case("case14"), "case14")
    lu = pf.ac_power_flow(case)
    mixed = pf.ac_power_flow(case, solver="lu", solver_q=qt.VQLSSolver(seed=0))
    assert mixed.converged
    assert mixed.solver["name"] == "lu (B'), vqls (B'')"
    assert np.max(np.abs(mixed.vm - lu.vm)) < 1e-8


def test_too_large_for_default_qubit_limit():
    case = pf.from_ppc(pypower_case("case118"), "case118")
    with pytest.raises(ValueError, match="max_qubits"):
        pf.dc_power_flow(case, "hhl")
