"""Analytic DC checks, topology, sparsity and an independent PYPOWER comparison."""

import numpy as np
import pytest
from scipy.sparse import csr_array

from qtransient import powerflow as pf
from qtransient.powerflow.synthetic import grid_case


@pytest.mark.parametrize("value", [0, -2, 1, True, 2.0, np.nan, "3", None])
def test_invalid_dimension(value):
    with pytest.raises(ValueError, match="rows"):
        grid_case(value, 3)
    with pytest.raises(ValueError, match="columns"):
        grid_case(3, value)


def test_two_by_two_injections_and_dc_solution():
    case = grid_case(2, 2)
    assert case.name == "grid_2x2" and case.base_mva == 100
    np.testing.assert_array_equal(case.bus[:, 1], [3, 1, 1, 2])
    np.testing.assert_array_equal(case.gen[:, 0], [1, 4])
    # Horizontal lines transfer 9000/4096 and 11000/4096 MW.
    # Vertical lines transfer 8800/4096 and 7200/4096 MW.
    np.testing.assert_allclose(case.gen[:, 1], np.array([17800, 18200]) / 4096)
    np.testing.assert_allclose(case.bus[:, 2], np.array([0, 16200, 19800, 0]) / 4096)
    np.testing.assert_array_equal(case.bus[:, 3], case.bus[:, 2] / 4)
    np.testing.assert_array_equal(case.bus[:, 8], 0)
    run = pf.dc_power_flow(case)
    assert run.converged
    np.testing.assert_allclose(np.deg2rad(run.va), np.array([0, -9, -11, 0]) / 4096,
                               atol=1e-14, rtol=0)


@pytest.mark.parametrize("rows, columns", [(2, 7), (9, 2), (5, 7), (8, 6)])
def test_rectangular_mesh_has_exactly_the_expected_edges(rows, columns):
    case = grid_case(np.int64(rows), columns)
    n = rows * columns
    assert case.bus.shape == (n, 13)
    assert case.gen.shape == ((n + 1) // 2, 21)
    assert case.branch.shape == (2 * n - rows - columns, 13)
    edges = {(int(f), int(t)): x for f, t, _, x in case.branch[:, :4]}
    for bus in range(1, n + 1):
        if bus % columns:
            assert edges.pop((bus, bus + 1)) == 0.1
        if bus <= n - columns:
            assert edges.pop((bus, bus + columns)) == 0.125
    assert not edges
    assert np.all(case.gen[:, 1] > 0)
    assert np.sum(case.bus[:, 2]) == pytest.approx(np.sum(case.gen[:, 1]))
    assert np.all(case.bus[case.bus[:, 1] == 1, 2] > 0)
    # A fresh case must be independent of edits to the first one.
    case.gen[0, 1] = -1
    assert grid_case(rows, columns).gen[0, 1] > 0


@pytest.mark.parametrize("dc", [True, False])
@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning:pypower.dcpf")
def test_rectangular_grid_against_pypower(dc):
    pp = pytest.importorskip("pypower.api")
    from pypower_dc import rundcpf

    case = grid_case(5, 8)
    ppc = dict(version="2", baseMVA=case.base_mva,
               bus=case.bus.copy(), gen=case.gen.copy(), branch=case.branch.copy())
    opt = pp.ppoption(VERBOSE=0, OUT_ALL=0, PF_ALG=1, PF_TOL=1e-10)
    reference, ok = (rundcpf if dc else pp.runpf)(ppc, opt)
    run = (pf.dc_power_flow if dc else pf.newton_power_flow)(case, tol=1e-10)
    assert ok and run.converged
    np.testing.assert_allclose(run.va, reference["bus"][:, 8], atol=1e-8, rtol=0)
    np.testing.assert_allclose(run.vm, reference["bus"][:, 7], atol=1e-10, rtol=0)
    if not dc:
        losses = reference["gen"][:, 1].sum() - reference["bus"][:, 2].sum()
        assert run.losses_mw == pytest.approx(losses, abs=1e-7)


def test_large_mesh_sparse_matrix_and_both_power_flows():
    side = 128
    case = grid_case(side, side)
    B, _ = pf.make_bdc(case)
    assert isinstance(B, csr_array)
    assert B.nnz == case.n_bus + 2 * len(case.branch)
    dc = pf.dc_power_flow(case)
    assert dc.converged
    r, c = np.indices((side, side))
    target = (-1)**(r + c) * (4 + (3 * r + 5 * c) % 4)
    np.testing.assert_allclose(np.deg2rad(dc.va), (target.ravel() - 4) / 4096,
                               atol=1e-10, rtol=0)
    ac = pf.newton_power_flow(case)
    assert ac.converged and ac.mismatch[-1] < 1e-8
    assert ac.losses_mw > 0
    assert np.all((ac.vm > .9) & (ac.vm < 1.1))
