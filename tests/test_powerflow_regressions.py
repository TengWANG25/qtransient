"""Reference angles, bus classification and voltage initialization."""

import numpy as np
import pytest

from qtransient import LUSolver, powerflow as pf


AC = [pf.newton_power_flow, pf.ac_power_flow]


def feeder(load=10.):
    """100 MVA base, unit sending voltage and a lossless 0.1 pu line."""
    bus = np.zeros((2, 13))
    bus[:, 0] = [7, 23]
    bus[:, 1] = [3, 1]
    bus[1, 2] = load
    bus[:, 7] = 1.
    gen = [[7, load, 0, 100, -100, 1, 100, 1, 100, 0]]
    branch = [[7, 23, 0, .1, 0, 0, 0, 0, 0, 0, 1]]
    return pf.Case("feeder", 100, bus, gen, branch)


@pytest.mark.parametrize("method", AC)
@pytest.mark.parametrize("load", [0., 10.])
def test_flat_start_preserves_high_voltage_root(method, load):
    case = feeder(load)
    initial = method(case, flat_start=True, tol=1e-11)
    case.bus[:, 8] = 180.
    shifted = method(case, flat_start=True, tol=1e-11)
    # For zero reactive demand the squared receiving voltage u satisfies
    # u(1-u) = (P X)^2. A common angle shift must preserve the higher root.
    high = np.sqrt((1 + np.sqrt(1 - 4 * (load / 100 * .1)**2)) / 2)
    assert initial.converged and shifted.converged
    np.testing.assert_allclose(shifted.vm, [1, high], atol=1e-10, rtol=0)
    np.testing.assert_allclose(shifted.va, initial.va + 180, atol=1e-10, rtol=0)


@pytest.mark.parametrize("method", AC + [pf.dc_power_flow])
def test_active_island_needs_a_reference_even_at_zero_mismatch(method):
    case = feeder(load=0)
    case.branch[0, 10] = 0
    case.bus[1, 7:9] = [1.05, 63]
    with pytest.raises(ValueError, match="island.*23.*reference"):
        method(case)
    case.bus[1, 1] = 4  # explicitly excluded from the network
    assert method(case).converged


@pytest.mark.parametrize("method", AC + [pf.dc_power_flow])
def test_reference_selection_and_flat_angles_are_local_to_each_island(method):
    case = feeder(load=0)
    case.bus = np.tile(case.bus, (2, 1))
    case.bus[2:, 0] = [11, 19]
    case.bus[2, 1] = 2  # second island supports PV promotion
    case.bus[:, 8] = [30, 0, -150, 0]
    case.gen = np.tile(case.gen, (2, 1))
    case.gen[1, 0] = 11
    case.branch = np.tile(case.branch, (2, 1))
    case.branch[1, :2] = [19, 11]
    ref, pv, pq = pf.bus_types(case)
    np.testing.assert_array_equal(ref, [0, 2])
    np.testing.assert_array_equal(pq, [1, 3])
    assert not pv.size
    run = method(case) if method is pf.dc_power_flow else method(case, flat_start=True, max_iter=0)
    assert run.converged
    np.testing.assert_allclose(run.va, [30, 30, -150, -150])


@pytest.mark.parametrize("table,index,value", [
    ("bus", (0, 1), 0), ("bus", (0, 1), 2.5), ("bus", (1, 1), np.nan),
    ("bus", (0, 0), 7.5), ("bus", (0, 0), np.inf),
    ("gen", (0, 0), 7.9), ("branch", (0, 0), 7.1), ("branch", (0, 1), 23.2),
])
def test_invalid_bus_data_rejected_at_import_and_after_edits(table, index, value):
    case = feeder()
    getattr(case, table)[index] = value
    with pytest.raises(ValueError, match="bus"):
        pf.Case(case.name, case.base_mva, case.bus, case.gen, case.branch)
    with pytest.raises(ValueError, match="bus"):
        pf.bus_types(case)


@pytest.mark.parametrize("method", AC)
def test_unknown_type_on_generator_bus_cannot_bypass_balance(method):
    api = pytest.importorskip("pypower.api")
    case = pf.from_ppc(api.case14())
    case.bus[1, 1] = 0
    case.gen[1, 1] = 140.
    with pytest.raises(ValueError, match="bus type"):
        method(case)


@pytest.mark.parametrize("method", AC)
def test_pq_generator_voltage_target_is_ignored(method):
    api = pytest.importorskip("pypower.api")
    data = api.case14()
    data["bus"][1, 1] = 1
    data["gen"][1, 5] = 0.
    case = pf.from_ppc(data)
    ref, ok = api.runpf(data, api.ppoption(VERBOSE=0, OUT_ALL=0, PF_TOL=1e-10))
    run = method(case, tol=1e-10)
    assert ok and run.converged
    np.testing.assert_allclose(run.vm, ref["bus"][:, 7], atol=1e-9, rtol=0)


@pytest.mark.parametrize("correction", [1., 2.])
def test_xb_rejects_nonpositive_magnitude_step(correction):
    class Overshoot(LUSolver):
        def solve(self, b):
            return np.full_like(b, correction)

    run = pf.ac_power_flow(feeder(), solver_q=Overshoot())
    assert not run.converged
    np.testing.assert_array_equal(run.vm, [1., 1.])
    assert np.isfinite(run.mismatch).all()


def test_xb_reuses_a_prepared_lu_subclass():
    class Configured(LUSolver):
        def __init__(self, label):
            super().__init__()
            self.name = label

    solver = Configured("custom")
    for _ in range(2):
        run = pf.ac_power_flow(feeder(), solver)
        assert run.converged
        assert run.solver["P"]["name"] == run.solver["Q"]["name"] == "custom"
