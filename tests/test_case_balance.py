"""Original-equation checks for direct and reduced power-flow solves."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from pypower import api as pp
import pytest

from qtransient import powerflow as pf


@pytest.fixture
def balance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from check_balance import balance_pu
    return balance_pu


@pytest.mark.parametrize("ac", [False, True])
@pytest.mark.parametrize("make", [pp.case14, pp.case57, pp.case118, pp.case300, None])
def test_full_equations_ignore_solver_diagnostics(balance, make, ac):
    case = pf.from_ppc(make()) if make else pf.grid_case(16, 16)
    run = (pf.newton_power_flow if ac else pf.dc_power_flow)(case)
    assert run.converged
    measured = balance(case, run, ac)
    assert measured < 1e-8
    assert measured == pytest.approx(run.mismatch[-1], abs=1e-11)

    # Preserve the original, favorable diagnostics while changing a PQ angle.
    angles = run.va.copy()
    angles[np.flatnonzero(case.bus[:, 1] == 1)[0]] += .1
    assert balance(case, replace(run, va=angles), ac) > 1e-5


@pytest.mark.parametrize("ac", [False, True])
def test_shift_tap_shunts_and_charging(balance, ac):
    # Nonsequential IDs, a 2:1 tap and 90 degree shift with a PQ bus at ID 4.
    bus = np.zeros((2, 13))
    bus[:, :2] = [[4, 1], [21, 3]]
    bus[0, 4:6] = [2, 3]
    branch = [[21, 4, 0, .1, .04, 0, 0, 0, 2, 90, 1]]
    gen = [[21, 0, 0, 100, -100, 2, 100, 1, 100, 0]]
    if ac:
        # Line-side voltages 1 and .95 have equal phase. The branch
        # delivers 49.305 MVAr and the local shunt supplies 3*.95**2 MVAr.
        vm, va = [.95, 2], [0, 90]
        bus[0, 2:4] = [-2 * .95**2, 49.305 + 3 * .95**2]
    else:
        vm, va = [1, 1], [0, 93]
        bus[0, 2] = 100 * np.deg2rad(3) / .2 - 2
    case = pf.Case("tap", 100, bus, gen, branch)
    run = pf.PowerFlowResult("tap", "probe", np.array([4, 21]), np.array(vm),
                             np.array(va), False, 0, {})
    assert balance(case, run, ac) < 1e-14
    case.bus[0, 3 if ac else 2] += 1.2
    assert balance(case, run, ac) == pytest.approx(.012)


def test_balance_rejects_inconsistent_inputs(balance):
    case = pf.grid_case(2, 2)
    run = pf.newton_power_flow(case)
    with pytest.raises(ValueError, match="order"):
        balance(case, replace(run, bus=run.bus[::-1]), True)
    for bad in (np.full(4, np.nan), np.zeros(4), np.ones((4, 1))):
        with pytest.raises(ValueError, match="voltage"):
            balance(case, replace(run, vm=bad), True)
    case.gen[0, 7] = 0
    with pytest.raises(ValueError, match="reference"):
        balance(case, run, True)
