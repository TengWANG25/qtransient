"""Check the original bus equations in the large-network power-flow study."""

import numpy as np
from pypower.idx_bus import BUS_I, BUS_TYPE, PQ, PV, REF
from pypower.idx_gen import GEN_BUS, GEN_STATUS

if __package__:
    from .validate_mesh import direct_flows
else:
    from validate_mesh import direct_flows


def balance_pu(case, result, ac: bool) -> float:
    """Maximum absolute P imbalance at PQ/PV buses and, for AC, Q at PQ buses.

    Reconstruct the terminal powers from the original case and the returned
    voltage vector. Neither solver matrices nor reported mismatches enter
    the calculation. This checks the equations on the study's connected
    networks with explicit bus roles, independently of any solver tolerance.
    """
    ids, roles = case.bus[:, BUS_I], case.bus[:, BUS_TYPE]
    if not np.array_equal(result.bus, ids):
        raise ValueError("result bus order differs from case")
    vm, va = np.asarray(result.vm), np.asarray(result.va)
    if (vm.shape != ids.shape or va.shape != ids.shape or not np.isfinite(vm).all()
            or not np.isfinite(va).all() or (ac and np.any(vm <= 0))):
        raise ValueError("invalid voltage vector")

    # direct_flows uses the declared roles. Do not silently ignore equations
    # if a reference must be promoted or a generator bus converted to PQ.
    online = case.gen[case.gen[:, GEN_STATUS] > 0, GEN_BUS]
    if (not np.isin(roles, [PQ, PV, REF]).all() or not np.any(roles == REF)
            or not np.any(roles != REF) or not np.isin(ids[roles != PQ], online).all()):
        raise ValueError("expected active buses with explicit reference and online PV generators")
    ppc = dict(baseMVA=case.base_mva, bus=case.bus, gen=case.gen, branch=case.branch)
    power, error = direct_flows(ppc, vm, va, ac)
    if not np.isfinite(error) or not np.isfinite(power).all():
        raise ArithmeticError("nonfinite terminal flow or bus imbalance")
    return error
