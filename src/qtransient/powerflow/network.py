"""Network matrices: Ybus, fast decoupled B' and B'', DC B matrix.

The formulas follow MATPOWER's conventions (Zimmerman, Murillo-Sanchez and
Thomas, IEEE TPWRS 26(1), 2011): the branch pi model with an ideal
phase-shifting transformer at the from end, and the DC approximation. The
tests check the results against PYPOWER, a Python port of MATPOWER.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .case import (
    BR_B,
    BR_R,
    BR_STATUS,
    BR_X,
    BS,
    BUS_I,
    BUS_TYPE,
    F_BUS,
    GEN_BUS,
    GEN_STATUS,
    GS,
    NONE,
    PD,
    PG,
    PQ,
    PV,
    QD,
    QG,
    REF,
    SHIFT,
    T_BUS,
    TAP,
    Case,
)


def _bus_index(case: Case) -> dict[int, int]:
    return {int(b): i for i, b in enumerate(case.bus[:, BUS_I])}


def _incidence(case: Case):
    idx = _bus_index(case)
    nb, nl = case.n_bus, case.branch.shape[0]
    f = np.array([idx[int(b)] for b in case.branch[:, F_BUS]])
    t = np.array([idx[int(b)] for b in case.branch[:, T_BUS]])
    rows = np.arange(nl)
    Cf = sp.csr_matrix((np.ones(nl), (rows, f)), shape=(nl, nb))
    Ct = sp.csr_matrix((np.ones(nl), (rows, t)), shape=(nl, nb))
    return Cf, Ct


def _taps(branch: np.ndarray) -> np.ndarray:
    tap = np.ones(branch.shape[0])
    nonzero = branch[:, TAP] != 0  # MATPOWER: tap 0 means a line, ratio 1
    tap[nonzero] = branch[nonzero, TAP]
    return tap


def _in_service(bus, branch):
    """Keep matrix indexing intact while disconnecting MATPOWER type-4 buses."""
    isolated = bus[bus[:, BUS_TYPE] == NONE, BUS_I]
    incident = np.isin(branch[:, F_BUS], isolated) | np.isin(branch[:, T_BUS], isolated)
    return (branch[:, BR_STATUS] > 0) & ~incident


def make_ybus(case: Case, bus: np.ndarray | None = None, branch: np.ndarray | None = None) -> sp.csr_matrix:
    """Bus admittance matrix in per unit."""
    bus = case.bus if bus is None else bus
    branch = case.branch if branch is None else branch
    stat = _in_service(bus, branch)
    impedance = branch[:, BR_R] + 1j * branch[:, BR_X]
    Ys = np.divide(1., impedance, where=stat, out=np.zeros_like(impedance))
    Bc = stat * branch[:, BR_B]
    tap = _taps(branch) * np.exp(1j * np.pi / 180.0 * branch[:, SHIFT])
    Ytt = Ys + 1j * Bc / 2
    Yff = Ytt / (tap * np.conj(tap))
    Yft = -Ys / np.conj(tap)
    Ytf = -Ys / tap
    Ysh = (bus[:, GS] + 1j * bus[:, BS]) / case.base_mva
    Ysh[bus[:, BUS_TYPE] == NONE] = 0.
    Cf, Ct = _incidence(case)
    Yf = sp.diags(Yff) @ Cf + sp.diags(Yft) @ Ct
    Yt = sp.diags(Ytf) @ Cf + sp.diags(Ytt) @ Ct
    return (Cf.T @ Yf + Ct.T @ Yt + sp.diags(Ysh)).tocsr()


def make_b_xb(case: Case) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """B' and B'' of the XB fast decoupled method (Stott and Alsac 1974; van Amerongen 1989).

    B': no shunts, no line charging, taps set to 1, series resistance
    ignored. B'': full branch model without phase shifts. Both are
    ``-imag(Ybus)`` of the modified network, as in MATPOWER's ``makeB``.
    """
    bus_p = case.bus.copy()
    bus_p[:, BS] = 0.0
    br_p = case.branch.copy()
    br_p[:, BR_B] = 0.0
    br_p[:, TAP] = 1.0
    br_p[:, BR_R] = 0.0
    Bp = -make_ybus(case, bus_p, br_p).imag
    br_pp = case.branch.copy()
    br_pp[:, SHIFT] = 0.0
    Bpp = -make_ybus(case, case.bus, br_pp).imag
    return sp.csr_matrix(Bp), sp.csr_matrix(Bpp)


def make_bdc(case: Case) -> tuple[sp.csr_matrix, np.ndarray]:
    """DC power flow matrix ``Bbus`` and the bus injections caused by phase shifters (per unit)."""
    branch = case.branch
    stat = _in_service(case.bus, branch)
    b = np.divide(1., branch[:, BR_X], where=stat, out=np.zeros(len(branch))) / _taps(branch)
    Cf, Ct = _incidence(case)
    Cft = Cf - Ct
    Bf = sp.diags(b) @ Cft
    Bbus = (Cft.T @ Bf).tocsr()
    pf_inj = b * (-branch[:, SHIFT] * np.pi / 180.0)
    return Bbus, Cft.T @ pf_inj


def make_sbus(case: Case) -> np.ndarray:
    """Scheduled complex power injections in per unit (in-service generators minus load)."""
    idx = _bus_index(case)
    s = -(case.bus[:, PD] + 1j * case.bus[:, QD])
    for g in case.gen:
        if g[GEN_STATUS] > 0:
            s[idx[int(g[GEN_BUS])]] += g[PG] + 1j * g[QG]
    s[case.bus[:, BUS_TYPE] == NONE] = 0.
    return s / case.base_mva


def bus_types(case: Case) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices of the reference, PV and PQ buses (MATPOWER ``bustypes`` rules)."""
    idx = _bus_index(case)
    has_gen = np.zeros(case.n_bus, dtype=bool)
    for g in case.gen:
        if g[GEN_STATUS] > 0:
            has_gen[idx[int(g[GEN_BUS])]] = True
    types = case.bus[:, BUS_TYPE].astype(int)
    ref = np.flatnonzero((types == REF) & has_gen)
    pv = np.flatnonzero((types == PV) & has_gen)
    pq = np.flatnonzero((types == PQ) | ((types != NONE) & ~has_gen))
    if ref.size == 0:
        if pv.size == 0:
            raise ValueError("no reference bus and no PV bus to replace it")
        ref, pv = pv[:1], pv[1:]
    return ref, pv, np.setdiff1d(pq, ref)
