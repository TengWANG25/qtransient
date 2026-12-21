"""Deterministic meshed cases with known DC solutions for scaling experiments."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .case import (
    BR_R, BR_STATUS, BR_X, BUS_I, BUS_TYPE, F_BUS, GEN_BUS, GEN_STATUS, MBASE,
    PD, PG, PMAX, PQ, PV, QD, QMAX, QMIN, REF, T_BUS, VG, Case,
)


def grid_case(rows: int, columns: int) -> Case:
    """Build a synthetic checkerboard of generators and loads on a 100 MVA base.

    Both dimensions must be integers >= 2. Buses are numbered from one in
    row-major order. Bus 1 is the reference. All horizontal and vertical
    neighbors are linked, without wraparound. The initial voltage profile is
    flat. Scheduled injections encode a known non-flat DC solution, while the
    AC solver must also handle resistance, reactive demand and slack losses.
    See docs/synthetic.md for the angle formula and limitations.
    """
    for name, value in (("rows", rows), ("columns", columns)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
            raise ValueError(f"{name} must be an integer >= 2")
    rows, columns = int(rows), int(columns)
    n = rows * columns
    base_mva = 100.0
    index = np.arange(n).reshape(rows, columns)

    # Construct the edge list directly. No dense bus-by-bus array is needed.
    horizontal = index[:, :-1].ravel()
    vertical = index[:-1, :].ravel()
    f = np.concatenate((horizontal, vertical))
    t = np.concatenate((horizontal + 1, vertical + columns))
    branch = np.zeros((f.size, 13))
    branch[:, F_BUS], branch[:, T_BUS] = f + 1, t + 1
    branch[:, BR_R] = 0.005
    branch[:horizontal.size, BR_X] = 0.1
    branch[horizontal.size:, BR_X] = 0.125
    branch[:, BR_STATUS] = 1
    branch[:, 11:13] = [-360, 360]  # angle limits in degrees

    # Assign generator and load schedules from directed edge flows in MW.
    r, c = np.divmod(index.ravel(), columns)
    source = (r + c) % 2 == 0
    theta = np.where(source, 1, -1) * (4 + (3 * r + 5 * c) % 4) / 4096
    flow = base_mva * (theta[f] - theta[t]) / branch[:, BR_X]
    injections = np.bincount(f, weights=flow, minlength=n)
    injections -= np.bincount(t, weights=flow, minlength=n)

    bus = np.zeros((n, 13))
    bus[:, BUS_I] = index.ravel() + 1
    bus[:, BUS_TYPE] = np.where(source, PV, PQ)
    bus[0, BUS_TYPE] = REF
    bus[~source, PD] = -injections[~source]
    bus[:, QD] = bus[:, PD] / 4
    # Area, initial voltage magnitude and angle, kV, zone, voltage limits.
    bus[:, 6:13] = [1, 1, 0, 230, 1, 1.1, 0.9]

    gen = np.zeros((np.count_nonzero(source), 21))
    gen[:, GEN_BUS] = bus[source, BUS_I]
    gen[:, PG] = injections[source]
    gen[:, [QMAX, QMIN, VG, MBASE, GEN_STATUS, PMAX]] = [100, -100, 1, base_mva, 1, 100]
    return Case(f"grid_{rows}x{columns}", base_mva, bus, gen, branch)
