"""DC and fast decoupled AC with pluggable solvers and a classical Newton reference.

>>> import qtransient as qt
>>> from qtransient import powerflow as pf
>>> case = pf.load_matpower("case118.m")        # literal MATPOWER v2 data
>>> ref = pf.ac_power_flow(case)                 # sparse LU
>>> q = pf.ac_power_flow(case, solver=qt.HHLSolver(clock_qubits=12, max_qubits=7))
"""

from .case import Case, from_ppc, load_matpower
from .network import bus_types, make_b_xb, make_bdc, make_sbus, make_ybus
from .solve import PowerFlowResult, ac_power_flow, dc_power_flow
from .newton import newton_power_flow

__all__ = [
    "Case",
    "PowerFlowResult",
    "ac_power_flow",
    "bus_types",
    "dc_power_flow",
    "from_ppc",
    "load_matpower",
    "make_b_xb",
    "make_bdc",
    "make_sbus",
    "make_ybus",
    "newton_power_flow",
]
