"""DC, fast decoupled AC and Newton power flow with pluggable linear solvers.

>>> import qtransient as qt
>>> from qtransient import powerflow as pf
>>> case = pf.load_matpower("case118.m")        # literal MATPOWER v2 data
>>> ref = pf.ac_power_flow(case)                 # sparse LU
>>> q = pf.ac_power_flow(case, solver=qt.HHLSolver(clock_qubits=12, max_qubits=7))
"""

from .case import Case, from_ppc, load_matpower
from .convert import to_circuit
from .dynamics import Dynamics, load_psse_dyr
from .network import bus_types, make_b_xb, make_bdc, make_sbus, make_ybus
from .solve import PowerFlowResult, ac_power_flow, dc_power_flow
from .newton import newton_power_flow
from .psse import load_psse_raw, write_psse_raw
from .compatibility import psse_report
from .synthetic import grid_case

__all__ = [
    "Case",
    "Dynamics",
    "PowerFlowResult",
    "ac_power_flow",
    "bus_types",
    "dc_power_flow",
    "from_ppc",
    "grid_case",
    "load_matpower",
    "load_psse_dyr",
    "load_psse_raw",
    "make_b_xb",
    "make_bdc",
    "make_sbus",
    "make_ybus",
    "newton_power_flow",
    "psse_report",
    "to_circuit",
    "write_psse_raw",
]
