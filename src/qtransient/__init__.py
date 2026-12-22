"""qtransient: EMT simulation of power circuits with classical and quantum linear solvers.

>>> import qtransient as qt
>>> ckt = qt.Circuit("RLC")
>>> ckt.add_voltage_source("Vs", "src", "0", qt.step(1.0))
>>> ckt.add_resistor("R1", "src", "n1", 1.0)
>>> ckt.add_inductor("L1", "n1", "n2", 1e-3)
>>> ckt.add_capacitor("C1", "n2", "0", 100e-6)
>>> ref = qt.simulate(ckt, dt=1e-5, t_end=5e-3)                        # sparse LU
>>> hhl = qt.simulate(ckt, dt=1e-5, t_end=5e-3, solver=qt.HHLSolver(clock_qubits=8))
>>> hhl.max_error(ref) >= 0
True
"""

from . import inverter, powerflow
from .accuracy import VoltageGain, VoltageReport, VoltageTolerance, voltage_gain
from .benchmark import BenchmarkReport, benchmark
from .circuit import Circuit, Element
from .comparison import HistoryComparison, compare_histories
from .emt import simulate
from .linsolve import (
    DiagonalScaling, DilationSolver, HHLSolver, LinearSolver, LUSolver, SchurSolver,
    SignedHHLSolver, VQLSSolver, get_solver,
)
from .result import SimulationResult
from .sources import constant, sine, step

__version__ = "1.0.0rc2"

__all__ = [
    "Circuit",
    "Element",
    "simulate",
    "SimulationResult",
    "VoltageGain",
    "BenchmarkReport",
    "benchmark",
    "VoltageReport",
    "VoltageTolerance",
    "voltage_gain",
    "HistoryComparison",
    "compare_histories",
    "LinearSolver",
    "DiagonalScaling",
    "LUSolver",
    "HHLSolver",
    "SignedHHLSolver",
    "DilationSolver",
    "SchurSolver",
    "VQLSSolver",
    "get_solver",
    "constant",
    "sine",
    "step",
    "inverter",
    "powerflow",
    "__version__",
]
