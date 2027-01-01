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
from .composite_load import CMLD, CMLDMotor
from .data_center import DataCenter
from .emt import simulate
from .linsolve import (
    DiagonalScaling, DilationSolver, HHLSolver, LinearSolver, LUSolver, QSVTSolver, SchurSolver,
    SignedHHLSolver, VQLSSolver, get_solver,
)
from .models import Model
from .perc import PERC1, PERC2
from .regulators import ESAC1A, ESDC1A, ESDC2A, EXST1, GAST, HYGOV, IEEEG1, IEEEST, SEXS, TGOV1
from .result import SimulationResult
from .single_phase_motor import compressor_load
from .sources import constant, sine, step
from .switching import ResistanceEvent, SwitchEvent
from .systems import LinearSystem, Score, linear_systems, score
from .vfd import VFD
from . import control, qae, resources, statistical
from .qae import qae_cost, qae_error_bound, qae_estimates, qae_probabilities, qae_run
from .statistical import closing_angle_peaks, exceedance_probability, peak_voltage, two_percent_value
from .linsolve import (
    DeadlineShots, FeedbackSolver, FixedShots, IntegralShots, KalmanShots, PredictiveShots,
    SeekingShots, TimeModel, refine, simulate_refinement, tomography,
)

__version__ = "1.0.0rc15"

__all__ = [
    "Circuit",
    "Element",
    "Model",
    "SEXS",
    "EXST1",
    "ESDC1A",
    "ESDC2A",
    "ESAC1A",
    "TGOV1",
    "GAST",
    "HYGOV",
    "IEEEG1",
    "IEEEST",
    "CMLD",
    "CMLDMotor",
    "DataCenter",
    "PERC1",
    "PERC2",
    "VFD",
    "compressor_load",
    "simulate",
    "SimulationResult",
    "SwitchEvent",
    "ResistanceEvent",
    "control",
    "VoltageGain",
    "BenchmarkReport",
    "benchmark",
    "LinearSystem",
    "linear_systems",
    "Score",
    "score",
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
    "QSVTSolver",
    "DilationSolver",
    "SchurSolver",
    "VQLSSolver",
    "get_solver",
    "constant",
    "sine",
    "step",
    "inverter",
    "powerflow",
    "statistical",
    "closing_angle_peaks",
    "peak_voltage",
    "two_percent_value",
    "exceedance_probability",
    "qae",
    "qae_probabilities",
    "qae_run",
    "qae_estimates",
    "qae_error_bound",
    "qae_cost",
    "resources",
    "DeadlineShots",
    "FeedbackSolver",
    "FixedShots",
    "IntegralShots",
    "KalmanShots",
    "PredictiveShots",
    "SeekingShots",
    "TimeModel",
    "refine",
    "simulate_refinement",
    "tomography",
    "__version__",
]
