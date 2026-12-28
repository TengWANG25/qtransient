"""Classical simulation must work where Qiskit is not installed.

Each check runs in a new interpreter in which Qiskit cannot be imported, so
the result is the same whether or not it is installed here.
"""

import subprocess
import sys

BLOCK = "import sys\nsys.modules['qiskit'] = None  # every import of Qiskit now fails\n"


def run(code):
    return subprocess.run([sys.executable, "-W", "error", "-c", BLOCK + code],
                          capture_output=True, text=True, timeout=300)


def test_simulation_and_power_flow():
    done = run("""
import numpy as np
import qtransient as qt
from qtransient.switching import SwitchEvent, simulate_switched

c = qt.Circuit("RLC with a breaker")
c.add_voltage_source("V", "s", "0", qt.sine(1, 60), r_series=1)
c.add_inductor("L", "s", "a", 1e-3)
c.add_capacitor("C", "a", "0", 1e-4)
c.add_resistor("load", "a", "0", 10)
ref = qt.simulate(c, 1e-5, 2e-3)
assert ref.solver["name"] == "lu"
simulate_switched(c, 1e-5, 2e-3, [SwitchEvent(1e-3, "load", False)])

# The simulated quantum solvers calculate with NumPy. Only circuits need Qiskit.
for solver in (qt.HHLSolver(8), qt.VQLSSolver(seed=1)):
    goal = qt.VoltageTolerance("a", 1e-3, max_refinements=20, on_failure="raise")
    assert qt.simulate(c, 1e-5, 2e-3, solver, accuracy=goal).max_error(ref, "a") < 1e-3

case = qt.powerflow.grid_case(6, 6)
assert qt.powerflow.dc_power_flow(case).converged
assert qt.powerflow.ac_power_flow(case).converged
assert qt.powerflow.newton_power_flow(case).converged
report = qt.benchmark(c, 1e-5, 1e-4, "a", {"hhl": qt.HHLSolver(6)})
assert "qiskit" in report.metadata["dependencies"]
assert not any(name.split(".")[0] == "qiskit" for name, m in sys.modules.items() if m)
""")
    assert done.returncode == 0, done.stderr


def test_qsvt_says_how_to_install_nwqlib():
    done = run("""
sys.modules['nwqlib'] = None
import qtransient as qt
for make in (qt.QSVTSolver, lambda: qt.get_solver("qsvt")):
    try:
        make()
    except ImportError as exc:
        assert "Python 3.12" in str(exc) and 'pip install "nwqlib[aer]' in str(exc)
    else:
        raise SystemExit("no error without NWQLib")
""")
    assert done.returncode == 0, done.stderr


def test_circuits_say_how_to_install_qiskit():
    done = run("""
import importlib
import numpy as np
import qtransient as qt

A = np.array([[2.0, -1.0], [-1.0, 2.0]])
hhl, signed, vqls = qt.HHLSolver(3), qt.SignedHHLSolver(4), qt.VQLSSolver()
for solver in (hhl, signed, vqls):
    solver.prepare(A)
calls = {
    "HHL circuit": hhl.build_circuit,
    "signed HHL circuit": signed.build_circuit,
    "gate count": hhl.resource_counts,
    "circuit mode": lambda: qt.HHLSolver(3, mode="circuit").prepare(A),
    "VQLS ansatz": vqls.ansatz_circuit,
    "estimator": lambda: qt.VQLSSolver(estimator=object()).prepare(A),
    "measurement": lambda: importlib.import_module("qtransient.measurement"),
    "noise": lambda: importlib.import_module("qtransient.noise"),
    "hardware": lambda: importlib.import_module("qtransient.hardware"),
}
for name, call in calls.items():
    try:
        call()
    except ImportError as exc:
        assert "requires Qiskit" in str(exc) and "pip install" in str(exc), (name, exc)
    else:
        raise AssertionError(name + " did not ask for Qiskit")
""")
    assert done.returncode == 0, done.stderr
