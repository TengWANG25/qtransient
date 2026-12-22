# qtransient

How much can a small error in a linear solve change a voltage waveform? qtransient lets you compare sparse LU, simulated Harrow–Hassidim–Lloyd (HHL) and variational quantum linear solvers (VQLS) on the same circuit. It also provides DC and fast-decoupled AC power flow.

## Install the release candidate from a checkout

```bash
python -m pip install .
```

Python 3.10 or later is required. The simulations run locally with NumPy, SciPy and Qiskit. Use `python -m pip install ".[tutorial]"` for JupyterLab, interactive controls, Matplotlib and PYPOWER. The source checkout includes nine worked notebooks. Version 1.0.0rc2 includes a compatibility guide, local device rehearsal and a replication protocol with reference calculations for transients and power flow. Use Python 3.11 or later with `python -m pip install ".[hardware]"` for the local device study. The package includes signed HHL for indefinite matrices, a sparse Schur complement solver and hybrid AC Newton power flow. The scale study reaches 16,384 synthetic buses with eight variables retained for the simulated quantum solve. Install `python -m pip install ".[noise]"` for the optional Qiskit Aer gate and readout models.

## Reproduce the candidate results

Install `python -m pip install ".[test]"` from the candidate source. Run `python examples/replicate.py --out benchmark-run/replication` to generate a local report with version information, acceptance limits and observed errors. The optional ngspice check is marked as skipped when its console executable is unavailable. No physical device or account is required.

## Test a 1 mV voltage tolerance

```python
import qtransient as qt

c = qt.Circuit("Series RLC")
c.add_voltage_source("Vs", "src", "0", qt.step(1.0))
c.add_resistor("R", "src", "a", 1.0)
c.add_inductor("L", "a", "out", 1e-3)
c.add_capacitor("C", "out", "0", 100e-6)

ref = qt.simulate(c, 1e-5, 5e-3)
target = qt.VoltageTolerance("out", 1e-3, on_failure="raise")
run = qt.simulate(c, 1e-5, 5e-3, qt.HHLSolver(clock_qubits=6), accuracy=target)
print(run.accuracy.met)
print(round(1000 * run.max_error(ref, ["out"]), 3))
```

For this 500-step example the measured maximum capacitor-voltage difference from sparse LU is 0.115 mV. The [error bound](https://github.com/TengWANG25/qtransient/blob/v0.3.0/docs/accuracy.md) applies to one selected node on the same fixed time grid. It assumes exact arithmetic and excludes model and discretization errors.

## Research scope

The two transient integrators support fixed and scheduled switched linear RLC circuits, respectively. The quantum solvers assume ideal readout. Adaptive correction uses classical work to compute a voltage gain. Logical call counts do not establish a runtime advantage. The source tree contains separate experiments on switched circuits and finite-shot measurements. `FeedbackSolver` reads a full solution vector out from a finite number of copies and refines it, with controllers that set the copies or HHL runs of each step. Other additions reproduce the first sample of PSCAD/EMTDC, run statistical switching studies with ideal amplitude estimation and export PSS/E RAW files. See the [project repository](https://github.com/TengWANG25/qtransient) for released examples, references and citation information.
