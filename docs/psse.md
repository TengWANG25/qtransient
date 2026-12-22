# Export a power flow case to PSS/E

`powerflow.write_psse_raw` writes a case as a PSS/E RAW file, format
revision 33. PSS/E 34 to 36 still read that revision with
`psspy.readrawversion(0, '33', path)`, and other tools such as ANDES read
it too. Use it to solve the same case in PSS/E and compare bus voltages with
qtransient.

```python
from pypower.api import case118
from qtransient import powerflow as pf

case = pf.from_ppc(case118(), "case118")
pf.write_psse_raw(case, "case118.raw", q_limits=False)
```

`q_limits=False` writes generator reactive limits of ±9999 Mvar, so PSS/E
solves the same equations as qtransient, which does not enforce reactive
limits, whatever its var-limit option.

## How the MATPOWER model maps to RAW records

- Bus types 1, 2, 3 and 4 become IDE 1, 2, 3 and 4. Each bus gets at most one
  load and one fixed shunt, in MW and Mvar at 1 pu, with the MATPOWER sign
  conventions of Pd, Qd, Gs and Bs.
- A branch with tap ratio 0 or 1 and no phase shift becomes a non-transformer
  branch (pi model with its total charging B), which is electrically the same.
- Any other branch becomes a two-winding transformer with CW = CZ = CM = 1:
  ratio in pu of the bus base voltage at winding 1 and impedance in pu on the
  system base. PSS/E puts the ratio on the winding 1 side of the impedance,
  as MATPOWER puts the tap at the from end. Such a branch must have zero
  charging, because a two-winding transformer cannot hold pi-model charging,
  so the writer raises an error for one that has it.

[test_psse_raw.py](../tests/test_psse_raw.py) checks the record counts and
fields for the IEEE 118-bus case. When ANDES is installed, it also reads the
file with ANDES, solves the power flow there and checks the voltages against
qtransient's AC power flow, within 1e-6 pu in magnitude and 1e-4 degrees in
angle.

## Compare with PSS/E

Run from the repository root:

```bash
python examples/psse/compare_with_psse.py prepare   # writes examples/psse/case118.raw
#   then run examples/psse/run_psse_case118.py inside PSS/E
python examples/psse/compare_with_psse.py compare   # reads PSS/E's bus voltages and compares
```

[run_psse_case118.py](../examples/psse/run_psse_case118.py) solves with full
Newton-Raphson, starting from the voltages in the RAW file, with tap, area
interchange, phase shift, dc tap and switched shunt adjustment off. It tightens
the Newton tolerance as far as PSS/E accepts and writes the tolerance it used
into its output. [compare_with_psse.py](../examples/psse/compare_with_psse.py)
also puts PSS/E's voltages into qtransient's network equations and reports the
leftover mismatch, so a difference can be traced to the tolerance or to the
model. No PSS/E solution is included in the repository, so the compare step
runs only after a PSS/E run.
