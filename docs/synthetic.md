# Synthetic meshes for power flow

[The generator](../src/qtransient/powerflow/synthetic.py) builds a repeatable
family of rectangular networks with a known DC solution. Increasing the
dimensions adds buses, lines and distributed generation while keeping the
local electrical parameters fixed. These are constructed numerical tests.
They have no measured grid data or geographic interpretation.

```python
import numpy as np
from qtransient import powerflow as pf
from qtransient.powerflow.synthetic import grid_case

rows, columns = 16, 24
case = grid_case(rows, columns)
dc = pf.dc_power_flow(case)
ac = pf.newton_power_flow(case)
print(case.name, case.n_bus, len(case.branch))
print(dc.converged, ac.converged, ac.losses_mw)

r, c = np.indices((rows, columns))
ticks = (-1)**(r + c) * (4 + (3 * r + 5 * c) % 4)
expected = np.rad2deg((ticks.ravel() - 4) / 4096)
print(np.max(np.abs(dc.va - expected)))  # degrees
```

## Construction

Both dimensions must be integers of at least two. An $R$ by $C$ grid has
$RC$ buses and $2RC-R-C$ branches. Bus numbering starts at 1 and runs
across each row. Lines connect immediate horizontal and vertical neighbors.
There are no connections across the outer boundaries. The generator
constructs the edges directly in space proportional to the number of buses.

The following values are design choices for this benchmark. Array columns
and units follow the [MATPOWER manual, Appendix B, Tables B-1 to B-3](https://matpower.app/manual/matpower/DataFileFormat.html).

- The base is 100 MVA and nominal voltage is 230 kV. Every line has
  resistance 0.005 pu. Reactance is 0.1 pu horizontally and 0.125 pu
  vertically. Line charging, bus shunts and phase shifts are zero.
- Use zero-based row and column coordinates $r,c$. Bus 1 at $(0,0)$ is
  the reference. Other buses with even $r+c$ are PV generators. Buses
  with odd $r+c$ are PQ loads. Each generator has a 1 pu voltage setpoint.
  A load drawing $P$ MW also draws $P/4$ MVAr.
- The initial voltage is 1 pu at zero degrees everywhere. Newton includes
  resistance, and the reference generator balances network losses.
  The study does not enforce thermal limits or switch PV buses to PQ at
  reactive limits.

## Why the DC angles are known

We choose a repeating integer pattern to define angles in radians,

$$
t_{r,c}=(-1)^{r+c}\left(4+((3r+5c)\bmod 4)\right),
\qquad \theta_{r,c}=(t_{r,c}-4)/4096.
$$

Subtracting 4 sets the reference angle to zero. For each directed line
from bus $i$ to $j$, prescribe $100(\theta_i-\theta_j)/x_{ij}$ MW, where
$x_{ij}$ is the line reactance in per unit. The generator sums outgoing
flow minus incoming flow at each bus. A positive result sets active
generation and a negative result sets active demand with the sign reversed.
Each line contributes equal and opposite injections to its endpoints.
Every generator connects only to loads, and every generator has a higher
prescribed angle than its neighbors.

The scheduled injections therefore satisfy the
[DC network equations](../src/qtransient/powerflow/network.py) at the
specified angles. Connectivity and positive line reactances make the
solution unique once the reference angle is fixed. The generator uses
the angle pattern only to compute injections. It supplies no solved
angles to the power flow routines. The formula applies to DC only.

## Checks and scope

The [regression tests](../tests/test_synthetic.py) check the individual
injections in a 2 by 2 mesh, compare the 5 by 8 network against PYPOWER
DC and AC Newton, and check the DC angles and AC convergence for a
128 by 128 mesh. Run them with the test extra installed.

```bash
python -m pytest -q tests/test_synthetic.py
```

A repeated checkerboard has short paths between generation and demand
and a particularly structured right-hand side. Use several grid shapes
and [other power flow cases](power_flow.md) before drawing conclusions
about solver performance on less regular networks.
