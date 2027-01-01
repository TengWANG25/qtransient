"""EMT solver: Dommel's method with trapezoidal companion models.

Every inductor and capacitor is replaced by a conductance in parallel with a
history current source (Dommel, 1969). For a branch from node a to node c with
branch voltage v = v_a - v_c and current i (a to c):

* inductor L:  i(t) = G_L v(t) + I_h,  G_L = dt / (2 L),  I_h = i(t - dt) + G_L v(t - dt)
* capacitor C: i(t) = G_C v(t) + I_h,  G_C = 2 C / dt,    I_h = -i(t - dt) - G_C v(t - dt)

For coupled windings, G_L is the symmetric block (dt / 2) times
the inverse of the group's inductance matrix. A transmission line is a
conductance and a history current at each end, see :mod:`qtransient.line`.

With a fixed time step the nodal conductance matrix G is constant. Nodes held
by ideal voltage sources are known, so each step solves

    G_uu v_u(t) = i_u(t) - G_uk v_k(t)

for the unknown node voltages v_u. That linear solve is the only place the
solver backend is used, so the same network can run with sparse LU, HHL, QSVT or
VQLS and the results can be compared step by step.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dnrm2

from ._record import Record, places, reported
from ._sparse import csr, on_diagonal
from ._steady import Sources, steady_sample
from .accuracy import VoltageReport, VoltageTolerance, _gain
from .circuit import Circuit, is_ground
from .line import Lines, Waves
from .linsolve import LinearSolver, get_solver
from .linsolve.base import _solve_real
from .result import SimulationResult


@dataclass
class _Network:
    nodes: list[str]
    known: np.ndarray
    unknown: np.ndarray
    ideal_v: list  # (name, node index, waveform)
    br_names: list[str]
    br_a: np.ndarray
    br_c: np.ndarray
    br_g: np.ndarray
    br_matrix: sp.csr_array | None  # full branch conductance if mutual terms exist
    is_l: np.ndarray
    is_c: np.ndarray
    isrc: list  # (name, pos index, neg index, waveform)
    norton: list  # (name, pos index, neg index, waveform, r, branch index)
    g_uu: sp.csr_array
    g_uk: sp.csr_array
    lines: Lines | None = None
    expected: dict = field(default_factory=dict)  # voltages of nodes, see qtransient._operating

    def conduct(self, drop):
        """Return the linear part of branch current, before history."""
        return self.br_g * drop if self.br_matrix is None else self.br_matrix @ drop


def _coupled_branches(circuit, dt, br_names, kinds, br_g):
    """Invert only the connected groups of magnetically coupled coils."""
    neighbors = {}
    for (a, b), mutual in circuit._mutual.items():
        if mutual:
            neighbors.setdefault(a, {})[b] = mutual
            neighbors.setdefault(b, {})[a] = mutual
    if not neighbors:
        return None

    position = {br_names[i]: i for i in np.flatnonzero(kinds == "L")}
    values = {el.name: el.value for el in circuit.elements if el.kind == "L"}
    matrix = on_diagonal(br_g).tolil()
    visited = set()
    for start in neighbors:
        if start in visited:
            continue
        group = set()
        stack = [start]
        while stack:
            name = stack.pop()
            if name not in group:
                group.add(name)
                stack.extend(neighbors[name])
        visited.update(group)
        names = sorted(group, key=position.get)
        ix = {name: j for j, name in enumerate(names)}
        # Normalize by self inductances before testing positive definiteness.
        scale = np.sqrt([values[name] for name in names])
        corr = np.eye(len(names))
        for j, name in enumerate(names):
            for other, mutual in neighbors[name].items():
                k = ix[other]
                corr[j, k] = mutual / (scale[j] * scale[k])
        eigenvalues = np.linalg.eigvalsh(corr)
        if eigenvalues[0] <= np.finfo(float).eps * len(names) * eigenvalues[-1]:
            raise ValueError(f"inductance matrix for {names} must be positive definite "
                             "and numerically nonsingular")
        inv = cho_solve(cho_factor(corr), np.eye(len(names)))
        block = (dt / 2) * ((inv + inv.T) / 2) / np.outer(scale, scale)
        if not np.isfinite(block).all():
            raise ArithmeticError(f"nonfinite mutual conductance for {names}")
        indices = [position[name] for name in names]
        matrix[np.ix_(indices, indices)] = block
    return matrix.tocsr()


def _compile(circuit: Circuit, dt: float, *, open_resistors: frozenset[str] | None = None,
             events: bool = False, lines: bool = False) -> _Network:
    """Build the nodal system. Without open_resistors, switches have their state at the start.

    The loop for events and a caller that handles transmission lines have to say so.
    """
    if not circuit.elements:
        raise ValueError("circuit has no elements")
    if open_resistors is None:
        open_resistors = circuit._open
    if not events and any(el.kind == "D" for el in circuit.elements):
        raise ValueError("a circuit with diodes needs qtransient.simulate with its default solver")
    if not events and circuit._controlled:
        raise ValueError("a circuit with an inverter, a battery, a motor, a generator or a user-defined model needs "
                         "qtransient.simulate, without accuracy")
    if not lines and circuit._lines:
        raise ValueError("a circuit with transmission lines needs qtransient.simulate, without accuracy")
    nodes = circuit.nodes
    n = len(nodes)
    index = {name: i for i, name in enumerate(nodes)}

    def idx(node: str) -> int:
        return n if is_ground(node) else index[node]  # n is the ground slot

    ideal_v, isrc, norton = [], [], []
    br_names, br_a, br_c, br_g, kinds = [], [], [], [], []
    for el in circuit.elements:
        a, c = idx(el.n1), idx(el.n2)
        if el.kind in ("R", "L", "C", "D"):
            if el.kind in ("R", "D"):
                g = 0.0 if el.name in open_resistors else 1.0 / el.value
            elif el.kind == "L":
                g = dt / (2.0 * el.value)
            else:
                g = 2.0 * el.value / dt
            br_names.append(el.name)
            br_a.append(a)
            br_c.append(c)
            br_g.append(g)
            kinds.append(el.kind)
        elif el.kind == "V" and el.r_series is None:
            ideal_v.append((el.name, a, el.waveform))
        elif el.kind == "V":
            norton.append((el.name, a, c, el.waveform, el.r_series, len(br_names)))
            br_names.append(f"{el.name}:r_series")
            br_a.append(a)
            br_c.append(c)
            br_g.append(1.0 / el.r_series)
            kinds.append("Vr")
        elif el.kind == "I":
            isrc.append((el.name, a, c, el.waveform))
        elif el.kind == "W":
            continue  # all lines follow below
        else:  # pragma: no cover - Circuit only creates the kinds above
            raise ValueError(f"unknown element kind {el.kind!r}")

    known_nodes = [k for _, k, _ in ideal_v]
    if len(set(known_nodes)) != len(known_nodes):
        raise ValueError("a node is driven by more than one ideal voltage source")
    fixed = set(known_nodes)
    known = np.array(sorted(fixed), dtype=int)
    unknown = np.array([i for i in range(n) if i not in fixed], dtype=int)
    if unknown.size == 0:
        raise ValueError("every node is fixed by a voltage source, so there is nothing to solve. "
                         "Give the sources a series resistance r_series")
    # keep the source order for the known vector
    ideal_v.sort(key=lambda item: item[1])

    br_a = np.array(br_a, dtype=int)
    br_c = np.array(br_c, dtype=int)
    br_g = np.array(br_g, dtype=float)
    kinds = np.array(kinds)

    # Nodal conductance matrix, ground row/column dropped.
    br_matrix = _coupled_branches(circuit, dt, br_names, kinds, br_g)
    if br_matrix is None:
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for a, c, g in zip(br_a, br_c, br_g):
            if a < n:
                rows.append(a)
                cols.append(a)
                vals.append(g)
            if c < n:
                rows.append(c)
                cols.append(c)
                vals.append(g)
            if a < n and c < n:
                rows += [a, c]
                cols += [c, a]
                vals += [-g, -g]
        G = csr(vals, rows, cols, (n, n))
    else:
        br_g = br_matrix.diagonal()
        j = np.arange(len(br_g))
        ones = np.ones(len(j))
        inc = csr(np.r_[ones, -ones], np.r_[br_a, br_c], np.r_[j, j], (n + 1, len(j)))[:n]
        G = inc @ br_matrix @ inc.T
        G = ((G + G.T) * 0.5).tocsr()

    conducting = br_g > 0
    tied_a, tied_c = br_a[conducting], br_c[conducting]
    ends = Lines(circuit, idx, n) if circuit._lines else None
    if ends is not None:
        G = (G + ends.conductance).tocsr()
        tied_a, tied_c = np.r_[tied_a, ends.nodes], np.r_[tied_c, np.full(len(ends.nodes), n)]
    _check_floating(nodes, unknown, known, tied_a, tied_c, n)
    G.eliminate_zeros()

    return _Network(
        nodes=nodes,
        known=known,
        unknown=unknown,
        ideal_v=ideal_v,
        br_names=br_names,
        br_a=br_a,
        br_c=br_c,
        br_g=br_g,
        br_matrix=br_matrix,
        is_l=kinds == "L",
        is_c=kinds == "C",
        isrc=isrc,
        norton=norton,
        g_uu=G[unknown][:, unknown].tocsr(),
        g_uk=G[unknown][:, known].tocsr(),
        lines=ends,
        expected=circuit._expected,
    )


def _check_floating(nodes, unknown, known, br_a, br_c, n) -> None:
    """Every unknown node needs a conductive path to ground or to a known node."""
    parent = list(range(n + 1))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, c in zip(br_a, br_c):
        parent[find(a)] = find(c)
    anchors = {find(n)} | {find(k) for k in known}
    floating = [nodes[u] for u in unknown if find(u) not in anchors]
    if floating:
        raise ValueError(
            f"node(s) {floating} have no conductive path to ground or to a voltage-source node, "
            "so the nodal matrix is singular. Give them one, for example a large resistor or a "
            "small capacitor to ground"
        )


def _time_grid(dt, t_end):
    dt, t_end = float(dt), float(t_end)
    if not (np.isfinite(dt) and np.isfinite(t_end) and dt > 0 and t_end > 0):
        raise ValueError("dt and t_end must be positive and finite")
    n_steps = int(round(t_end / dt))
    if n_steps < 1:
        raise ValueError("t_end must be at least one time step")
    return dt, n_steps


def _checked_current(value, name, step):
    """Check reconstructed source currents, even at prescribed voltages."""
    if not math.isfinite(value):
        raise ArithmeticError(f"nonfinite current for {name!r} at step {step}")
    return value


def _start_values(waveform) -> tuple[float, float]:
    """Source values for the two backward Euler half steps of ``start="pscad"``."""
    at_zero = float(waveform(0.0))
    before = float(getattr(waveform, "value_before_start", 0.0))
    return at_zero, 0.5 * (before + at_zero)


def _relative_residual(r, b):
    """Use scaled BLAS norms to avoid squaring extreme currents directly."""
    nr, nb = dnrm2(r), dnrm2(b)
    if math.isinf(nr) or math.isinf(nb):
        # The norm itself can exceed float64 even when all entries are finite.
        scale = max(np.max(np.abs(r)), np.max(np.abs(b)))
        nr, nb = dnrm2(r / scale), dnrm2(b / scale)
    return nr / nb if nb else (np.inf if nr else 0.)


def _solve_step(lin, matrix, b, step, accuracy, limit):
    """Apply the same residual check in original units for both integrators."""
    start = time.perf_counter()
    x = _solve_real(lin, b, "nodal voltages")
    elapsed = time.perf_counter() - start
    r = matrix @ x - b
    extra = 0
    if accuracy is not None:
        for _ in range(accuracy.max_refinements):
            if np.max(np.abs(r)) <= limit:
                break
            start = time.perf_counter()
            candidate = x + _solve_real(lin, -r, "nodal correction")
            elapsed += time.perf_counter() - start
            extra += 1
            new_r = matrix @ candidate - b
            # Accept any correction within budget. Otherwise require progress
            # in 2-norm since a correction can rotate the residual.
            if np.max(np.abs(new_r)) > limit and dnrm2(new_r) >= dnrm2(r):
                break
            x, r = candidate, new_r
    imbalance = np.max(np.abs(r))
    if not np.isfinite(imbalance):
        raise ArithmeticError(f"nonfinite nodal residual at step {step}")
    if accuracy is not None and imbalance > limit and accuracy.on_failure == "raise":
        raise RuntimeError(f"step {step}: residual {imbalance:.6g} A exceeds "
                           f"{limit:.6g} A for node {accuracy.node!r}")
    return x, r, extra, elapsed


def simulate(
    circuit: Circuit,
    dt: float,
    t_end: float,
    solver: "str | LinearSolver" = "lu",
    *,
    accuracy: VoltageTolerance | None = None,
    start: str = "rest",
    control=None,
    events=(),
    keep=None,
) -> SimulationResult:
    """Run an EMT simulation.

    Parameters
    ----------
    circuit : Circuit
        The network to simulate.
    dt : float
        Fixed time step in seconds.
    t_end : float
        End time in seconds; the number of steps is ``round(t_end / dt)``.
    solver : str or LinearSolver
        ``"lu"`` (sparse LU, the classical reference), ``"hhl"``, ``"qsvt"``,
        ``"vqls"``, or a configured solver instance such as ``HHLSolver(clock_qubits=8)``.
        Every solver but ``"lu"`` prepares the nodal matrix once, so no switch,
        resistor or diode can change during its run.
    accuracy : VoltageTolerance, optional
        Derive an absolute nodal residual budget for one voltage using the
        fixed network's impulse response. Apply corrections only where
        needed. Leave the solver's own refine_iters at zero in this mode.
        The bound assumes ``start="rest"`` or ``"steady"``.
    start : {"rest", "steady", "pscad"}
        How the sample at t = 0 is formed.

        ``"rest"`` (default): the network starts de-energized. Every node
        voltage and branch current is zero at t = 0, and sources act from
        the first step on.

        ``"steady"``: everything is in steady state, so nothing has to settle
        first. Generators and inverters deliver the power and hold the voltage of
        their set-points, and motors turn with their loads, as in a power flow. A
        motor that stands still starts at t = 0. Diodes and user-defined models
        carry no current until then. Every source counts as if it had
        been a sine or a constant for ever, which :func:`qtransient.sine`,
        :func:`qtransient.constant` and :func:`qtransient.step` know by themselves.
        Give a function of your own an attribute that tells what it was before
        t = 0, for example ``source.before_start = qt.sine(325, 50)``. See
        ``docs/steady_start.md``.

        ``"pscad"``: the sample at t = 0 is the average of two backward Euler
        half steps (dt/2 each) taken from rest, which is how PSCAD/EMTDC 5.0.2
        formed its first sample in the PSCAD benchmark (``docs/pscad.md``).
        The first half step uses each source's value at t = 0. The second
        uses the mean of that value and the source's value just before
        t = 0, read from the waveform's ``value_before_start`` attribute:
        the value itself for ``constant`` (already on), zero for ``sine`` and
        for a ``step`` that switches on at t = 0 or later, and zero for a
        callable without the attribute. With h = dt/2 the backward Euler
        conductances (h/L, C/h) equal the trapezoidal ones (dt/(2L), 2C/dt),
        so both half steps reuse the same matrix and solver; a quantum solver
        therefore runs two extra solves.
    control : callable or sequence of callables, optional
        Called after every sample with a :class:`qtransient.control.Now`. It
        reads voltages and currents and changes switches, resistors, sources
        and attributes of models from then on.
    events : iterable of SwitchEvent and ResistanceEvent, optional
        Changes at times before ``t_end`` that are known before the run. They
        need not be on the grid. A switch that opens with ``at_current_zero=True``
        waits for the next zero of its current from this time on, like an AC breaker.
    keep : str or iterable of str, optional
        Names of the nodes, elements and signals whose results the run keeps, for
        example ``["16a", "line 16-17.start.a", "G1.rpm"]``. A name also stands
        for everything that follows it after a dot, so ``"G1"`` means all
        currents and signals of the generator G1. ``*`` stands for any
        characters and ``?`` for one, as in ``"*.rpm"``. The default keeps
        everything, which needs 8 bytes for each value at each step. Controls
        can read everything in any case, and what they record is always kept.

    Notes
    -----
    After t = 0 every step uses the trapezoidal companion models above. With
    ``control``, ``events`` or a diode in the circuit, a step in which
    something changes is split at that instant, see :mod:`qtransient._events`.
    The equations of motors, generators, grid-forming inverters and user-defined
    models (:class:`qtransient.Model`) are solved together with those of the network at
    every step, see :mod:`qtransient._coupling`. All these runs have no
    ``accuracy`` bound. Neither has a circuit with transmission lines, whose
    travel times have to be at least ``dt``.
    """
    t_start = time.perf_counter()
    if start not in ("rest", "steady", "pscad"):
        raise ValueError(f"start must be 'rest', 'steady' or 'pscad', not {start!r}")
    events = tuple(events or ())
    turning = bool(events) or any(el.kind == "D" for el in circuit.elements)  # whether the nodal matrix changes
    if turning or control is not None or circuit._controlled:
        given = None if isinstance(solver, str) and solver.lower() == "lu" else get_solver(solver)
        if turning and given is not None:
            raise ValueError("events and diodes need the default solver")
        if accuracy is not None:
            raise ValueError("accuracy needs the fixed linear network of a run without controls, events, diodes, "
                             "inverters, batteries, motors, generators and user-defined models")
        from ._events import run_events

        return run_events(circuit, dt, t_end, control, events, start, given, keep)
    if start == "pscad" and accuracy is not None:
        raise ValueError("the voltage accuracy bound assumes start='rest' or 'steady'")
    dt, n_steps = _time_grid(dt, t_end)
    net = _compile(circuit, dt, lines=accuracy is None)
    waves = None
    if net.lines is not None:
        waves = Waves(net.lines, dt, math.inf if start == "steady" else n_steps)
    lin = get_solver(solver)
    gain_time = 0.0
    limit = None
    if accuracy is not None:
        if not isinstance(accuracy, VoltageTolerance):
            raise TypeError("accuracy must be a VoltageTolerance")
        if getattr(lin, "refine_iters", 0):
            raise ValueError("set refine_iters=0 when using adaptive voltage accuracy")
        t0 = time.perf_counter()
        gain = _gain(net, dt, n_steps, accuracy.node)
        limit = gain.residual_limit_a(accuracy.atol_v)
        gain_time = time.perf_counter() - t0
        refinements = np.zeros(n_steps + 1, dtype=int)
    t0 = time.perf_counter()
    # Preserve the original conductances if a backend scales in place.
    lin.prepare(net.g_uu.copy())
    prepare_time = time.perf_counter() - t0

    n = len(net.nodes)
    n_br = len(net.br_names)
    t = dt * np.arange(n_steps + 1)
    # The parts of a sample: node voltages, then the currents of all branches and sources and into the lines
    ends = [] if waves is None else net.lines.currents
    parts = places(n, n_br, len(net.ideal_v), len(net.norton), len(net.isrc), len(ends))
    series_branches = {br for *_, br in net.norton}
    own = {name: (n + j, 1) for j, name in enumerate(net.br_names) if j not in series_branches}
    for part, names in zip(parts[2:], ([name for name, *_ in net.ideal_v], [name for name, *_ in net.norton],
                                       [name for name, *_ in net.isrc], ends)):
        own.update((name, (part.start + j, 1)) for j, name in enumerate(names))
    record = Record(keep, n_steps, {name: j for j, name in enumerate(net.nodes)}, reported(circuit, own),
                    parts[-1].stop)
    volts, i_br, i_ideal, i_norton, i_src, i_line = (record.network[:, part] for part in parts)
    residual = np.zeros(n_steps + 1)
    residual_inf = np.zeros(n_steps + 1)

    v_ext = np.zeros(n + 1)  # last slot is ground
    hist = np.zeros(n_br)
    dynamic = net.is_l | net.is_c
    solve_time = 0.0

    if start == "pscad":
        # Two backward Euler half steps from rest, averaged, form the sample
        # at t = 0. Backward Euler history: inductor i(t - h), capacitor
        # -G v(t - h). Coupled windings share the same block G = (dt/2) L^-1.
        halves = []
        for half in (0, 1):
            inj = np.zeros(n + 1)
            src = np.array([_start_values(wf)[half] for *_, wf in net.isrc], dtype=float)
            for j, (_, pos, neg, _) in enumerate(net.isrc):
                inj[neg] += src[j]
                inj[pos] -= src[j]
            norton_val = np.array([_start_values(wf)[half] / r for _, _, _, wf, r, _ in net.norton],
                                  dtype=float)
            for j, (_, pos, neg, *_) in enumerate(net.norton):
                inj[pos] += norton_val[j]
                inj[neg] -= norton_val[j]
            rhs = inj.copy()
            np.add.at(rhs, net.br_a, -hist)
            np.add.at(rhs, net.br_c, hist)
            v_known = np.array([_start_values(wf)[half] for _, _, wf in net.ideal_v], dtype=float)
            b = rhs[net.unknown]
            if v_known.size:
                b = b - net.g_uk @ v_known
            if not (np.isfinite(inj).all() and np.isfinite(b).all() and np.isfinite(v_known).all()):
                raise ArithmeticError("nonfinite voltage or current input at the start")
            v_u, r, _, elapsed = _solve_step(lin, net.g_uu, b, 0, None, None)
            solve_time += elapsed
            v_ext[net.unknown] = v_u
            v_ext[net.known] = v_known
            v_ext[n] = 0.0
            vb = v_ext[net.br_a] - v_ext[net.br_c]
            conduct = net.conduct(vb)
            ib = conduct + hist
            if not np.isfinite(ib).all():
                raise ArithmeticError("nonfinite branch current at the start")
            i_n = np.array([_checked_current(norton_val[j] - ib[br], name, 0)
                            for j, (name, *_, br) in enumerate(net.norton)], dtype=float)
            i_v = np.zeros(len(net.ideal_v))
            if net.ideal_v:
                leaving = np.zeros(n + 1)
                np.add.at(leaving, net.br_a, ib)
                np.add.at(leaving, net.br_c, -ib)
                if waves is not None:  # nothing has arrived yet
                    leaving += net.lines.into_nodes(net.lines.y @ v_ext[net.lines.nodes])
                for j, (name, k, _) in enumerate(net.ideal_v):
                    i_v[j] = _checked_current(leaving[k] - inj[k], name, 0)
            halves.append((v_ext.copy(), vb, ib, src, i_n, i_v,
                           _relative_residual(r, b), np.max(np.abs(r))))
            hist = np.where(net.is_l, ib, np.where(net.is_c, -conduct, 0.0))
        v0, vb0, ib0, i_src[0], i_norton[0], i_ideal[0] = (
            0.5 * (a + c) for a, c in zip(halves[0][:6], halves[1][:6]))
        if waves is not None:
            ends = v0[net.lines.nodes]
            i_line[0] = net.lines.y @ ends
            waves.record(0, waves.leaving(ends, i_line[0]))
        residual[0] = max(halves[0][6], halves[1][6])
        residual_inf[0] = max(halves[0][7], halves[1][7])

    if start == "steady":
        v0, ib0, (_, emf, i_src[0]), i_ends = steady_sample(
            net, dt, np.where(dynamic, 0.0, net.br_g), waves, Sources(
                net, [wf for *_, wf in net.ideal_v], [wf for _, _, _, wf, _, _ in net.norton],
                [wf for *_, wf in net.isrc]))
        vb0 = v0[net.br_a] - v0[net.br_c]
        leaving = np.zeros(n + 1)  # currents that the ideal sources deliver at their nodes
        np.add.at(leaving, net.br_a, ib0)
        np.add.at(leaving, net.br_c, -ib0)
        for j, (_, pos, neg, _, r, br) in enumerate(net.norton):
            i_norton[0, j] = emf[j] / r - ib0[br]
            leaving[pos] -= emf[j] / r
            leaving[neg] += emf[j] / r
        for j, (_, pos, neg, _) in enumerate(net.isrc):
            leaving[pos] += i_src[0, j]
            leaving[neg] -= i_src[0, j]
        if waves is not None:
            i_line[0] = i_ends
            leaving += net.lines.into_nodes(i_ends)
        i_ideal[0] = leaving[net.known]

    if start != "rest":
        volts[0], i_br[0] = v0[:n], ib0
        # Trapezoidal history from this sample, as at every later step.
        conduct = net.conduct(vb0)
        hist = np.zeros(n_br)
        np.add(ib0, conduct, out=hist, where=dynamic)
        np.negative(hist, out=hist, where=net.is_c)

    for step in range(1, n_steps + 1):
        tk, row = t[step], record.row(step)
        inj = np.zeros(n + 1)  # independent injections (current and Norton sources)
        for j, (_, pos, neg, wf) in enumerate(net.isrc):
            val = wf(tk)
            i_src[row, j] = val
            inj[neg] += val
            inj[pos] -= val
        norton_val = np.zeros(len(net.norton))
        for j, (_, pos, neg, wf, r, _) in enumerate(net.norton):
            val = wf(tk) / r
            norton_val[j] = val
            inj[pos] += val
            inj[neg] -= val

        rhs = inj.copy()
        np.add.at(rhs, net.br_a, -hist)
        np.add.at(rhs, net.br_c, hist)
        if waves is not None:
            arriving = waves.arriving(step)
            rhs -= net.lines.into_nodes(arriving)

        v_known = np.array([wf(tk) for _, _, wf in net.ideal_v], dtype=float)
        b = rhs[net.unknown]
        if v_known.size:
            b = b - net.g_uk @ v_known

        # The reduced RHS omits injections at prescribed voltage nodes.
        if not (np.isfinite(inj).all() and np.isfinite(b).all() and np.isfinite(v_known).all()):
            raise ArithmeticError(f"nonfinite voltage or current input at step {step}")
        v_u, r, extra, elapsed = _solve_step(lin, net.g_uu, b, step, accuracy, limit)
        solve_time += elapsed
        residual_inf[step] = np.max(np.abs(r))
        if accuracy is not None:
            refinements[step] = extra
        residual[step] = _relative_residual(r, b)

        v_ext[net.unknown] = v_u
        v_ext[net.known] = v_known
        v_ext[n] = 0.0
        vb = v_ext[net.br_a] - v_ext[net.br_c]
        conduct = net.conduct(vb)
        ib = conduct + hist
        if not np.isfinite(ib).all():
            raise ArithmeticError(f"nonfinite branch current at step {step}")
        # Only L and C have history. Doubling a large resistor current can
        # overflow even though its history entry is always zero.
        np.add(ib, conduct, out=hist, where=dynamic)
        np.negative(hist, out=hist, where=net.is_c)
        if waves is not None:
            ends = v_ext[net.lines.nodes]
            i_line[row] = net.lines.y @ ends + arriving
            waves.record(step, waves.leaving(ends, i_line[row]))

        volts[row] = v_ext[:n]
        i_br[row] = ib
        for j, (name, *_, br) in enumerate(net.norton):
            i_norton[row, j] = _checked_current(norton_val[j] - ib[br], name, step)
        if net.ideal_v:
            leaving = np.zeros(n + 1)
            np.add.at(leaving, net.br_a, ib)
            np.add.at(leaving, net.br_c, -ib)
            if waves is not None:
                leaving += net.lines.into_nodes(i_line[row])
            for j, (name, k, _) in enumerate(net.ideal_v):
                i_ideal[row, j] = _checked_current(leaving[k] - inj[k], name, step)

    info = lin.info()
    info["solve_time_s"] = solve_time
    info["prepare_time_s"] = prepare_time
    info["gain_time_s"] = gain_time
    report = None
    if accuracy is not None:
        missed = np.flatnonzero(residual_inf > limit)
        report = VoltageReport(accuracy, gain, limit, gain.peak_ohm * float(residual_inf.max()),
                               refinements, missed)
        if not report.met:
            warnings.warn(
                f"voltage target at {accuracy.node!r} unconfirmed: {missed.size} of {n_steps} "
                f"steps exceeded {limit:.6g} A. Check result.accuracy.unmet_steps.",
                RuntimeWarning, stacklevel=2,
            )
    if info.get("not_converged", 0):
        warnings.warn(
            f"{info['name']}: {info['not_converged']} inner solves did not reach the "
            "requested tolerance; check result.solver and result.residual",
            RuntimeWarning,
            stacklevel=2,
        )
    return SimulationResult(
        t=t,
        residual=residual,
        residual_inf_a=residual_inf,
        accuracy=report,
        solver=info,
        wall_time=time.perf_counter() - t_start,
        **record.results(),
    )
