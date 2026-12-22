"""Iterative refinement as a feedback loop, with finite-shot readout.

Each refinement step is one pass round a feedback loop:

* sensor: the residual ``r = b - A x``, computed exactly on the classical side,
* actuator: one quantum solve on ``r / ||r||``, read out from ``N`` copies of
  the solution state (:func:`qtransient.linsolve.readout.tomography`),
* gain: the step ``alpha`` that minimizes ``||r - alpha A u||`` (the same
  least-squares step the solvers already use to recover the norm), so the
  residual cannot grow,
* controller: picks ``N`` for the next step from the contraction
  ``rho = ||r_new|| / ||r||`` it has measured.

The controllers use the model ``E[rho^2] = theta1 + theta2 / N``: ``theta1`` is
the quantum solver's own error (for HHL, the finite clock register) and
``theta2 / N`` the readout error. The copies spent per unit of ``ln ||r||``
reduction are then ``N / (-0.5 ln(theta1 + theta2 / N))``. For ``theta1 = 0``
this is smallest at ``N = e * theta2``, a contraction of ``exp(-1/2) = 0.61`` per
step, so many cheap steps cost fewer copies than a few accurate ones.

What a controller spends is set by ``unit``. With ``unit="copies"`` it picks
the copies per step, and each copy costs ``1/p`` HHL runs on average, where
``p`` is the post-selection probability for that step's right-hand side. With
``unit="runs"`` it picks the HHL runs per step and keeps whatever copies those
runs give (binomial in ``p``). Since ``p`` changes from step to step, the two
differ: with ``theta1 = 0`` the runs spent per unit of ``ln ||r||`` reduction are
smallest when every step gets the same runs, ``M = e * theta2 / p_g`` with
``p_g`` the geometric mean of ``p``. Fixed copies cost ``p_g / p_h`` times as
many runs at their own optimum, ``p_h`` being the harmonic mean, and the
geometric-mean contraction per step is ``exp(-1/2)`` in both cases.

On hardware a step also costs time whatever its budget: each step solves for
a new right-hand side, so it needs a new state-preparation circuit and a new
job. ``step_cost`` puts that cost in the budget unit (:class:`TimeModel` gives
it in HHL runs), and a controller then minimizes ``(budget + step_cost)`` per
unit of ``ln ||r||`` reduction. With ``theta1 = 0`` the best budget per step is
``B = c / W(c / B0)``, where ``c`` is the step cost, ``B0`` the best budget
without it (``e theta2`` copies or ``e theta2 / p_g`` runs) and ``W`` the
Lambert W function; the contraction per step there is ``exp(-(1 + c / B) / 2)``.
An expensive step therefore calls for a larger budget and a stronger
contraction.

Controllers:

* :class:`FixedShots`: the same budget at every step (open loop).
* :class:`IntegralShots`: integral action on the log of the budget that drives
  the measured contraction to a target, the way the elementary step size
  controller of an ODE solver drives the local error to a tolerance.
* :class:`SeekingShots`: extremum seeking, which moves the budget towards
  the lowest measured spend per unit of progress and needs no model.
* :class:`DeadlineShots`: spends just enough per step to finish within the
  step limit, for problems where a smaller budget is no dearer per unit of
  progress, only slower (IEEE 118: HHL's success rate rises as small budgets
  leave the residual in soft directions).
* :class:`KalmanShots`: a Kalman filter estimates ``theta2`` (and optionally
  ``theta1``) from the measured contractions, and ``N`` is set to the minimum of
  the estimated cost (certainty equivalence), in the manner of a self-tuning
  regulator. With ``theta1 = 0`` and full trust in the latest measurement this
  law is ``N <- e rho^2 N``, which is :class:`IntegralShots` with ``gain = 1``.

:class:`FeedbackSolver` wraps a quantum solver so that
:func:`qtransient.simulate` runs this loop at every time step.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ._encoding import pad
from .base import LinearSolver, QuantumLinearSolver
from .readout import tomography

#: contraction per step that minimizes copies when the solver itself is exact
RHO_TARGET = math.exp(-0.5)


# ------------------------------------------------------------------ time model
@dataclass(frozen=True)
class TimeModel:
    """Wall-clock time of refinement on hardware: ``step_seconds`` per step plus ``run_seconds`` per HHL run.

    ``step_seconds`` is what a step costs whatever its budget: a new
    state-preparation circuit for ``r / ||r||``, a new job, the classical
    residual update. ``run_seconds`` is one execution of the HHL circuit,
    reset delay included, and is charged for every run, failed post-selections
    included. :attr:`step_cost` is the step time counted in HHL runs; give it
    as ``step_cost`` to a controller with ``unit="runs"`` and the controller
    minimizes time instead of runs.
    """

    step_seconds: float
    run_seconds: float

    def __post_init__(self) -> None:
        if not (self.step_seconds >= 0.0 and self.run_seconds > 0.0):
            raise ValueError("need step_seconds >= 0 and run_seconds > 0")

    @property
    def step_cost(self) -> float:
        """Time of one step in HHL runs, ``step_seconds / run_seconds``."""
        return self.step_seconds / self.run_seconds

    def seconds(self, steps: float, runs: float) -> float:
        """Time of ``steps`` refinement steps that used ``runs`` HHL runs in all."""
        return float(steps) * self.step_seconds + float(runs) * self.run_seconds

    @classmethod
    def ibm_estimate(cls, circuit_seconds: float = 100e-6, rep_delay: float = 250e-6,
                     job_seconds: float = 2.0) -> "TimeModel":
        """IBM Quantum's estimate of a job's QPU time: about 2 s of overhead per
        sub-job, plus ``rep_delay + circuit length`` per shot. The default
        ``rep_delay`` is 250 us on most IBM backends and a typical circuit lasts
        50 to 100 us (IBM Quantum documentation, "Estimate job run time"). An
        HHL circuit is deeper than a typical one: give ``circuit_seconds`` from
        its schedule where you have it."""
        return cls(step_seconds=float(job_seconds), run_seconds=float(rep_delay) + float(circuit_seconds))


# ----------------------------------------------------------------- controllers
class ShotController(ABC):
    """Chooses the budget of each refinement step.

    The budget is copies of the solution state (``unit="copies"``) or HHL runs
    (``unit="runs"``); ``copies_min`` and ``copies_max`` bound it in that unit.
    ``step_cost`` is the fixed cost of a step in the same unit; controllers
    that optimize (all but :class:`FixedShots`) minimize ``budget + step_cost``
    per unit of progress.
    """

    name = "base"

    def __init__(self, copies_min: int = 2, copies_max: int = 10**13, unit: str = "copies",
                 step_cost: float = 0.0) -> None:
        if copies_min < 2 or copies_max < copies_min:
            raise ValueError("need 2 <= copies_min <= copies_max")
        if unit not in ("copies", "runs"):
            raise ValueError('unit must be "copies" or "runs"')
        if not step_cost >= 0.0:
            raise ValueError("step_cost must be >= 0")
        self.copies_min = int(copies_min)
        self.copies_max = int(copies_max)
        self.unit = unit
        self.step_cost = float(step_cost)

    def _clip(self, n: float) -> int:
        return int(min(self.copies_max, max(self.copies_min, round(n))))

    @abstractmethod
    def next_budget(self) -> int:
        """Copies or runs (``unit``) for the next step."""

    def next_copies(self) -> int:
        """Earlier name, kept as an alias; same as :meth:`next_budget`."""
        return self.next_budget()

    def update(self, budget: int, ratio: float, *, copies: int | None = None, runs: float | None = None) -> None:
        """Report the contraction ``||r_new|| / ||r||`` that a step with this budget gave,
        and the copies and HHL runs it used."""

    def begin(self, rel_residual: float, tol: float, max_steps: int) -> None:
        """Called by :func:`refine` before each solve with the starting relative
        residual, the tolerance and the step limit. Only :class:`DeadlineShots`
        uses it."""

    def describe(self) -> dict:
        return {"controller": self.name, "unit": self.unit}


class FixedShots(ShotController):
    """Open loop: the same budget, ``copies`` copies or runs (``unit``), at every step."""

    name = "fixed"

    def __init__(self, copies: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.copies = self._clip(copies)

    def next_budget(self) -> int:
        return self.copies

    def describe(self) -> dict:
        return {"controller": self.name, "unit": self.unit, "budget": self.copies}


class IntegralShots(ShotController):
    """Integral control of the log of the budget on the measured contraction.

    ``ln N <- ln N + 2 gain (ln rho - ln target_N)``, with the change limited to
    a factor ``max_change`` per step. With ``rho`` proportional to ``N^-1/2``,
    ``gain = 1`` would reach the target in one step; a smaller gain averages
    the noisy measurements. Without the solver's own error the target
    ``exp(-1/2)`` is the optimal geometric-mean contraction for either unit
    (module docstring), so the same law works on copies and on runs.

    With a step cost the target depends on the budget just used:
    ``ln target_N = ln target - step_cost / (2 N)``. That is the stationary
    condition of ``(N + step_cost) / (-ln rho)`` when ``rho^2`` is proportional
    to ``1 / N``, so the loop settles at ``N = c / W(c / N0)`` (module
    docstring) without knowing ``theta2`` or ``p``. The error then moves by
    ``-(1 + step_cost / N) / 2`` per unit of ``ln N`` instead of ``-1/2``, so
    the gain is divided by ``1 + step_cost / N``; without that the loop would
    oscillate at the default gain once ``step_cost / N`` passes 3. The law assumes the solver's own
    error is small next to the readout error; where it is not, the target asks
    for more contraction than is worth buying, and :class:`KalmanShots` with
    ``estimate_floor=True`` or :class:`SeekingShots` fit better.
    """

    name = "integral"

    def __init__(
        self,
        first: int,
        target: float = RHO_TARGET,
        gain: float = 0.5,
        max_change: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if not 0.0 < target < 1.0:
            raise ValueError("target must be in (0, 1)")
        if gain <= 0.0 or max_change <= 1.0:
            raise ValueError("need gain > 0 and max_change > 1")
        self.target = float(target)
        self.gain = float(gain)
        self.max_change = float(max_change)
        self.log_n = math.log(self._clip(first))

    def next_budget(self) -> int:
        return self._clip(math.exp(self.log_n))

    def target_log(self, budget: float) -> float:
        """``ln`` of the contraction aimed at after a step with this budget."""
        return math.log(self.target) - 0.5 * self.step_cost / float(budget)

    def update(self, budget: int, ratio: float, *, copies: int | None = None, runs: float | None = None) -> None:
        err = math.log(max(float(ratio), 1e-300)) - self.target_log(budget)
        lim = math.log(self.max_change)
        step = min(lim, max(-lim, 2.0 * self.gain * err / (1.0 + self.step_cost / float(budget))))
        lo, hi = math.log(self.copies_min), math.log(self.copies_max)
        self.log_n = min(hi, max(lo, math.log(budget) + step))

    def describe(self) -> dict:
        return {"controller": self.name, "unit": self.unit, "target": self.target, "gain": self.gain,
                "step_cost": self.step_cost, "budget_now": self.next_budget()}


class SeekingShots(ShotController):
    """Extremum seeking on the log of the budget: minimizes the measured cost per unit of progress.

    The budget alternates between ``center * amplitude`` and
    ``center / amplitude`` in blocks of ``block`` steps. After each pair of
    blocks the center moves by a factor ``step`` towards the block that spent
    less per unit of ``ln ||r||`` reduction, counting the budget unit (copies or
    runs) plus ``step_cost`` for every step. If neither block made progress the
    center grows by ``jump``. No model of the readout or of the post-selection
    probability is used, so it also works where they depend on the budget.
    It is a local search: where the cost has more than one minimum over the
    budget, it settles in the one it starts near.
    """

    name = "seeking"

    def __init__(
        self,
        first: int,
        block: int = 8,
        amplitude: float = 1.5,
        step: float = 1.3,
        jump: float = 2.0,
        step_cost: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(step_cost=step_cost, **kwargs)
        if block < 1 or amplitude <= 1.0 or step <= 1.0 or jump <= 1.0:
            raise ValueError("need block >= 1 and amplitude, step and jump > 1")
        self.block = int(block)
        self.log_a, self.log_s, self.log_j = math.log(amplitude), math.log(step), math.log(jump)
        self.log_c = math.log(self._clip(first))
        self._sign, self._count = 1, 0
        self._acc = {1: [0.0, 0.0], -1: [0.0, 0.0]}
        self.centers: list[float] = []

    def next_budget(self) -> int:
        return self._clip(math.exp(self.log_c + self._sign * self.log_a))

    def update(self, budget: int, ratio: float, *, copies: int | None = None, runs: float | None = None) -> None:
        spent = float(runs) if (self.unit == "runs" and runs is not None) else float(budget)
        acc = self._acc[self._sign]
        acc[0] += spent + self.step_cost
        acc[1] += -math.log(min(max(float(ratio), 1e-300), 1.0))
        self._count += 1
        if self._count < self.block:
            return
        self._count = 0
        if self._sign == 1:
            self._sign = -1
            return
        self._sign = 1
        (cost_hi, gain_hi), (cost_lo, gain_lo) = self._acc[1], self._acc[-1]
        j_hi = cost_hi / gain_hi if gain_hi > 0.0 else math.inf
        j_lo = cost_lo / gain_lo if gain_lo > 0.0 else math.inf
        if math.isinf(j_hi) and math.isinf(j_lo):
            self.log_c += self.log_j
        elif j_hi < j_lo:
            self.log_c += self.log_s
        else:
            self.log_c -= self.log_s
        self.log_c = min(math.log(self.copies_max), max(math.log(self.copies_min), self.log_c))
        self._acc = {1: [0.0, 0.0], -1: [0.0, 0.0]}
        self.centers.append(math.exp(self.log_c))

    def describe(self) -> dict:
        return {"controller": self.name, "unit": self.unit, "budget_now": self._clip(math.exp(self.log_c)),
                "step_cost": self.step_cost}


class DeadlineShots(ShotController):
    """Spends just enough per step to finish within the step limit.

    Where the residual drifts into directions that HHL post-selects more
    often, a smaller budget per step is no dearer per unit of progress: on
    IEEE 118 the HHL runs per unit of ``ln ||r||`` reduction keep falling as
    the budget shrinks, down to budgets that no longer finish within the step
    limit (README). The cheapest plan there uses the steps it is allowed. This
    controller aims each step at the progress the rest of the solve needs,

        ``L* = (1 + margin) ln(||r|| / (tol ||b||)) / steps_left``,

    raised to ``step_cost / (2 N)`` where steps cost time (the step-cost part
    of the :class:`IntegralShots` target). ``min_copies`` (default 0, off) is
    a floor on the copies per step; with ``unit="runs"`` it becomes
    ``min_copies / p`` runs, where ``p`` is learned from the copies the steps
    get (exponential averages of copies and runs, weight ``p_weight``). On the
    line and IEEE 118 the floor did not help (README), so it is off unless set.

    The budget follows ``L*`` by integral action on ``ln N``: the change per
    step is ``gain (L* - L) / max(L*, L)``, at most a factor ``max_change``,
    where ``L = -ln rho`` is the progress the step made. :func:`refine` passes
    the starting residual, ``tol`` and ``max_steps`` through :meth:`begin`;
    without that the target is the step-cost part alone, and with neither the
    budget falls to the floor.
    """

    name = "deadline"

    def __init__(
        self,
        first: int,
        min_copies: float = 0.0,
        margin: float = 0.25,
        gain: float = 0.5,
        max_change: float = 2.0,
        p_weight: float = 0.3,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if margin < 0.0 or gain <= 0.0 or max_change <= 1.0 or not 0.0 < p_weight <= 1.0:
            raise ValueError("need margin >= 0, gain > 0, max_change > 1 and 0 < p_weight <= 1")
        if min_copies < 0.0:
            raise ValueError("min_copies must be >= 0")
        self.min_copies = float(min_copies)
        self.margin = float(margin)
        self.gain = float(gain)
        self.max_change = float(max_change)
        self.p_weight = float(p_weight)
        self.log_n = math.log(self._clip(first))
        self.target: float | None = None
        self._res: float | None = None
        self._tol = 0.0
        self._left = 0
        self._copies_avg: float | None = None
        self._runs_avg: float | None = None

    def begin(self, rel_residual: float, tol: float, max_steps: int) -> None:
        self._res, self._tol, self._left = float(rel_residual), float(tol), int(max_steps)

    @property
    def success_rate(self) -> float | None:
        """Learned copies per HHL run (``unit="runs"`` only), or None before any copy."""
        if not self._copies_avg or not self._runs_avg:
            return None
        return self._copies_avg / self._runs_avg

    def floor(self) -> float:
        """Smallest budget the controller spends: ``min_copies`` in the budget unit."""
        if self.unit == "runs":
            p = self.success_rate
            return self.min_copies / p if p else 0.0
        return self.min_copies

    def next_budget(self) -> int:
        return self._clip(max(math.exp(self.log_n), self.floor()))

    def update(self, budget: int, ratio: float, *, copies: int | None = None, runs: float | None = None) -> None:
        ratio = min(max(float(ratio), 1e-300), 1.0)
        L = -math.log(ratio)
        if self.unit == "runs" and runs:
            w, c, r = self.p_weight, float(copies or 0), float(runs)
            self._copies_avg = c if self._copies_avg is None else (1.0 - w) * self._copies_avg + w * c
            self._runs_avg = r if self._runs_avg is None else (1.0 - w) * self._runs_avg + w * r
        need = 0.0
        if self._res is not None:
            self._res *= ratio
            self._left -= 1
            need = (1.0 + self.margin) * math.log(max(self._res / self._tol, 1.0)) / max(self._left, 1)
        target = max(need, 0.5 * self.step_cost / float(budget))
        lim = math.log(self.max_change)
        step = -lim if target <= 0.0 else self.gain * (target - L) / max(target, L)
        lo, hi = math.log(self.copies_min), math.log(self.copies_max)
        self.log_n = min(hi, max(lo, math.log(budget) + min(lim, max(-lim, step))))
        self.target = target

    def describe(self) -> dict:
        out = {"controller": self.name, "unit": self.unit, "step_cost": self.step_cost,
               "min_copies": self.min_copies, "budget_now": self.next_budget()}
        if self.success_rate is not None:
            out["success_rate"] = self.success_rate
        if self.target is not None:
            out["target"] = self.target
        return out


def budget_with_step_cost(b0: float, step_cost: float) -> float:
    """Best budget per step when every step also costs ``step_cost``.

    ``b0`` is the best budget without the step cost (``e theta2`` copies or
    ``e theta2 / p_g`` runs). Returns ``c / W(c / b0)``, exact when the solver
    has no error of its own (module docstring); for a first guess before any
    measurement, ``b0 = e * dim`` is the guess :class:`KalmanShots` uses.
    """
    if not (b0 > 0.0 and step_cost >= 0.0):
        raise ValueError("need b0 > 0 and step_cost >= 0")
    if step_cost == 0.0:
        return float(b0)
    from scipy.special import lambertw

    return float(step_cost / lambertw(step_cost / b0).real)


def optimal_copies(theta1: float, theta2: float, overhead: float = 0.0, copies_min: int = 2,
                   copies_max: int = 10**13) -> float:
    """Copies per step that minimize ``(N + overhead) / (-0.5 ln(theta1 + theta2 / N))``.

    Grid search over a log grid (2.3 % spacing). Returns ``copies_max`` when no
    ``N`` in range gives a contraction below 1.
    """
    grid = np.geomspace(copies_min, copies_max, 1200)
    v = theta1 + theta2 / grid
    ok = v < 1.0
    if not np.any(ok):
        return float(copies_max)
    cost = (grid[ok] + overhead) / (-0.5 * np.log(v[ok]))
    return float(grid[ok][np.argmin(cost)])


class KalmanShots(ShotController):
    """Self-tuning shot control: Kalman filter on the contraction model plus the cost-optimal law.

    State ``theta = (theta1, theta2)`` follows a random walk; each step gives the
    measurement ``y = rho^2 = [1, 1/N] . theta + v``. By default only the readout
    coefficient ``theta2`` is estimated and the solver's own error ``theta1`` is
    held at ``floor`` (0 unless you know better, for example from one solve with
    exact readout); ``estimate_floor=True`` estimates both. The measurement noise has
    standard deviation ``meas_rel_std`` times the predicted ``y``. The filter
    starts from the first step that gives ``rho^2 <= saturation``, with
    ``theta = (0, rho^2 N)`` and a 100 % standard deviation on ``theta2``, so no
    prior scale has to be guessed; until then it uses ``first`` copies. After
    each update ``N = optimal_copies(theta)``, multiplied alternately by
    ``1 + dither`` and ``1 / (1 + dither)`` so that ``1/N`` keeps varying and
    both parameters stay identifiable. A step with ``rho^2 > saturation`` lies
    outside the model (the residual barely moved); the filter skips it and the
    next step uses ``boost`` times as many copies, like a rejected step in an
    ODE solver.

    With ``unit="runs"`` the filter still learns ``theta`` from the copies each
    step actually got, and an exponential average (weight ``p_weight``) of the
    log success rate ``copies / runs`` estimates ``ln p_g``; the budget is then
    ``optimal_copies(theta) / p_g`` runs. A step with fewer than 2 copies counts
    as saturated.

    ``step_cost`` (earlier name ``overhead``) is the fixed cost of a step in the
    budget unit; in runs it is worth ``step_cost * p_g`` copies, which is what
    the law passes to :func:`optimal_copies`.
    """

    name = "kalman"

    def __init__(
        self,
        dim: int,
        first: int | None = None,
        floor: float = 0.0,
        estimate_floor: bool = False,
        overhead: float | None = None,
        meas_rel_std: float = 1.0,
        drift: float = 0.02,
        dither: float = 0.25,
        saturation: float = 0.8,
        boost: float = 4.0,
        p_weight: float = 0.3,
        **kwargs,
    ) -> None:
        if overhead is not None:
            if "step_cost" in kwargs:
                raise ValueError("give step_cost or overhead (its earlier name), not both")
            kwargs["step_cost"] = overhead
        super().__init__(**kwargs)
        if not 0.0 <= floor < 1.0:
            raise ValueError("floor must be in [0, 1)")
        self.floor = float(floor)
        self.estimate_floor = bool(estimate_floor)
        self.meas_rel_std = float(meas_rel_std)
        self.drift = float(drift)
        self.dither = float(dither)
        self.saturation = float(saturation)
        self.boost = float(boost)
        if not 0.0 < p_weight <= 1.0:
            raise ValueError("p_weight must be in (0, 1]")
        self.p_weight = float(p_weight)
        self.log_p: float | None = None
        # until the first usable measurement: e * dim copies, the optimum for an
        # exact solver whose readout error is about dim / N
        self.first = self._clip(math.e * dim if first is None else first)
        self.theta: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self._flip = 1
        self._pending: float | None = None
        self.history: list[tuple[int, float, float, float]] = []

    @property
    def overhead(self) -> float:
        """Earlier name for :attr:`step_cost`."""
        return self.step_cost

    def _law(self) -> float:
        if self.unit == "runs":
            p = math.exp(self.log_p if self.log_p is not None else 0.0)
            n = optimal_copies(self.theta[0], self.theta[1], self.step_cost * p, self.copies_min, self.copies_max)
            return n / p
        return optimal_copies(self.theta[0], self.theta[1], self.step_cost, self.copies_min, self.copies_max)

    def next_budget(self) -> int:
        if self._pending is not None:
            n, self._pending = self._pending, None
            return self._clip(n)
        if self.theta is None:
            return self.first
        n = self._law()
        if self.dither > 0.0:
            n = n * (1.0 + self.dither) if self._flip > 0 else n / (1.0 + self.dither)
            self._flip = -self._flip
        return self._clip(n)

    def update(self, budget: int, ratio: float, *, copies: int | None = None, runs: float | None = None) -> None:
        if self.unit == "copies" or copies is None:
            copies = budget
        if self.unit == "runs" and copies >= 2:
            obs = math.log(copies / float(budget))
            self.log_p = obs if self.log_p is None else (1.0 - self.p_weight) * self.log_p + self.p_weight * obs
        y = float(ratio) ** 2
        if y > self.saturation or copies < 2:
            self._pending = self.boost * budget
            if self.theta is None:
                self.first = self._clip(self.boost * budget)
        elif self.theta is None:
            th2 = max((y - self.floor) * copies, 1e-12)
            self.theta = np.array([self.floor, th2])
            self.P = np.diag([0.1**2 if self.estimate_floor else 0.0, th2**2])
        else:
            phi = np.array([1.0, 1.0 / copies])
            q1 = 1e-3**2 if self.estimate_floor else 0.0
            P = self.P + np.diag([q1, (self.drift * self.theta[1]) ** 2])
            y_hat = float(phi @ self.theta)
            R = (self.meas_rel_std * max(y_hat, 1e-15)) ** 2
            S = float(phi @ P @ phi) + R
            K = (P @ phi) / S
            self.theta = self.theta + K * (y - y_hat)
            self.P = P - np.outer(K, phi @ P)
            self.theta = np.maximum(self.theta, [0.0, 1e-12])
            if not self.estimate_floor:
                self.theta[0] = self.floor
        th = (np.nan, np.nan) if self.theta is None else self.theta
        self.history.append((int(budget), float(ratio), float(th[0]), float(th[1])))

    def describe(self) -> dict:
        if self.theta is None:
            return {"controller": self.name, "unit": self.unit, "step_cost": self.step_cost,
                    "budget_now": self.first}
        out = {
            "controller": self.name,
            "unit": self.unit,
            "step_cost": self.step_cost,
            "theta1": float(self.theta[0]),
            "theta2": float(self.theta[1]),
            "budget_now": self._clip(self._law()),
        }
        if self.unit == "runs" and self.log_p is not None:
            out["p_geometric_mean"] = math.exp(self.log_p)
        return out


# ------------------------------------------------------------- refinement loop
@dataclass
class RefineResult:
    """Outcome of :func:`refine`. Arrays have one entry per refinement step
    (``rel_residual`` one more, for the start)."""

    x: np.ndarray
    rel_residual: np.ndarray
    copies: np.ndarray
    success_probability: np.ndarray
    converged: bool
    runs: np.ndarray | None = None

    @property
    def steps(self) -> int:
        return int(self.copies.size)

    @property
    def total_copies(self) -> int:
        return int(self.copies.sum())

    @property
    def total_runs(self) -> float:
        """HHL runs, failed post-selections included. A copy-based step counts its
        expected runs, copies / success probability; a run-based step its runs."""
        if self.copies.size == 0:
            return 0.0
        if self.runs is not None:
            return float(np.sum(self.runs))
        return float(np.sum(self.copies / self.success_probability))

    @property
    def expected_shots(self) -> float:
        """Earlier name, kept as an alias; same as :attr:`total_runs`."""
        return self.total_runs

    def seconds(self, model: TimeModel) -> float:
        """Wall-clock time of this refinement under ``model``."""
        return model.seconds(self.steps, self.total_runs)


def solver_state(solver: QuantumLinearSolver) -> Callable[[np.ndarray], tuple[np.ndarray, float]]:
    """``rhat -> (|x>, success probability)`` for a prepared quantum solver (padded vectors)."""
    if solver.encoding is None:
        raise RuntimeError("call solver.prepare(A) first")

    def state(rhat: np.ndarray) -> tuple[np.ndarray, float]:
        u = solver._solve_state(rhat)
        probs = solver._stats.get("success_probability") or [1.0]
        return u, float(probs[-1])

    return state


def refine(
    A: np.ndarray,
    b: np.ndarray,
    state: Callable[[np.ndarray], tuple[np.ndarray, float]],
    controller: ShotController,
    *,
    tol: float = 1e-8,
    max_steps: int = 1000,
    x0: np.ndarray | None = None,
    rng=None,
    readout: Callable = tomography,
) -> RefineResult:
    """Refine ``x`` until ``||b - A x|| <= tol ||b||`` or ``max_steps`` steps.

    ``state(r / ||r||)`` returns the solver's unit solution state and its
    post-selection probability ``p``; ``readout(state, copies, rng)`` turns it
    into the estimate used for the update. With a copy-based controller each
    step reads out its budget of copies and is charged ``copies / p`` runs; with
    a run-based one it is charged its budget of runs and gets a binomial number
    of copies. A step with fewer than 2 copies leaves ``x`` unchanged.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    rng = np.random.default_rng(rng)
    nb = float(np.linalg.norm(b))
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float).ravel()
    if nb == 0.0:
        return RefineResult(np.zeros_like(b), np.array([0.0]), np.zeros(0, dtype=np.int64), np.zeros(0), True,
                            np.zeros(0))
    by_runs = getattr(controller, "unit", "copies") == "runs"
    r = b - A @ x
    nr = float(np.linalg.norm(r))
    if hasattr(controller, "begin"):
        controller.begin(nr / nb, tol, max_steps)
    res, cop, ps, rns = [nr / nb], [], [], []
    while nr > tol * nb and len(cop) < max_steps:
        budget = int(controller.next_budget())
        u, p = state(r / nr)
        if by_runs:
            runs = float(budget)
            n = int(rng.binomial(budget, min(max(p, 0.0), 1.0)))
        else:
            n = budget
            runs = n / p
        if n >= 2:
            uh = readout(u, n, rng)
            au = A @ uh
            den = float(au @ au)
            if den > 0.0:
                x = x + (float(r @ au) / den) * uh
            r_new = b - A @ x
            nr_new = float(np.linalg.norm(r_new))
        else:
            r_new, nr_new = r, nr
        controller.update(budget, nr_new / nr, copies=n, runs=runs)
        r, nr = r_new, nr_new
        res.append(nr / nb)
        cop.append(n)
        ps.append(p)
        rns.append(runs)
    return RefineResult(x, np.array(res), np.array(cop, dtype=np.int64), np.array(ps), nr <= tol * nb,
                        np.array(rns))


# ------------------------------------------------------------ solver for EMT
class FeedbackSolver(LinearSolver):
    """Quantum solver with finite-shot readout and controller-driven refinement.

    Parameters
    ----------
    solver : QuantumLinearSolver
        Supplies the solution state, for example ``HHLSolver(clock_qubits=5)``.
        Its own ``refine_iters`` is not used.
    controller : ShotController
        Picks the copies per step. It keeps its state from one time step to the
        next, so what it learns early is reused.
    tol : float
        Each solve stops at ``||b - A x|| <= tol ||b||``.
    max_steps : int
        Refinement steps allowed per solve.
    warm_start : bool
        Start each solve from ``2 x[n-1] - x[n-2]`` (linear extrapolation of the
        last two solutions) instead of zero.
    seed : int, optional
        Seed for the readout samples.
    readout : callable
        ``readout(state, copies, rng)``; defaults to :func:`tomography`.
    time_model : TimeModel, optional
        If given, :meth:`info` also reports the wall-clock time in seconds. It
        does not change the controller: give it ``step_cost=time_model.step_cost``
        for that.
    """

    name = "feedback"

    def __init__(
        self,
        solver: QuantumLinearSolver,
        controller: ShotController,
        tol: float = 1e-8,
        max_steps: int = 1000,
        warm_start: bool = True,
        seed: int | None = None,
        readout: Callable = tomography,
        time_model: TimeModel | None = None,
    ) -> None:
        if not isinstance(solver, QuantumLinearSolver):
            raise TypeError("solver must be a QuantumLinearSolver (HHLSolver or VQLSSolver)")
        if tol <= 0.0:
            raise ValueError("tol must be > 0")
        self.solver = solver
        self.controller = controller
        self.tol = float(tol)
        self.max_steps = int(max_steps)
        self.warm_start = bool(warm_start)
        self.seed = seed
        self.readout = readout
        self.time_model = time_model
        self._reset()

    def _reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._last: list[np.ndarray] = []
        self.records: list[RefineResult] = []

    def prepare(self, A: Any) -> None:
        self.solver.prepare(A)
        self._state = solver_state(self.solver)
        self._reset()

    def solve(self, b: np.ndarray) -> np.ndarray:
        enc = self.solver.encoding
        if enc is None:
            raise RuntimeError("call prepare(A) before solve(b)")
        b = np.asarray(b, dtype=float).ravel()
        if b.size != enc.n:
            raise ValueError(f"b has {b.size} entries, matrix has {enc.n} rows")
        x0 = None
        if self.warm_start and self._last:
            x0 = self._last[-1] if len(self._last) == 1 else 2.0 * self._last[-1] - self._last[-2]
        out = refine(enc.matrix, pad(b, enc.dim), self._state, self.controller, tol=self.tol,
                     max_steps=self.max_steps, x0=x0, rng=self._rng, readout=self.readout)
        self._last = (self._last + [out.x])[-2:]
        self.records.append(out)
        return out.x[: enc.n]

    def info(self) -> dict:
        out: dict[str, Any] = {"name": self.name, "base": self.solver.info(), "tol": self.tol,
                               "warm_start": self.warm_start}
        out.update(self.controller.describe())
        rec = self.records
        if rec:
            steps = np.array([r.steps for r in rec])
            out.update(
                solves=len(rec),
                quantum_calls=int(steps.sum()),
                steps_mean=float(steps.mean()),
                steps_max=int(steps.max()),
                copies=int(sum(r.total_copies for r in rec)),
                hhl_runs=float(sum(r.total_runs for r in rec)),
                expected_shots=float(sum(r.total_runs for r in rec)),
                unconverged=int(sum(not r.converged for r in rec)),
            )
            if self.time_model is not None:
                out["seconds"] = float(sum(r.seconds(self.time_model) for r in rec))
        return out
