"""Linear solver backends for the nodal solve at each time step."""

from __future__ import annotations

from .base import LinearSolver, QuantumLinearSolver
from .classical import LUSolver
from .hhl import HHLSolver
from .scaling import DiagonalScaling
from .signed_hhl import SignedHHLSolver
from .dilation import DilationSolver
from .schur import SchurSolver
from .vqls import VQLSSolver
from .feedback import (
    DeadlineShots, FeedbackSolver, FixedShots, IntegralShots, KalmanShots, PredictiveShots,
    SeekingShots, TimeModel, refine, simulate_refinement,
)
from .readout import tomography

_REGISTRY = {"lu": LUSolver, "hhl": HHLSolver, "signed_hhl": SignedHHLSolver, "vqls": VQLSSolver}


def get_solver(spec="lu", **kwargs) -> LinearSolver:
    """Return a solver from a name (``"lu"``, ``"hhl"``, ``"signed_hhl"``, ``"vqls"``) or pass an instance through."""
    if isinstance(spec, LinearSolver):
        if kwargs:
            raise TypeError("set options when you construct the solver instance")
        return spec
    try:
        cls = _REGISTRY[str(spec).lower()]
    except KeyError:
        raise ValueError(
            f"unknown solver {spec!r}; use one of {sorted(_REGISTRY)} or a LinearSolver instance"
        ) from None
    return cls(**kwargs)


__all__ = ["LinearSolver", "QuantumLinearSolver", "LUSolver", "HHLSolver", "VQLSSolver",
           "DiagonalScaling", "SignedHHLSolver", "DilationSolver", "SchurSolver", "get_solver",
           "DeadlineShots", "FeedbackSolver", "FixedShots", "IntegralShots", "KalmanShots",
           "PredictiveShots", "SeekingShots", "TimeModel", "refine", "simulate_refinement",
           "tomography"]
