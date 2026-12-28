"""One-bit assignment correction using a pair of finite calibration samples."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

from scipy.special import betaincinv


def _integer(name, value, lower):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")
    return int(value)


@dataclass(frozen=True)
class MitigatedEstimate:
    """Signed estimates in the units of the supplied scale.

    A resolved calibration has strictly positive contrast throughout the
    confidence box. Otherwise the corrected value and interval are absent.
    A resolved result with no interval indicates an empty physical confidence
    set. The point estimate is never clipped to the physical range.
    """

    raw_value: float
    contrast: float
    resolved: bool
    value: float | None
    ci95: tuple[float, float] | None


def _bounds(zeros: int, shots: int) -> tuple[float, float]:
    """Clopper-Pearson limits with 5% error split over three pairs of tails."""
    tail = 0.05 / 6
    ones = shots - zeros
    low = 0.0 if zeros == 0 else float(betaincinv(zeros, ones + 1, tail))
    high = 1.0 if ones == 0 else float(betaincinv(zeros + 1, ones, 1 - tail))
    if not 0.0 <= low <= high <= 1.0:
        raise ArithmeticError("invalid binomial limits")
    return low, high


def mitigate_readout(
    zeros: int, shots: int, *, zero_given_zero: int, zero_given_one: int,
    calibration_shots: int, scale: float = 1.0,
) -> MitigatedEstimate:
    """Correct a signed one-bit signal using calibration on the measured qubit.

    Supply observed zero counts for the signal and for preparations of zero
    and one. Each calibration uses `calibration_shots` trials. For calibration
    zero probabilities a and b, the observed zero probability q is modeled
    as b + (a - b) p. The corrected signal is scale times (2 p - 1).

    The interval projects a simultaneous 95% Bonferroni confidence box for
    the three binomial probabilities. It assumes a stable assignment channel,
    accurate calibration states and independent identical shots per circuit.
    It does not cover gate errors, state preparation bias or drift. Coverage
    applies per signal, counting unresolved calibrations as uninformative,
    and does not hold conditionally on selecting only resolved results.
    """
    shots = _integer("shots", shots, 1)
    calibration_shots = _integer("calibration_shots", calibration_shots, 1)
    zeros = _integer("zeros", zeros, 0)
    zero_given_zero = _integer("zero_given_zero", zero_given_zero, 0)
    zero_given_one = _integer("zero_given_one", zero_given_one, 0)
    if zeros > shots or max(zero_given_zero, zero_given_one) > calibration_shots:
        raise ValueError("zero counts cannot exceed the corresponding shots")
    # Beta quantiles require individual counts and their neighbours as doubles.
    if max(shots, calibration_shots) >= 2**53:
        raise ValueError("shot counts are too large for exact floating-point conversion")
    if isinstance(scale, bool) or not isinstance(scale, Real):
        raise ValueError("scale must be positive and finite")
    try:
        scale = float(scale)
    except OverflowError as exc:
        raise ValueError("scale is outside the floating-point range") from exc
    if not isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")

    raw = scale * ((2 * zeros - shots) / shots)
    difference = zero_given_zero - zero_given_one
    contrast = difference / calibration_shots
    a_low, a_high = _bounds(zero_given_zero, calibration_shots)
    b_low, b_high = _bounds(zero_given_one, calibration_shots)
    if a_low <= b_high:
        return MitigatedEstimate(raw, contrast, False, None, None)

    # Form the signed numerator in integer arithmetic to avoid cancellation.
    numerator = 2 * zeros * calibration_shots - shots * (zero_given_zero + zero_given_one)
    value = scale * (numerator / (shots * difference))
    if not isfinite(value):
        raise ValueError("corrected value is outside the floating-point range")

    # For a physical p, q lies between b_low + p(a_low - b_low) and
    # b_high + p(a_high - b_high). Require overlap with the observed q limits.
    q_low, q_high = _bounds(zeros, shots)
    low = max(0.0, (q_low - b_high) / (a_high - b_high))
    high = min(1.0, (q_high - b_low) / (a_low - b_low))
    interval = None if low > high else (scale * (2 * low - 1), scale * (2 * high - 1))
    return MitigatedEstimate(raw, contrast, True, value, interval)
