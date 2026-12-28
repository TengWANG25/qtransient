"""Finite-shot assignment correction and calibration uncertainty."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.stats import binom, binomtest

from qtransient.mitigation import mitigate_readout


@pytest.mark.parametrize("zeros, raw, corrected", [(145, 1.35, 1.5), (75, -0.75, -1.5)])
def test_asymmetric_calibration(zeros, raw, corrected):
    # p = 0.75 or 0.25. The assignments give q = 0.2 + 0.7 p.
    result = mitigate_readout(np.int64(zeros), 200, zero_given_zero=900, zero_given_one=200,
                              calibration_shots=1000, scale=3)
    assert result.resolved
    assert result.contrast == pytest.approx(0.7)
    assert result.raw_value == pytest.approx(raw)
    assert result.value == pytest.approx(corrected)
    with pytest.raises(FrozenInstanceError):
        result.value = 1

    # Independent calculation with SciPy's binomial test inversion.
    def limits(k, n):
        return binomtest(k, n).proportion_ci(confidence_level=1 - 0.05 / 3, method="exact")

    q, a, b = limits(zeros, 200), limits(900, 1000), limits(200, 1000)
    lower_p = (q.low - b.high) / (a.high - b.high)
    upper_p = (q.high - b.low) / (a.low - b.low)
    assert result.ci95 == pytest.approx((3 * (2 * lower_p - 1), 3 * (2 * upper_p - 1)))


def test_exact_boundary_counts_include_finite_calibration_uncertainty():
    def estimate(zeros, n):
        return mitigate_readout(zeros, 100, zero_given_zero=n, zero_given_one=0,
                                calibration_shots=n)

    upper_p = (1 - (0.05 / 6)**(1 / 100)) / (0.05 / 6)**(1 / 30)
    lo = estimate(0, 30)
    hi = estimate(100, 30)
    assert lo.raw_value == lo.value == -1
    assert hi.raw_value == hi.value == 1
    assert lo.ci95 == pytest.approx((-1, 2 * upper_p - 1))
    assert hi.ci95 == pytest.approx((1 - 2 * upper_p, 1))
    assert estimate(0, 3000).ci95[1] < lo.ci95[1]


@pytest.mark.parametrize("a,b,n", [(50, 50, 100), (51, 49, 100), (0, 100, 100), (1, 0, 1)])
def test_unresolved_calibration_preserves_raw_value(a, b, n):
    result = mitigate_readout(3, 4, zero_given_zero=a, zero_given_one=b, calibration_shots=n)
    assert result.raw_value == 0.5
    assert result.contrast == (a - b) / n
    assert not result.resolved
    assert result.value is result.ci95 is None


@pytest.mark.parametrize("zeros,sign", [(0, -1), (100, 1)])
def test_out_of_range_point_estimate_is_unclipped(zeros, sign):
    result = mitigate_readout(zeros, 100, zero_given_zero=95, zero_given_one=5,
                              calibration_shots=100, scale=2)
    assert result.resolved
    assert result.value == pytest.approx(sign * 2 / 0.9)
    assert result.ci95[0] >= -2 and result.ci95[1] <= 2
    assert sign * 2 in result.ci95

    # With much more data these same proportions conflict with the model.
    result = mitigate_readout(zeros * 100, 10000, zero_given_zero=9500, zero_given_one=500,
                              calibration_shots=10000, scale=2)
    assert result.resolved
    assert result.value == pytest.approx(sign * 2 / 0.9)
    assert result.ci95 is None


def test_coverage_by_exact_enumeration_including_unresolved_calibrations():
    # Enumerate all triples of counts under a fixed asymmetric channel.
    p, a, b = 0.35, 0.98, 0.07
    q = a * p + b * (1 - p)
    signal = binom.pmf(np.arange(10), 9, q)
    prep_zero = binom.pmf(np.arange(17), 16, a)
    prep_one = binom.pmf(np.arange(17), 16, b)
    unresolved = misses = 0.0
    for (k, u, v), mass in np.ndenumerate(np.einsum("i,j,k->ijk", signal, prep_zero, prep_one)):
        result = mitigate_readout(k, 9, zero_given_zero=u, zero_given_one=v,
                                  calibration_shots=16)
        if not result.resolved:
            unresolved += mass
        elif result.ci95 is None or not result.ci95[0] <= 2 * p - 1 <= result.ci95[1]:
            misses += mass
    assert 0 < unresolved < 0.1
    assert 0 < misses <= 0.05


@pytest.mark.parametrize("bad", [
    dict(shots=0), dict(shots=True), dict(shots=1.5), dict(shots=10**400),
    dict(zeros=-1), dict(zeros=11), dict(zeros=4.0), dict(zeros=False),
    dict(calibration_shots=0), dict(calibration_shots=np.inf),
    dict(zero_given_zero=-1), dict(zero_given_zero=101), dict(zero_given_zero="100"),
    dict(zero_given_one=-1), dict(zero_given_one=101), dict(zero_given_one=True),
    dict(scale=0), dict(scale=-1), dict(scale=True), dict(scale=np.nan),
    dict(scale=np.inf), dict(scale="1"), dict(scale=10**400),
    dict(zeros=10, scale=np.finfo(float).max),
])
def test_invalid_counts_scales_and_overflow(bad):
    options = dict(zeros=8, shots=10, zero_given_zero=95, zero_given_one=5,
                   calibration_shots=100)
    with pytest.raises(ValueError):
        mitigate_readout(**{**options, **bad})
