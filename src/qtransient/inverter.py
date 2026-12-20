"""Two-level three-phase inverter, sampled PWM and interval-weighted measurements.

See docs/inverter.md for winding orientations, the load model and limitations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .circuit import Circuit
from .switching import SwitchEvent

__all__ = ["three_phase_inverter", "sinusoidal_duties", "pwm_events", "cycle_metrics",
           "CycleMetrics"]


def _positive(value, label):
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return float(value)


def sinusoidal_duties(*, fundamental_hz: float = 50., carrier_hz: float = 1000.,
                      modulation: float = .8, cycles: int = 2,
                      phase_deg: float = 0.) -> np.ndarray:
    """Upper-switch duty fractions, one row per carrier period in a, b, c order.

    Sample the three references at each carrier midpoint. Require an integer
    number of periods over the run. The modulation index lies in [0, 1].
    """
    f = _positive(fundamental_hz, "fundamental_hz")
    fc = _positive(carrier_hz, "carrier_hz")
    if not isinstance(cycles, Integral) or isinstance(cycles, bool) or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if not 0 <= modulation <= 1 or not math.isfinite(phase_deg):
        raise ValueError("require 0 <= modulation <= 1 and finite phase_deg")
    count = fc / f * cycles
    if fc <= 2 * f or not math.isfinite(count) or not math.isclose(
            count, round(count), rel_tol=1e-12):
        raise ValueError("use carrier_hz > 2 * fundamental_hz and whole carrier periods")
    theta = 2 * np.pi * (f / fc) * (np.arange(round(count)) + .5)
    shifts = np.deg2rad([0., -120., 120.]) + math.radians(phase_deg % 360)
    d = .5 * (1 + modulation * np.sin(theta[:, None] + shifts))
    # Avoid spurious sub-roundoff pulses at the sine extrema.
    tol = 8 * np.finfo(float).eps
    d[d <= tol] = 0.
    d[d >= 1 - tol] = 1.
    return d


def pwm_events(duties, carrier_hz: float = 1000.) -> list[SwitchEvent]:
    """Schedule complementary, centered pulses from an N by 3 duty table.

    Use these events in place of the default events for three_phase_inverter.
    Both switch commands are explicit at time zero. Full and zero duties stay
    in one state for that period. No dead time or minimum pulse width is modeled.
    """
    fc = _positive(carrier_hz, "carrier_hz")
    values = np.asarray(duties)
    if (values.ndim != 2 or not len(values) or values.shape[1] != 3
            or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))):
        raise ValueError("duties must be a nonempty real N by 3 array in [0, 1]")
    events = []
    for phase, column in zip("abc", values.T):
        high = None
        for k, duty in enumerate(column):
            d = float(duty)
            start = d == 1.
            if high != start:
                events.extend((SwitchEvent(k / fc, "H" + phase, start),
                               SwitchEvent(k / fc, "L" + phase + "_sw", not start)))
            high = start
            if 0 < d < 1:
                for offset, closed in ((.5 * (1 - d), True), (.5 * (1 + d), False)):
                    at = (k + offset) / fc
                    events.extend((SwitchEvent(at, "H" + phase, closed),
                                   SwitchEvent(at, "L" + phase + "_sw", not closed)))
    return sorted(events, key=lambda e: e.time_s)


def three_phase_inverter(
    *, dc_v: float = 48., fundamental_hz: float = 50., carrier_hz: float = 1000.,
    modulation: float = .8, cycles: int = 2, phase_deg: float = 0.,
    connection: str = "delta", resistance_ohm=(6., 6., 6.),
    inductance_h: float = 2e-3, mutual_h: float = .4e-3, on_ohm: float = .1,
) -> tuple[Circuit, list[SwitchEvent]]:
    """Build a three-leg bridge supplying mutually coupled series RL branches.

    Run with simulate_switched(..., t_end=cycles/fundamental_hz,
    events=events, align_events=True). The returned gate schedule is required.
    Each branch runs from a pole through L then R to the next pole (delta)
    or to the floating star point n (wye). Resistance order is ab, bc, ca
    or a, b, c respectively. Positive coil currents enter the dotted terminals.
    """
    if connection not in ("delta", "wye"):
        raise ValueError("connection must be 'delta' or 'wye'")
    dc_v = _positive(dc_v, "dc_v")
    on_ohm = _positive(on_ohm, "on_ohm")
    inductance_h = _positive(inductance_h, "inductance_h")
    if not -inductance_h / 2 < mutual_h < inductance_h:
        raise ValueError("mutual_h must satisfy -L/2 < M < L")
    resistances = np.asarray(resistance_ohm)
    if resistances.ndim == 0:
        resistances = np.repeat(resistances, 3)
    if resistances.shape != (3,) or resistances.dtype.kind not in "iuf":
        raise ValueError("resistance_ohm must be a scalar or three resistances")
    duties = sinusoidal_duties(fundamental_hz=fundamental_hz, carrier_hz=carrier_hz,
                              modulation=modulation, cycles=cycles, phase_deg=phase_deg)
    c = Circuit(f"Three-phase {connection} inverter")
    c.add_voltage_source("Vdc", "dc", "0", dc_v)
    for pole in "abc":
        c.add_resistor("H" + pole, "dc", pole, on_ohm)
        c.add_resistor("L" + pole + "_sw", pole, "0", on_ohm)
    coils = []
    for pole, other, resistance in zip("abc", "bca", resistances):
        name = pole + other if connection == "delta" else pole
        end = other if connection == "delta" else "n"
        coil = "L" + name
        c.add_inductor(coil, pole, "x" + name, inductance_h)
        c.add_resistor("R" + name, "x" + name, end, float(resistance))
        if mutual_h:
            for previous in coils:
                c.add_mutual_inductance(previous, coil, mutual_h)
        coils.append(coil)
    return c, pwm_events(duties, carrier_hz)


@dataclass(frozen=True)
class CycleMetrics:
    """Final fundamental period, in the same units as the input waveform."""

    mean: float
    rms: float
    fundamental_rms: float


def cycle_metrics(t, values, fundamental_hz: float = 50.) -> CycleMetrics:
    """Measure the last cycle, treating sample k as constant on (t[k-1], t[k]].

    Integrate the fundamental complex exponential over each interval exactly
    for this piecewise constant representation, including partial intervals.
    """
    f = _positive(fundamental_hz, "fundamental_hz")
    t, v = np.asarray(t), np.asarray(values)
    if (t.ndim != 1 or len(t) < 2 or t.shape != v.shape
            or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (t, v))):
        raise ValueError("t and values must be matching finite real vectors")
    t, v = t.astype(float), v.astype(float)
    if np.any(np.diff(t) <= 0) or f * (t[-1] - t[0]) < 1 - 1e-12:
        raise ValueError("times must increase and cover at least one complete cycle")
    u = np.maximum(-1., (t - t[-1]) * f)
    widths = np.diff(u)
    mid = .5 * (u[:-1] + u[1:])
    weights = widths * v[1:]
    harmonic = weights @ (np.sinc(widths) * np.exp(-2j * np.pi * mid))
    return CycleMetrics(float(weights.sum()), float(np.sqrt(weights @ v[1:])),
                        float(np.sqrt(2.) * abs(harmonic)))
