"""Source waveforms.

A waveform is any callable ``f(t) -> float`` with ``t`` in seconds. The helpers
below cover the common cases; a plain number is also accepted wherever a
waveform is expected and is treated as a constant.

``simulate(..., start="steady")`` has to know every source before t = 0. A callable of
your own tells it with an attribute ``before_start``, one of the helpers below or a list
of them, which add up.
"""

from __future__ import annotations

import math
from typing import Callable, Union

Waveform = Callable[[float], float]
WaveformLike = Union[Waveform, float, int]


def constant(value: float) -> Waveform:
    """Constant (DC) waveform."""
    value = float(value)

    def f(t: float) -> float:
        return value

    f._always = value  # so nobody has to call it again and again
    f.value_before_start = value  # already on before t = 0 (used by start="pscad")
    f._phasors = {0.0: value}  # on for ever (used by start="steady")
    return f


def _coincident(a, b):
    # Expressions such as .1 + .2 and .3 can describe the same physical edge.
    return (math.isfinite(a) and math.isfinite(b)
            and abs(a - b) <= 8 * max(math.ulp(a), math.ulp(b)))


def step(amplitude: float, t_on: float = 0.0) -> Waveform:
    """Step of ``amplitude`` switched on at ``t_on`` (zero before ``t_on``).

    As with coincident switch edges, samples within eight floating-point
    spacings of the onset count as being at the onset.
    """
    amplitude = float(amplitude)
    t_on = float(t_on)

    def f(t: float) -> float:
        return amplitude if t >= t_on or _coincident(t, t_on) else 0.0

    f.value_before_start = amplitude if t_on < 0.0 else 0.0  # used by start="pscad"
    f._phasors = {0.0: f(0.0)}  # used by start="steady"
    return f


def sine(amplitude: float, freq: float, phase_deg: float = 0.0) -> Waveform:
    """Sinusoid ``amplitude * sin(2*pi*freq*t + phase)``.

    ``amplitude`` is the peak value. ``phase_deg = 90`` gives a cosine, which
    is the usual choice for energizing at the voltage peak.
    """
    amplitude = float(amplitude)
    omega = 2.0 * math.pi * float(freq)
    phase = math.radians(phase_deg)

    def f(t: float) -> float:
        return amplitude * math.sin(omega * t + phase)

    f.value_before_start = 0.0  # the source closes at t = 0 (used by start="pscad")
    phasor = amplitude * complex(math.sin(phase), -math.cos(phase))  # f(t) = Re(phasor exp(j omega t))
    f._phasors = {abs(float(freq)): phasor if omega > 0 else phasor.conjugate() if omega < 0 else phasor.real}
    return f


def as_waveform(w: WaveformLike) -> Waveform:
    """Return ``w`` as a callable waveform (numbers become constants)."""
    if callable(w):
        return w
    if isinstance(w, (int, float)) and math.isfinite(w):
        return constant(float(w))
    raise TypeError(f"expected a callable waveform or a finite number, got {w!r}")
