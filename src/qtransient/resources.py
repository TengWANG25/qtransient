"""Logical resource estimate for a reversible EMT oracle (statistical switching).

Amplitude estimation of P(peak > U) over random closing angles needs an oracle
that, for a closing angle held in a quantum register, decides whether the peak
voltage exceeds U. Here that oracle runs the EMT simulation itself as a
reversible circuit in fixed-point arithmetic. This module

* extracts the exact discrete-time recurrence of qtransient's trapezoidal EMT
  update for a linear network with one source,
  ``h[k+1] = A h[k] + B e[k+1]`` and ``y[k+1] = C h[k] + D e[k+1]``, where ``h``
  holds the history currents of the inductors and capacitors (:func:`state_space`);
* emulates that recurrence in fixed point to find how many fractional bits keep
  every exceedance decision unchanged (:func:`fixed_point_peaks`);
* counts Toffoli gates and logical qubits for a reversible implementation
  (:func:`oracle_cost`).

Counting rules (each is an assumption, stated so it can be changed):

* A product of a quantum fixed-point number and a classical constant is done by
  shift-and-add: one in-place w-bit addition per nonzero digit of the
  constant's canonical signed-digit form, each costing ``w - 1`` Toffolis
  (Gidney 2018, an n-bit adder with n - 1 temporary logical-AND gates).
* The source value is ``e[k] = cos(phi) sin(w t_k) + sin(phi) cos(w t_k)``;
  ``cos(phi)`` and ``sin(phi)`` come from a table lookup over the 2**n closing
  angles, ``2**n - 1`` Toffolis (Babbush et al. 2018, unary iteration).
* Each step compares |y| with U (two w-bit comparisons, ``w - 1`` Toffolis
  each, plus one for the OR), adds the result to a counter with a controlled
  increment (``2 log2`` of the counter width, Gidney 2018 controlled adder),
  then uncomputes the comparison.
* The oracle computes, flips the phase when the counter is nonzero, and
  uncomputes: twice the forward cost when every state is kept, four times with
  one level of checkpointing every ``s`` steps (Bennett-style).
* Measurement-based uncomputation, which can make some of these steps free of
  Toffolis, is not used, so the counts lean high.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

from .circuit import Circuit
from .emt import _compile


def state_space(circuit: Circuit, dt: float, outputs: Iterable[str]):
    """Exact recurrence of qtransient's EMT update for a linear network with one source.

    Returns ``(A, B, C, D, names)``: ``h[k+1] = A h[k] + B e[k+1]`` and
    ``y[k+1] = C h[k] + D e[k+1]``, where ``h`` holds the history currents of
    the dynamic branches named in ``names``, ``e`` is the value of the single
    independent source and ``y`` the voltages of ``outputs``.
    """
    net = _compile(circuit, float(dt))
    if len(net.ideal_v) + len(net.norton) + len(net.isrc) != 1:
        raise ValueError("state_space needs exactly one independent source")
    n = len(net.nodes)
    out_idx = [net.nodes.index(o) for o in outputs]
    dyn = np.flatnonzero(net.is_l | net.is_c)
    g_uu = net.g_uu.toarray()

    def step(hist_dyn, e):
        hist = np.zeros(len(net.br_names))
        hist[dyn] = hist_dyn
        inj = np.zeros(n + 1)
        for _, pos, neg, _ in net.isrc:
            inj[neg] += e
            inj[pos] -= e
        for _, pos, neg, _, r, _ in net.norton:
            inj[pos] += e / r
            inj[neg] -= e / r
        v_known = np.full(len(net.ideal_v), float(e))
        rhs = inj.copy()
        np.add.at(rhs, net.br_a, -hist)
        np.add.at(rhs, net.br_c, hist)
        b = rhs[net.unknown]
        if v_known.size:
            b = b - net.g_uk @ v_known
        v = np.zeros(n + 1)
        v[net.unknown] = np.linalg.solve(g_uu, b)
        v[net.known] = v_known
        vb = v[net.br_a] - v[net.br_c]
        ib = net.br_g * vb + hist
        new = np.where(net.is_l, ib + net.br_g * vb, np.where(net.is_c, -ib - net.br_g * vb, 0.0))
        return new[dyn], v[out_idx]

    d = dyn.size
    A, C = np.zeros((d, d)), np.zeros((len(out_idx), d))
    for j in range(d):
        unit = np.zeros(d)
        unit[j] = 1.0
        A[:, j], C[:, j] = step(unit, 0.0)
    B, D = step(np.zeros(d), 1.0)
    return A, B, C, D, [net.br_names[i] for i in dyn]


def run_state_space(A, B, C, D, e: np.ndarray) -> np.ndarray:
    """Outputs ``y[k]`` for source samples ``e[k]``, k = 0..T, from rest (``y[0] = 0``).

    ``e`` may be 2-D (samples x time) to run many source waveforms at once.
    """
    e = np.atleast_2d(np.asarray(e, dtype=float))
    h = np.zeros((e.shape[0], A.shape[0]))
    y = np.zeros(e.shape + (C.shape[0],))
    for k in range(1, e.shape[1]):
        y[:, k] = h @ C.T + e[:, k, None] * D
        h = h @ A.T + e[:, k, None] * B
    return y


def csd_digits(value: float, frac_bits: int) -> int:
    """Nonzero digits of ``round(value * 2**frac_bits)`` in canonical signed-digit form."""
    x = abs(int(round(value * 2**frac_bits)))
    count = 0
    while x:
        if x & 1:
            count += 1
            x -= 2 - (x & 3)  # digit +1 if x = 1 mod 4, -1 if x = 3 mod 4
        x >>= 1
    return count


def fixed_point_peaks(A, B, C, D, sin_wt, cos_wt, angles_deg, frac_bits: int) -> np.ndarray:
    """Peak |y| per closing angle with every constant and product rounded to ``frac_bits``.

    The source is ``e[k] = cos(phi) sin_wt[k] + sin(phi) cos_wt[k]``. Each product
    of a variable and a constant is rounded to the fixed-point grid, as a
    shift-and-add multiplier with that many fractional bits would leave it.
    """
    q = 2.0**frac_bits

    def r(x):
        return np.round(np.asarray(x) * q) / q

    Aq, Bq, Cq, Dq = r(A), r(B), r(C), r(D)
    s, c = r(sin_wt), r(cos_wt)
    phi = np.radians(np.asarray(angles_deg, dtype=float))
    cphi, sphi = r(np.cos(phi))[:, None], r(np.sin(phi))[:, None]
    h = np.zeros((phi.size, Aq.shape[0]))
    peak = np.zeros(phi.size)
    for k in range(1, len(s)):
        e = r(cphi * s[k]) + r(sphi * c[k])  # (angles, 1)
        y = r(h[:, :, None] * Cq.T[None]).sum(axis=1) + r(e * Dq[None])
        h = r(h[:, :, None] * Aq.T[None]).sum(axis=1) + r(e * Bq[None])
        peak = np.maximum(peak, np.abs(y).max(axis=1))
    return peak


def oracle_cost(A, B, C, D, sin_wt, cos_wt, frac_bits: int, int_bits: int, index_qubits: int,
                checkpoint: Optional[int] = None) -> dict:
    """Toffoli count and logical qubits of one oracle call (compute, phase flip, uncompute).

    ``checkpoint=None`` keeps every state; an integer ``s`` keeps a state every
    ``s`` steps and recomputes the ones between (one level of checkpointing).
    """
    w = 1 + int(int_bits) + int(frac_bits)  # sign + integer + fraction
    T = len(sin_wt) - 1
    d, n_out = A.shape[0], C.shape[0]
    adds_state = sum(csd_digits(v, frac_bits) for v in [*np.ravel(A), *np.ravel(B)])  # h[k+1], kept
    adds_output = sum(csd_digits(v, frac_bits) for v in [*np.ravel(C), *np.ravel(D)])  # y, computed and uncomputed
    adds_rec = adds_state + 2 * adds_output
    # e[k] is computed and uncomputed in its step
    adds_src = 2 * sum(csd_digits(sin_wt[k], frac_bits) + csd_digits(cos_wt[k], frac_bits) for k in range(1, T + 1))
    counter = math.ceil(math.log2(T + 1)) + 1
    compare = n_out * (2 * 2 * (w - 1) + 2)  # two comparisons + OR, computed and uncomputed
    increment = 2 * counter
    qrom = 2**index_qubits - 1
    per_step_fixed = adds_rec * (w - 1) + compare + increment
    forward = qrom + T * per_step_fixed + adds_src * (w - 1) + counter
    small = 2 * w + (1 + n_out) * w + w + counter + 2 + index_qubits  # cos, sin, e, y, adder ancillas, counter, flags, index
    if checkpoint is None:
        toffolis = 2 * forward
        qubits = (T + 1) * d * w + small
    else:
        s = int(checkpoint)
        toffolis = 4 * forward
        qubits = (math.ceil(T / s) + s) * d * w + small
    return dict(word_bits=w, steps=T, state_size=d, adds_per_step=adds_rec,
                adds_source_total=adds_src, toffolis_per_step=per_step_fixed + round(adds_src * (w - 1) / T),
                toffolis_forward=forward, toffolis_oracle=toffolis, logical_qubits=qubits)
