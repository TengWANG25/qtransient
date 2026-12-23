"""Three-phase transformer with two windings per phase, from its nameplate data.

:meth:`qtransient.Circuit.add_transformer` builds it from three pairs of coupled
coils, one pair per phase on its own core, plus resistors for the losses. In per
unit, with currents that enter both windings of a pair at the dots, this is

    v1 = (r / 2) i1 + (xs / w) di1/dt + (xm / w) di2/dt
    v2 = (r / 2) i2 + (xm / w) di1/dt + (xs / w) di2/dt

The self reactance xs = 1 / magnetizing_pu lets the rated voltage drive the
magnetizing current with the other side open. The mutual reactance
xm = xs - x / 2 leaves half of the leakage reactance x to each winding. The core
loss is taken by a resistor across each winding.

docs/transformer.md has the connections, the checks and the limits.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_GROUP = re.compile(r"(D|YN?)(d|yn?)(1[01]|[0-9])")
_PHASES = "abc"


@dataclass(frozen=True)
class Transformer:
    """What a circuit remembers of a transformer besides its coils and resistors."""

    label: str  # one line for Circuit.summary
    inside: set  # names of its elements
    currents: dict  # name of a reported current -> [(element, sign), ...]


def connections(group: str):
    """Decode a vector group such as ``"Dyn11"``.

    Return the kind of the two sides (``"D"``, ``"Y"`` or ``"YN"``, in upper case)
    and, for each high-voltage winding, the number of the low-voltage winding on
    the same core with its polarity.

    Winding k runs from phase k to the star point (wye) or to the next phase
    (delta). The clock number counts how far the low voltage lags, in steps of 30
    degrees. Phase k lags phase a by 4k steps, and the voltage from phase k to the
    next one leads phase k by one step. Two windings share a core if their voltages
    are in phase or in opposition.
    """
    match = _GROUP.fullmatch(group) if isinstance(group, str) else None
    if not match:
        raise ValueError(f"unknown vector group {group!r}: write the high-voltage side in capitals and the "
                         "low-voltage side in small letters, D or d for delta, Y or y for wye, N or n for a "
                         "neutral that is brought out, then the clock number, for example 'Dyn11'")
    high, low, clock = match[1], match[2].upper(), int(match[3])
    if (high == "D") != (low == "D") and clock % 2 == 0:
        raise ValueError(f"{group!r}: a delta and a wye side need an odd clock number")
    if (high == "D") == (low == "D") and clock % 2:
        raise ValueError(f"{group!r}: two wye or two delta sides need an even clock number")
    pairs = []
    for k in range(3):
        for j in range(3):
            apart = (4 * k - (high == "D")) - (clock + 4 * j - (low == "D"))
            if apart % 6 == 0:
                pairs.append((j, 1 if apart % 12 == 0 else -1))
    return high, low, pairs


def _number(name, label, value, low=0.0, strict=True):
    value = float(value)
    if not math.isfinite(value) or value < low or (strict and value == low):
        raise ValueError(f"{name}: {label} must be a finite number "
                         f"{'above' if strict else 'of at least'} {low:g}, got {value!r}")
    return value


def add(circuit, name, hv, lv, group, *, rated_va, hv_v, lv_v, frequency_hz, reactance_pu,
        resistance_pu, magnetizing_pu, core_loss_pu, hv_neutral, lv_neutral) -> None:
    """Add the coils and resistors of a transformer. See Circuit.add_transformer."""
    from .circuit import Element, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    if name in circuit._names:
        raise ValueError(f"duplicate element name {name!r}")
    high, low, pairs = connections(group)
    power = _number(name, "rated_va", rated_va) / 3
    omega = 2 * math.pi * _number(name, "frequency_hz", frequency_hz)
    volts = {"hv": _number(name, "hv_v", hv_v), "lv": _number(name, "lv_v", lv_v)}
    if volts["hv"] < volts["lv"]:
        raise ValueError(f"{name}: hv is the side with the higher rated voltage, so exchange hv and lv")
    x = _number(name, "reactance_pu", reactance_pu)
    r = _number(name, "resistance_pu", resistance_pu, strict=False)
    magnetizing = _number(name, "magnetizing_pu", magnetizing_pu)
    loss = _number(name, "core_loss_pu", core_loss_pu, strict=False)
    if x * magnetizing >= 2:
        raise ValueError(f"{name}: reactance_pu times magnetizing_pu must be below 2")

    parts, coils, currents, ends = [], {}, {}, []
    for side, kind, nodes, neutral in (("hv", high, hv, hv_neutral), ("lv", low, lv, lv_neutral)):
        nodes = tuple("0" if isinstance(node, str) and is_ground(node) else node for node in nodes)
        if len(nodes) != 3 or not all(isinstance(node, str) and node for node in nodes):
            raise ValueError(f"{name}: {side} needs three node names, for phases a, b and c")
        if len(set(nodes)) < 3:
            raise ValueError(f"{name}: the three {side} nodes must differ")
        if neutral is not None and kind != "YN":
            raise ValueError(f"{name}: {group!r} brings out no neutral for {side}_neutral")
        if neutral is not None and not (isinstance(neutral, str) and neutral):
            raise ValueError(f"{name}: {side}_neutral must be a node name")
        delta = kind == "D"
        if kind == "Y":
            star = f"{name}.{side}.n"
        else:
            star = "0" if neutral is None or is_ground(neutral) else neutral
        if not delta and star in nodes:
            raise ValueError(f"{name}: the {side} neutral must differ from the three phases")
        ends.append(",".join(nodes))

        rated = volts[side] / (1 if delta else math.sqrt(3))  # voltage of one winding
        base = rated * rated / power  # its base impedance
        terminal = {node: [] for node in (*nodes, *([] if delta else [star]))}
        for k, phase in enumerate(_PHASES):
            start, end = nodes[k], nodes[(k + 1) % 3] if delta else star
            winding = f"{name}.{side}." + (phase + _PHASES[(k + 1) % 3] if delta else phase)
            coil, inner = f"{winding}:coil", start
            if r:
                inner = f"{winding}:r"
                parts.append(Element(f"{winding}:r", "R", start, inner, value=r / 2 * base))
            parts.append(Element(coil, "L", inner, end, value=base / (magnetizing * omega)))
            through = [(coil, 1)]
            if loss:
                parts.append(Element(f"{winding}:core", "R", start, end, value=2 * base / loss))
                through.append((f"{winding}:core", 1))
            coils[side, k] = coil, rated
            terminal[start] += through
            terminal[end] += [(part, -1) for part, _ in through]
            if delta:
                currents[winding] = through
        for node, phase in zip(nodes, _PHASES):
            currents[f"{name}.{side}.{phase}"] = terminal[node]
        if kind == "YN":
            currents[f"{name}.{side}.n"] = terminal[star]

    inside = {part.name for part in parts}
    taken = circuit._names & (inside | set(currents))
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")
    for part in parts:
        circuit._add(part)
    for k, (j, polarity) in enumerate(pairs):
        (first, v1), (second, v2) = coils["hv", k], coils["lv", j]
        circuit.add_mutual_inductance(
            first, second, polarity * (1 / magnetizing - x / 2) * v1 * v2 / (power * omega))
    circuit._names |= {name} | set(currents)
    circuit._transformers[name] = Transformer(
        f"{name:<8} {' -> '.join(ends)}  {group}, {rated_va / 1e6:g} MVA, "
        f"{hv_v / 1e3:g} kV to {lv_v / 1e3:g} kV, {frequency_hz:g} Hz, {100 * x:g} % reactance",
        inside, currents)
