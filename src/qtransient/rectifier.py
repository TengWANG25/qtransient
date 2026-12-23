"""Diode rectifier for three phases or a single one.

:meth:`qtransient.Circuit.add_rectifier` builds the bridge from two diodes per AC
terminal, one to the positive and one from the negative DC terminal, and an
optional snubber across each of them. The bridge holds no energy of its own.
Inductors and capacitors on both sides are up to the circuit.

docs/rectifier.md has the use, the checks and the limits.
"""

from __future__ import annotations


def add(circuit, name, ac, plus, minus, *, on_ohm, off_ohm, forward_v, snubber_ohm, snubber_f) -> None:
    """Add the diodes and snubbers of a rectifier. See Circuit.add_rectifier."""
    from .circuit import Assembly, _check_positive, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    phases = () if isinstance(ac, str) else tuple(ac)
    ends = [*phases, plus, minus]
    if len(phases) not in (2, 3) or not all(isinstance(node, str) and node for node in ends):
        raise ValueError(f"{name}: ac needs three node names for phases a, b and c, or two for a single phase, "
                         "and plus and minus one each")
    if len({"0" if is_ground(node) else node for node in ends}) < len(ends):
        raise ValueError(f"{name}: the AC and DC nodes must all differ")
    snubbed = snubber_ohm is not None or snubber_f is not None
    if snubbed:
        if snubber_ohm is None or snubber_f is None:
            raise ValueError(f"{name}: a snubber needs both snubber_ohm and snubber_f")
        snubber_ohm = _check_positive(name, "snubber_ohm", snubber_ohm)
        snubber_f = _check_positive(name, "snubber_f", snubber_f)

    parts, inside, dc = [], [], []
    currents = {f"{name}.{phase}": [] for phase, _ in zip("abc", phases)}
    diodes = []
    for phase, node in zip("abc", phases):
        for side, anode, cathode in (("+", node, plus), ("-", minus, node)):
            diode = f"{name}.{phase}{side}"
            diodes.append((diode, anode, cathode))
            through = [diode]
            if snubbed:
                through.append(f"{diode}:r")
                inside += [f"{diode}:r", f"{diode}:c"]
            parts += through
            currents[f"{name}.{phase}"] += [(part, 1 if side == "+" else -1) for part in through]
            if side == "+":
                dc += [(part, 1) for part in through]
    currents[f"{name}.dc"] = dc
    taken = circuit._names & {name, *parts, *inside, *currents}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")

    for diode, anode, cathode in diodes:
        circuit.add_diode(diode, anode, cathode, on_ohm=on_ohm, off_ohm=off_ohm, forward_v=forward_v)
        if snubbed:
            circuit.add_resistor(f"{diode}:r", anode, f"{diode}:n", snubber_ohm)
            circuit.add_capacitor(f"{diode}:c", f"{diode}:n", cathode, snubber_f)
    circuit._names |= {name, *currents}
    snubber = f", snubbers of {snubber_ohm:g} ohm and {snubber_f:g} F" if snubbed else ""
    circuit._models[name] = Assembly(
        f"B {name:<8} {','.join(phases)} -> {plus},{minus}  {len(diodes)} diodes, on {float(on_ohm):g} ohm and "
        f"{float(forward_v):g} V, off {float(off_ohm):g} ohm{snubber}",
        frozenset(parts) | frozenset(inside), frozenset(inside), currents)
